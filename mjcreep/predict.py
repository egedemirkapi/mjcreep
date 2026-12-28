"""Quasi-static model of creep under MuJoCo's regularized friction.

Contact friction rows (elliptic cones) and joint or tendon friction loss rows
have no position term. While such a row is inside its force limit and moving at
a slowly varying velocity, its force is

    f_i = -(B_i / R_i) * (J_i @ V)

where B_i is the reference damping (efc_KBIP[:, 1]), R_i the regularizer (efc_R)
and J_i the row of the constraint Jacobian. All other constraint rows (contact
normals, limits, equalities) do have a position term and are much stiffer than
the motion is fast, so J_n @ V = 0. Calling those rows N, the velocity solves

    minimize  1/2 V' D V - w' V   subject to  N V = 0,
    D = J_f' diag(B / R) J_f + velocity damping of joints and actuators

with w the gravity, actuator, spring and applied forces at the current state. A
position servo needs no special case: at any instant it is a known force.
"""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class CreepPrediction:
    """Predicted steady motion of a mechanism that looks at rest.

    Attributes:
        qvel: Predicted velocity, laid out as ``data.qvel``.
        cone_usage: Largest friction force over its limit, over all contacts and
            friction loss rows. Above 1 something slides outright.
        unresisted_load: Part of the load that neither friction nor a constraint
            resists, relative to the whole load. Above zero something falls.
        normal_sensitivity: Relative change of the result when nearly parallel
            contact normals are treated as parallel. A large value means the
            number depends on very small tilts and should not be trusted.
    """

    qvel: np.ndarray
    cone_usage: float
    unresisted_load: float
    normal_sensitivity: float

    @property
    def is_creeping(self) -> bool:
        """Whether everything is held and the result can be relied on."""
        return (
            self.cone_usage <= 1.0
            and self.unresisted_load < 1e-8
            and self.normal_sensitivity < 0.05
        )


def predict_creep(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    normal_velocity: np.ndarray | None = None,
) -> CreepPrediction:
    """Predict the steady creep velocity of a settled mechanism.

    Args:
        model: Model using elliptic friction cones and no NoSlip iterations.
        data: State in which contacts have settled and ``mj_forward``
            or ``mj_step`` has run.
        normal_velocity: For diagnosis. A ``qvel`` whose motion along the contact
            normals and other position rows is kept, instead of assuming none.

    Returns:
        The predicted velocity and the numbers that say whether it applies.

    Raises:
        ValueError: If the model uses a feature the linear model does not cover.
    """
    if model.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC:
        raise ValueError("only elliptic friction cones are supported")
    if model.opt.noslip_iterations > 0:
        raise ValueError("NoSlip replaces the regularized model used here")

    jac = _constraint_jacobian(model, data)
    kinds = mujoco.mjtConstraint
    # int(): a NumPy integer never compares equal to a MuJoCo enum.
    friction_loss = np.isin(
        data.efc_type[: data.nefc],
        [int(kinds.mjCNSTR_FRICTION_DOF), int(kinds.mjCNSTR_FRICTION_TENDON)],
    )
    damper = friction_loss.copy()
    contacts = [
        (c, c.efc_address) for c in data.contact[: data.ncon] if c.efc_address >= 0
    ]
    for contact, row in contacts:
        damper[row + 1 : row + contact.dim] = True
    # A contact or limit that carries no force resists nothing.
    idle = np.zeros(data.nefc, dtype=bool)
    for contact, row in contacts:
        if data.efc_force[row] <= 0:
            idle[row : row + contact.dim] = True
    limits = [int(kinds.mjCNSTR_LIMIT_JOINT), int(kinds.mjCNSTR_LIMIT_TENDON)]
    idle |= np.isin(data.efc_type[: data.nefc], limits) & (
        data.efc_force[: data.nefc] <= 0
    )
    normal = ~damper & ~idle
    damper &= ~idle
    contacts = [(c, row) for c, row in contacts if not idle[row]]

    constraints = jac[normal]

    gain = data.efc_KBIP[: data.nefc, 1][damper] / data.efc_R[: data.nefc][damper]
    friction = jac[damper]
    moment, kv = _actuator_damping(model, data)
    viscous = np.diag(model.dof_damping) + moment.T @ (kv[:, None] * moment)
    damping = friction.T @ (gain[:, None] * friction) + viscous

    applied = data.qfrc_applied.copy()
    for i in range(1, model.nbody):
        mujoco.mj_applyFT(
            model,
            data,
            data.xfrc_applied[i, :3],
            data.xfrc_applied[i, 3:],
            data.xipos[i],
            i,
            applied,
        )
    # The joint and actuator forces include damping at the current velocity, which
    # is already in D.
    load = (
        applied
        + data.qfrc_passive
        + data.qfrc_actuator
        - data.qfrc_bias
        + viscous @ data.qvel
    )

    qvel, residual = _solve(damping, load, constraints, normal_velocity, 1e-6)
    # Solve again, treating normals that differ by under about half a degree as
    # parallel. A different answer means it hangs on tilts that small.
    loose, _ = _solve(damping, load, constraints, normal_velocity, 1e-2)
    change = float(np.linalg.norm(loose - qvel))
    sensitivity = _ratio(change, float(np.linalg.norm(qvel)))
    scale = max(float(np.linalg.norm(load)), 1e-12)
    unresisted = residual / scale

    force = np.zeros(data.nefc)
    force[damper] = -gain * (friction @ qvel)
    usage = 0.0
    for contact, row in contacts:
        if contact.dim > 1:
            scaled = (
                force[row + 1 : row + contact.dim] / contact.friction[: contact.dim - 1]
            )
            usage = max(usage, _ratio(np.linalg.norm(scaled), data.efc_force[row]))
    for row in np.flatnonzero(friction_loss):
        usage = max(usage, _ratio(abs(force[row]), data.efc_frictionloss[row]))
    return CreepPrediction(qvel, usage, unresisted, sensitivity)


def _solve(
    damping: np.ndarray,
    load: np.ndarray,
    constraints: np.ndarray,
    normal_velocity: np.ndarray | None,
    tolerance: float,
) -> tuple[np.ndarray, float]:
    """Velocity under the constraints, and the norm of the load nothing resists."""
    nv = len(load)
    particular = np.zeros(nv)
    # Velocities that change no penetration and no other position residual.
    if len(constraints):
        _, sing, vt = np.linalg.svd(constraints)
        rank = int(np.sum(sing > tolerance * sing[0]))
        free = vt[rank:].T
        if normal_velocity is not None:
            target = constraints @ normal_velocity
            particular = np.linalg.pinv(constraints, rcond=tolerance) @ target
    else:
        free = np.eye(nv)
    reduced = free.T @ damping @ free
    reduced_load = free.T @ (load - damping @ particular)
    solution = np.linalg.lstsq(reduced, reduced_load, rcond=1e-12)[0]
    residual = float(np.linalg.norm(reduced @ solution - reduced_load))
    return particular + free @ solution, residual


def _ratio(value: float, limit: float) -> float:
    return float(value / limit) if limit > 0 else (np.inf if value > 0 else 0.0)


def _constraint_jacobian(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Dense (nefc, nv) Jacobian, whether MuJoCo stored it dense or sparse."""
    jac = np.zeros((data.nefc, model.nv))
    out = np.zeros(data.nefc)
    for dof in range(model.nv):
        unit = np.zeros(model.nv)
        unit[dof] = 1.0
        mujoco.mj_mulJacVec(model, data, out, unit)
        jac[:, dof] = out
    return jac


def _actuator_damping(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[np.ndarray, np.ndarray]:
    """Actuator moment matrix and the velocity gain of each unsaturated actuator."""
    moment = np.zeros((model.nu, model.nv))
    kv = np.zeros(model.nu)
    if model.nu:
        mujoco.mju_sparse2dense(
            moment,
            data.actuator_moment,
            data.moment_rownnz,
            data.moment_rowadr,
            data.moment_colind,
        )
    for i in range(model.nu):
        if model.actuator_biastype[i] != mujoco.mjtBias.mjBIAS_AFFINE:
            continue
        low, high = model.actuator_forcerange[i]
        margin = 1e-6 * (high - low)
        force = data.actuator_force[i]
        if model.actuator_forcelimited[i] and not low + margin < force < high - margin:
            continue  # A clamped force does not change with velocity.
        kv[i] = -model.actuator_biasprm[i, 2]
    return moment, kv
