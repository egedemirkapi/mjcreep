"""Creep of a box held by the MuJoCo Menagerie SO-ARM100 gripper.

Usage: python experiments/so_arm100.py path/to/mujoco_menagerie/trs_so_arm100 [dt]

The arm is posed, a box is placed between the finger pads, gravity is switched on
after the jaw has closed, and the predicted creep is compared with simulation.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

from mjcreep import predict_creep

HOME = np.array([0, -1.57, 1.57, 1.57, -1.57, 0.0])


def build(arm_dir: Path, mass: float, half_width: float, **option) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(arm_dir / "so_arm100.xml"))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = option.get("impratio", 10)
    spec.option.timestep = option.get("timestep", spec.option.timestep)
    model = spec.compile()

    # Midpoint of the two third pads, in the posed arm with the jaw nearly shut.
    data = mujoco.MjData(model)
    data.qpos[:] = HOME
    data.qpos[5] = 0.25
    mujoco.mj_forward(model, data)
    fixed = data.geom("fixed_jaw_pad_3").xpos
    moving = data.geom("moving_jaw_pad_3").xpos
    center = (fixed + moving) / 2
    frame = data.geom("fixed_jaw_pad_3").xmat.reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, frame.ravel())

    body = spec.worldbody.add_body(name="object", pos=center, quat=quat)
    body.add_freejoint()
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_width, 0.012, 0.012],
        mass=mass,
        friction=[1, 0.005, 0.0001],
    )
    return spec.compile()


def grasp(model: mujoco.MjModel, settle: float = 1.5) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[:6] = HOME
    data.qpos[5] = 0.25
    data.ctrl[:] = HOME
    data.ctrl[5] = -0.174  # Close on the object.
    gravity = model.opt.gravity.copy()
    model.opt.gravity[:] = 0
    address = model.joint(model.body("object").jntadr[0]).dofadr[0]
    for _ in range(round(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        data.qvel[address : address + 6] *= 0.9  # Keep the free box from drifting.
    model.opt.gravity[:] = gravity
    for _ in range(round(settle / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return data


def in_jaw_frame(data: mujoco.MjData) -> np.ndarray:
    jaw = data.body("Fixed_Jaw")
    return jaw.xmat.reshape(3, 3).T @ (data.body("object").xpos - jaw.xpos)


def main() -> None:
    arm_dir = Path(sys.argv[1])
    option = {"timestep": float(sys.argv[2])} if len(sys.argv) > 2 else {}
    print(
        f"{'case':22} {'contacts':>8} {'predicted':>10} {'simulated':>10} "
        f"{'error %':>8}  usage unresisted jaw_Nm  (um/s)"
    )
    cases = [
        (f"m={m} hw={w} imp={i}", m, w, i)
        for m in (0.02, 0.1)
        for w in (0.006, 0.01)
        for i in (1, 10, 100)
    ]
    for name, mass, width, impratio in cases:
        model = build(arm_dir, mass, width, impratio=impratio, **option)
        data = grasp(model)
        prediction = predict_creep(model, data)
        dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
        # The arm may still be sagging very slowly, so both numbers are taken in
        # the frame of the fixed jaw.
        start = in_jaw_frame(data)
        steps = round(0.5 / model.opt.timestep)
        jaw = data.body("Fixed_Jaw").xmat.reshape(3, 3).copy()
        # Subtract the motion of the jaw itself at the object's position.
        jacp = np.zeros((3, model.nv))
        mujoco.mj_jac(
            model, data, jacp, None, data.body("object").xpos,
            model.body("Fixed_Jaw").id,
        )  # fmt: skip
        velocity = prediction.qvel[dof : dof + 3] - jacp @ prediction.qvel
        for _ in range(steps):
            mujoco.mj_step(model, data)
        measured_vec = (in_jaw_frame(data) - start) / (steps * model.opt.timestep)
        predicted_vec = jaw.T @ velocity
        predicted = np.linalg.norm(predicted_vec)
        measured = np.linalg.norm(measured_vec)
        error = 100 * np.linalg.norm(predicted_vec - measured_vec) / measured
        print(
            f"{name:22} {data.ncon:8d} {1e6 * predicted:10.2f} "
            f"{1e6 * measured:10.2f} {error:8.2f}  {prediction.cone_usage:5.2f} "
            f"{prediction.unresisted_load:.1e} {data.actuator_force[5]:.2f}"
        )


if __name__ == "__main__":
    main()
