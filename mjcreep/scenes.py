"""Small grasp scenes used by the tests and experiments."""

import mujoco
import numpy as np

_PINCH = """
<mujoco>
  <option cone="elliptic" impratio="{impratio}" timestep="{timestep}"
          gravity="0 {gravity_y} -9.81"/>
  <default><geom friction="0.7 0.005 0.0001" condim="{condim}" solref="{timeconst} 1"/>
  </default>
  <worldbody>
    <body name="left" pos="{left} 0 0">
      <joint name="left" type="slide" axis="1 0 0" damping="100"/>
      <geom type="box" size="{pad}" mass="{pad_mass}"/>
    </body>
    <body name="right" pos="{right} 0 0">
      <joint name="right" type="slide" axis="1 0 0" damping="100"/>
      <geom type="box" size="{pad}" mass="{pad_mass}"/>
    </body>
    <body name="object">
      <freejoint/>{inertial}
      <geom type="{shape}" size="{size}" mass="{mass}"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="left" kp="20000"/>
    <position joint="right" kp="20000"/>
  </actuator>
</mujoco>
"""

_SHAPES = {
    "box": (0.02, 0.012, 0.012),
    "cylinder": (0.02, 0.015),
    "sphere": (0.02,),
}


def pinch(
    *,
    shape: str = "box",
    mass: float = 0.05,
    pad_mass: float = 0.2,
    impratio: float = 10.0,
    timeconst: float = 0.02,
    timestep: float = 0.002,
    condim: int = 3,
    squeeze: float = 0.002,
    settle: float = 1.0,
    scale: float = 1.0,
    offset: float = 0.0,
    gravity_y: float = 0.0,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Two sliding pads pinching a free object against gravity, after settling.

    The pads start 0.5 mm short of the object and are commanded ``squeeze``
    metres past first contact. ``scale`` multiplies every length of the scene
    but not the masses or ``squeeze``. A nonzero ``offset`` moves the centre of
    mass of the object sideways by that fraction of 12 mm (times ``scale``), so
    that gravity also turns it.
    """
    inertial = ""
    if offset:
        inertia = mass * (0.014 * scale) ** 2
        inertial = (
            f'<inertial pos="0 {0.012 * scale * offset} 0" mass="{mass}" '
            f'diaginertia="{inertia} {inertia} {inertia}"/>'
        )

    def scaled(*lengths: float) -> str:
        return " ".join(f"{x * scale:.9g}" for x in lengths)

    xml = _PINCH.format(
        shape=shape,
        size=scaled(*_SHAPES[shape]),
        left=scaled(-0.0285),
        right=scaled(0.0285),
        pad=scaled(0.008, 0.03, 0.02),
        inertial=inertial,
        gravity_y=gravity_y,
        mass=mass,
        pad_mass=pad_mass,
        impratio=impratio,
        timeconst=timeconst,
        timestep=timestep,
        condim=condim,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.ctrl[:] = np.array([1.0, -1.0]) * (0.0005 * scale + squeeze)
    for _ in range(round(settle / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data


def measure_velocity(
    model: mujoco.MjModel, data: mujoco.MjData, duration: float = 0.5
) -> np.ndarray:
    """Mean linear velocity of the free body "object" over ``duration`` seconds."""
    address = model.joint(model.body("object").jntadr[0]).qposadr[0]
    steps = round(duration / model.opt.timestep)
    start = data.qpos[address : address + 3].copy()
    for _ in range(steps):
        mujoco.mj_step(model, data)
    moved = data.qpos[address : address + 3] - start
    return moved / (steps * model.opt.timestep)


def measure_twist(
    model: mujoco.MjModel, data: mujoco.MjData, duration: float = 0.5
) -> np.ndarray:
    """Mean ``qvel`` (linear, then angular) of "object" over ``duration`` seconds."""
    address = model.joint(model.body("object").jntadr[0]).dofadr[0]
    steps = round(duration / model.opt.timestep)
    total = np.zeros(6)
    for _ in range(steps):
        mujoco.mj_step(model, data)
        total += data.qvel[address : address + 6]
    return total / steps
