import mujoco
import numpy as np
import pytest

from mjcreep import predict_creep
from mjcreep.scenes import measure_twist, measure_velocity, pinch


def object_velocity(model, data):
    dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
    return predict_creep(model, data).qvel[dof : dof + 3]


def settle(xml, seconds=1.0, **fields):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for name, value in fields.items():
        getattr(data, name)[:] = value
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"impratio": 1},
        {"shape": "sphere"},
        {"shape": "sphere", "condim": 6},
        {"mass": 0.5, "squeeze": 0.001},
        {"timeconst": 0.004, "timestep": 0.0005},
    ],
)
def test_pinch_matches_simulation(kwargs):
    model, data = pinch(**kwargs)
    assert predict_creep(model, data).is_creeping
    predicted = object_velocity(model, data)
    measured = measure_velocity(model, data)
    np.testing.assert_allclose(predicted, measured, rtol=1e-3, atol=1e-9)


@pytest.mark.xfail(
    (3, 10) <= tuple(int(x) for x in mujoco.__version__.split(".")[:2]) <= (3, 12),
    reason="the cylinder keeps wobbling, so predict_creep does not rely on it",
    strict=True,
)
def test_jittering_tilts_of_a_settled_cylinder():
    # Some MuJoCo versions tilt these normals by 0.001 rad, although the pad faces
    # are flat. On 3.8 and 3.9 the grasp then needs 2 s to settle.
    model, data = pinch(shape="cylinder", settle=3.0)
    assert predict_creep(model, data).is_creeping
    predicted = object_velocity(model, data)
    measured = measure_velocity(model, data)
    np.testing.assert_allclose(predicted, measured, rtol=1e-3, atol=1e-9)


@pytest.mark.parametrize(("shape", "condim"), [("box", 3), ("sphere", 4)])
@pytest.mark.parametrize("scale", [0.25, 1.0, 4.0])
def test_off_centre_object_turns_as_predicted(shape, condim, scale):
    # The sphere is held against turning by torsional friction alone.
    model, data = pinch(shape=shape, condim=condim, scale=scale, offset=0.5, settle=3.0)
    prediction = predict_creep(model, data)
    assert prediction.is_creeping
    dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
    predicted = prediction.qvel[dof : dof + 6]
    # Short window: turning changes the gravity torque, and with it the velocity.
    measured = measure_twist(model, data, duration=0.02)
    np.testing.assert_allclose(predicted[:3], measured[:3], rtol=0.01, atol=1e-7)
    np.testing.assert_allclose(predicted[3:], measured[3:], rtol=0.01, atol=1e-6)
    # It does turn, far above the tolerance. The rate falls as 1 / size.
    assert np.linalg.norm(measured[3:]) * scale > 1e-3


def test_speed_is_inverse_in_impratio():
    low = np.linalg.norm(object_velocity(*pinch(impratio=2)))
    high = np.linalg.norm(object_velocity(*pinch(impratio=20)))
    assert low / high == pytest.approx(10, rel=1e-4)


def test_pad_mass_changes_creep():
    light = np.linalg.norm(object_velocity(*pinch(mass=0.1, pad_mass=0.02)))
    heavy = np.linalg.norm(object_velocity(*pinch(mass=0.1, pad_mass=2.0)))
    # R scales with 1 / m_object + 1 / m_pad, the load with m_object.
    assert light / heavy == pytest.approx((1 + 0.1 / 0.02) / (1 + 0.1 / 2.0), rel=1e-3)


@pytest.mark.parametrize("jacobian", ["dense", "sparse"])
def test_box_on_a_slope(jacobian):
    xml = f"""
    <mujoco>
      <option cone="elliptic" gravity="2 1 -9.81" jacobian="{jacobian}"/>
      <worldbody>
        <geom type="plane" size="5 5 0.1"/>
        <body name="object" pos="0 0 0.05">
          <freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.3"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model, data = settle(xml)
    predicted = object_velocity(model, data)
    measured = measure_velocity(model, data)
    np.testing.assert_allclose(predicted[:2], measured[:2], rtol=1e-3)


@pytest.mark.parametrize("force", ['qfrc_applied="0.3"', 'xfrc="0.3"'])
def test_joint_friction_loss(force):
    xml = """
    <mujoco>
      <option gravity="0 0 0" cone="elliptic"/>
      <worldbody>
        <body name="object">
          <joint type="slide" axis="1 0 0" frictionloss="1" damping="0.5"/>
          <geom size="0.1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    if force.startswith("xfrc"):
        data.xfrc_applied[1, 0] = 0.3
    else:
        data.qfrc_applied[0] = 0.3
    for _ in range(1000):
        mujoco.mj_step(model, data)
    prediction = predict_creep(model, data)
    assert prediction.is_creeping
    assert prediction.qvel[0] == pytest.approx(data.qvel[0], rel=1e-3)


def test_free_fall_is_reported():
    xml = """
    <mujoco><option cone="elliptic"/><worldbody>
      <body><freejoint/><geom size="0.1"/></body>
    </worldbody></mujoco>
    """
    prediction = predict_creep(*settle(xml, seconds=0.0))
    assert prediction.unresisted_load > 0.99
    assert not prediction.is_creeping


def test_sliding_is_reported():
    xml = """
    <mujoco><option cone="elliptic" gravity="3 0 -4"/><worldbody>
      <geom type="plane" size="5 5 0.1" friction="0.5"/>
      <body pos="0 0 0.05"><freejoint/>
        <geom type="box" size="0.2 0.2 0.05" friction="0.5"/></body>
    </worldbody></mujoco>
    """
    prediction = predict_creep(*settle(xml, seconds=0.5))
    assert not prediction.is_creeping


def test_sliding_on_the_cone_surface_is_reported():
    # Too heavy for this squeeze. Sliding raises the normal force until the
    # friction limit equals the load, so the usage is 1 to within rounding.
    model, data = pinch(
        shape="sphere",
        mass=0.123,
        squeeze=0.00096,
        impratio=24,
        timeconst=0.05,
        settle=0.3,
    )
    prediction = predict_creep(model, data)
    predicted = object_velocity(model, data)
    assert np.linalg.norm(measure_velocity(model, data)) > 10 * np.linalg.norm(
        predicted
    )
    assert prediction.cone_usage > 0.999
    assert not prediction.is_creeping


def test_load_above_friction_loss_is_reported():
    xml = """
    <mujoco><option gravity="0 0 0" cone="elliptic"/><worldbody>
      <body><joint type="slide" frictionloss="1" damping="5"/><geom size="0.1"/></body>
    </worldbody></mujoco>
    """
    prediction = predict_creep(*settle(xml, seconds=2.0, qfrc_applied=3.0))
    assert prediction.cone_usage > 1
    assert not prediction.is_creeping


# A ball between two walls that are slightly off parallel (tilt in radians).
_WEDGE = """
<mujoco><option cone="elliptic"/><worldbody>
  <geom type="plane" pos="-0.099 0 0" zaxis="1 0 {tilt}" size="1 1 0.1"/>
  <geom type="plane" pos="0.099 0 0" zaxis="-1 0 {tilt}" size="1 1 0.1"/>
  <body name="object"><freejoint/><geom size="0.1" mass="0.1"/></body>
</worldbody></mujoco>
"""


@pytest.mark.parametrize("tilt", [0.001, 0.012, 0.03, 0.05])
def test_soft_contacts_give_way_across_a_small_tilt(tilt):
    # Taken as rigid, these walls would hold the ball. In the simulation it slides.
    model, data = settle(_WEDGE.format(tilt=tilt), seconds=0.2)
    prediction = predict_creep(model, data)
    assert prediction.is_creeping
    assert prediction.normal_sensitivity > 0.05
    predicted = object_velocity(model, data)
    # The slide dies out over many seconds, so compare over a short window.
    measured = measure_velocity(model, data, duration=0.02)
    np.testing.assert_allclose(predicted, measured, rtol=0.01, atol=1e-9)


def test_tilt_dependent_result_needs_the_state_to_agree():
    model, data = settle(_WEDGE.format(tilt=0.001), seconds=0.2)
    data.qvel[:] = 0  # As if the ball were not moving.
    mujoco.mj_forward(model, data)
    prediction = predict_creep(model, data)
    assert prediction.state_mismatch > 0.5
    assert not prediction.is_creeping


@pytest.mark.parametrize("option", ['cone="pyramidal"', 'noslip_iterations="3"'])
def test_unsupported_options_raise(option):
    cone = "" if "cone" in option else 'cone="elliptic"'
    xml = f"<mujoco><option {option} {cone}/></mujoco>"
    model = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(ValueError):
        predict_creep(model, mujoco.MjData(model))
