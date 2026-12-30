# mjcreep

A held object slowly slides out of a MuJoCo gripper, even when the friction cone
says it should stick. `mjcreep` computes that creep velocity from one simulation
state, without stepping.

```python
from mjcreep import predict_creep

prediction = predict_creep(model, data)  # data: a settled grasp
prediction.qvel  # predicted creep, laid out like data.qvel
prediction.is_creeping  # False if something slides outright or is not held
```

## Background and prior work

The creep itself is known and intended. MuJoCo regularizes friction, and friction
dimensions have no position term, so a constant tangential load gives a constant
slip velocity. See
[slow slippage](https://mujoco.readthedocs.io/en/latest/modeling.html) in the
MuJoCo docs, the report with measurements in
[mujoco#3328](https://github.com/google-deepmind/mujoco/issues/3328) and the doc
change [mujoco#3526](https://github.com/google-deepmind/mujoco/pull/3526). The
NoSlip solver suppresses it.

The docs say the rate depends on parameters, load and geometry, and give no way
to compute it. The equations used here follow directly from MuJoCo's documented
constraint model; this is not new physics. What this adds is a small tested solver
for the rate of a whole mechanism, and measurements of where it holds. A search of
the MuJoCo issues and one web search found no existing tool that does this, which
is not proof that none exists.

## Method

A friction row (contact friction in an elliptic cone, or joint friction loss)
that is inside its limit pushes back with `f = -(B / R) J V`: it is a viscous
damper, with `B` and `R` read from `data.efc_KBIP` and `data.efc_R`. Contact
normals and limits are much stiffer than the motion is fast, so `J_n V = 0`.
The velocity `V` is then the solution of one small linear system under those
constraints. See `mjcreep/predict.py`.

`J_n V = 0` is read with a tolerance. Normals that differ by less than about half
a degree count as parallel, because a soft contact gives way across such a tilt.
The force the normals push with now (`efc_force`) is part of the load, so the
tilt still acts on the motion, as a push and not as a wall.

An earlier version took every reported normal as rigid. That was wrong in two
ways: a ball between walls 0.001 rad from parallel was predicted to be held,
while the simulation slides at 2.4 mm/s, and the thin-box arm grasps below were
off by 13 to 20 %.

## Results

CPU, MuJoCo 4.2.0 and 3.8.1.

**Two pads pinching an object** (`experiments/sweep.py`): 19 cases varying
`impratio`, mass, squeeze, `solref`, timestep, shape and `condim`, each settled
for 3 s. Creep from 7.7 to 766 um/s. Predicted and simulated speeds agree to the
three printed decimals (in um/s) in all of them, on both versions. This is the
easy case: symmetric and fully settled.

**SO-ARM100 gripper from MuJoCo Menagerie** (`experiments/so_arm100.py`,
menagerie commit `0b8773a`), a box held by mesh and pad contacts, with the arm
joints, friction loss and servos included. Error is the norm of the velocity
difference relative to the simulated speed.

| box | timestep | simulated um/s | error, 4.2.0 | error, 3.8.1 |
| --- | --- | --- | --- | --- |
| 12 mm | 2 ms | 0.26 to 131 | 0.7 to 15 %, one case 64 % | 0.7 to 1.3 % |
| 12 mm | 0.5 ms | 0.38 to 164 | 1.5 to 2.0 % | 1.5 to 2.1 % |
| 20 mm | 2 ms | 0.26 to 132 | 0.4 to 1.5 % | 0.5 to 3.0 % |
| 20 mm | 0.5 ms | 0.13 to 41 | 0.3 to 2.2 %, two cases 97 and 98 % | 0.3 to 10 %, three cases 47 to 111 % |

The bad cases are grasps that are not at rest: at 2 ms the contacts vibrate, and
at 0.5 ms some 20 mm grasps are still rearranging (up to 10 contacts). The table
prints a number for every case, whether or not the prediction is marked reliable.
One 20 mm case has a cone usage of 1.37 and is marked unreliable.

**How far `is_creeping` can be trusted** (`experiments/reliability.py`): 900
random pinch grasps. "Steady" means the simulated velocity repeats over two half
seconds.

| MuJoCo | marked reliable | wrong by over 5 %, steady | wrong by over 5 %, not steady |
| --- | --- | --- | --- |
| 4.2.0 | 804 | 0 | 17 |
| 3.8.1 | 327 | 2 | 9 |

Far fewer grasps pass on 3.8.1: its multi-contact routine tilts some cylinder
normals by 0.001 rad, many of those grasps wobble, and there is often no steady
motion to predict. Do not read `is_creeping` as a guarantee.

**Gripper mass changes creep** (`experiments/scaling.py`). The pads do not move
tangentially, so their mass should not matter to a held object. In MuJoCo it does,
because `R` is scaled by the inverse weight of both bodies:

| pad mass | 10 g object | 100 g object |
| --- | --- | --- |
| 20 g | 92 um/s | 368 um/s |
| 200 g | 64 um/s | 92 um/s |
| 2 kg | 62 um/s | 64 um/s |

For sim-to-real work this means the same grasp creeps at a different speed on a
light and a heavy gripper with identical contact settings.

## Limits

- Elliptic cones only. No pyramidal cones, no NoSlip.
- The half-degree tolerance is a fixed choice, not derived from contact stiffness.
  A larger real tilt is treated as rigid.
- When the result depends on small tilts (`normal_sensitivity`), it is marked
  reliable only if `data.qvel` already agrees with it (`state_mismatch`). In that
  case it confirms the state and explains it more than it predicts it.
- The grasp must have settled. With a 0.1 ms timestep, one thin-box grasp that was
  still rearranging after 1.5 s was off by more than 90 % in an earlier version of
  this code; that run was not repeated.
- Quasi-static: vibration and inertia are ignored.
- Tested with contacts, joint friction loss and position servos. Tendons,
  equality constraints and other actuator types are untested.
- Simulation only. Nothing here has been compared with a real gripper.

## Run it

```bash
pip install -e ".[dev]"
pytest
python experiments/sweep.py
python experiments/scaling.py
python experiments/reliability.py
python experiments/so_arm100.py path/to/mujoco_menagerie/trs_so_arm100 [timestep]
python experiments/normal_motion.py path/to/mujoco_menagerie/trs_so_arm100
```
