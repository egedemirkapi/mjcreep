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

`J_n V = 0` only holds for directions in which the contacts react quickly. With
friction as the damper `D` and contact stiffness `K`, a motion settles into
equilibrium with the normals at the rates of `N' K N u = lambda D u`. Modes that
settle within one second are treated as rigid. The slower ones, such as sliding
between two nearly parallel faces, are still moving, and the force the normals
push with now (`efc_force`) is part of their load.

Two earlier versions got this wrong. The first took every normal as rigid: a ball
between walls 0.001 rad from parallel was predicted to be held while it slid at
2.4 mm/s. The second ignored tilts below a fixed angle, about 1 degree for two
contacts: just above it the ball was again predicted to be held, and marked
reliable, while it was still sliding at 1.9 mm/s after 40 s. With the rates, the
ball matches the simulation up to the largest tilt tried (0.05 rad). On the test
scenes, any limit from 0.01 to 10 seconds gives the same ball result.

## Results

CPU, MuJoCo 4.2.0 and 3.8.1. The tests were run on every release from 3.8.0 to
4.2.0. On 3.10 to 3.12 one of them is an expected failure: a pinched cylinder
keeps wobbling there, and the prediction for it is marked unreliable. Releases
before 3.8 are not supported.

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
| 12 mm | 2 ms | 0.26 to 131 | 0.7 to 15 %, one case 189 % | 0.5 to 1.4 % |
| 12 mm | 0.5 ms | 0.38 to 164 | 0.2 to 1.2 % | 0.2 to 1.2 % |
| 20 mm | 2 ms | 0.26 to 132 | 0.4 to 1.5 % | 0.5 to 1.5 % |
| 20 mm | 0.5 ms | 0.13 to 41 | 0.3 to 1.2 %, one case 82 % | 0.3 to 6.5 % |

The 189 % case is a grasp whose contacts vibrate; it is marked unreliable. The
82 % case is marked reliable, so the mark can be wrong. One 20 mm case at 2 ms
has a cone usage of 1.37 and is marked unreliable.

**How far `is_creeping` can be trusted** (`experiments/reliability.py`): 900
random pinch grasps, linear velocity only. "Steady" means the simulated velocity
repeats over two half seconds.

| MuJoCo | marked reliable | wrong by over 5 %, steady | wrong by over 5 %, not steady |
| --- | --- | --- | --- |
| 4.2.0 | 800 | 0 | 18 |
| 3.8.1 | 321 | 2 | 8 |

Far fewer grasps pass on 3.8.1: its multi-contact routine tilts some cylinder
normals by 0.001 rad, many of those grasps wobble, and there is often no steady
motion to predict. Do not read `is_creeping` as a guarantee.

**Objects that turn** (`experiments/rotation.py`): 1500 random pinch grasps with
the centre of mass off the pinch axis, so that gravity also turns the object.
Sizes range from a quarter to four times the base scene, with random mass,
`impratio`, `solref`, `condim`, tilted gravity and settling time. The table counts
grasps that are steady and marked reliable and are wrong by over 5 %. The
prediction is the velocity at one instant, so the window it is compared over
matters.

| MuJoCo | steady and reliable | linear, angular wrong, 0.02 s mean | linear, angular wrong, 0.5 s mean |
| --- | --- | --- | --- |
| 4.2.0 | 1234 | 0, 0 | 1, 0 |
| 3.8.1 | 880 | 0, 3 | 0, 6 |

**What the misses on 3.8.1 have in common.** `is_creeping` also passes a result
that depends on slow modes (`normal_sensitivity` of 0.05 or more) when
`data.qvel` agrees with it. On 3.8.1, every steady miss in the two experiments
above came through that second route:

| MuJoCo 3.8.1, steady grasps | sensitivity under 0.05 | 0.05 or more |
| --- | --- | --- |
| off-centre, angular wrong (0.5 s mean) | 0 of 819 | 6 of 61 |
| centred, linear wrong | 0 of 266 | 2 of 39 |

So if a wrong answer costs more than a missing one, also require
`prediction.normal_sensitivity < 0.05`. It is not a guarantee either: on 4.2.0
the one linear miss of the rotation experiment passes it. It is not the default,
because the ball between tilted walls is predicted correctly only through the
second route.

Three of the angular misses were looked at step by step. Between jerks the
prediction equals `data.qvel`. But every 20 to 160 steps, for one step, one contact
point on a pad is replaced by another, and the object gets a jerk in pitch. The
jerks cancel the predicted pitch rate: in one grasp it is 1.5e-4 rad/s, the
median over 1 s is 1.4e-4 and the mean is -0.03e-4. Each run of jerks starts
within a step of such a change. Tighter solver tolerance and no warmstart do not
remove them. 4.2.0 shows no jerks in these three grasps, and no pitch.

**How long a grasp lasts** (`experiments/holding.py`). `is_creeping` is about one
instant. The grasps of the two experiments above that are marked reliable were
simulated for 10 more seconds, and grouped by how far the predicted speed would
take the object in that time (lengths divided by the scene scale; the pads reach
20 mm down from their middle). "Lost" means the object ended up far below the
pads. Entries are lost / marked reliable.

| MuJoCo, timestep | grasps | under 2 mm | 2 to 10 mm | 10 mm or more |
| --- | --- | --- | --- | --- |
| 4.2.0, 0.5 ms | centred | 0 / 445 | 0 / 269 | 41 / 118 |
| 4.2.0, 0.5 ms | off-centre | 0 / 824 | 1 / 418 | 96 / 196 |
| 3.8.1, 0.5 ms | centred | 0 / 185 | 0 / 110 | 17 / 42 |
| 3.8.1, 0.5 ms | off-centre | 0 / 649 | 1 / 313 | 78 / 134 |
| 4.2.0, 2 ms | centred | 9 / 427 | 6 / 259 | 49 / 114 |
| 4.2.0, 2 ms | off-centre | 0 / 824 | 4 / 419 | 99 / 189 |
| 3.8.1, 2 ms | centred | 2 / 179 | 1 / 99 | 23 / 43 |
| 3.8.1, 2 ms | off-centre | 0 / 646 | 4 / 297 | 75 / 126 |

So use the speed, not only the mark: `is_creeping` can be true for a grasp that
slides off the pads seconds later. At 0.5 ms, grasps predicted to move under
10 mm were almost never lost. At 2 ms some of them are, so part of the losses
there depends on the step size. These are these scenes only, not a bound.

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

- The velocity is the one at this instant. A turning object changes its own
  gravity torque, so it drifts: an off-centre object swings slowly like a damped
  pendulum, and can fall out of the grasp later while `is_creeping` was true.
- Elliptic cones only. No pyramidal cones, no NoSlip.
- The one second limit between rigid and slow modes is a fixed choice.
- The contact stiffness is taken as `K * impedance / R`, ignoring how the
  impedance changes with penetration.
- When the result depends on slow modes (`normal_sensitivity`), it is marked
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
python experiments/rotation.py
python experiments/reliability.py
python experiments/holding.py [timestep]
python experiments/so_arm100.py path/to/mujoco_menagerie/trs_so_arm100 [timestep]
python experiments/normal_motion.py path/to/mujoco_menagerie/trs_so_arm100
```
