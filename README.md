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

## Results

MuJoCo 4.2.0, CPU. See Limits for what differs on 3.8.1.

**Two pads pinching an object** (`experiments/sweep.py`): 19 cases varying
`impratio`, mass, squeeze, `solref`, timestep, shape and `condim`. Creep from 7.7
to 766 um/s. Predicted and simulated speeds agree to the three printed decimals
(in um/s) in all of them. This is the easy case: symmetric and fully settled.

**SO-ARM100 gripper from MuJoCo Menagerie** (`experiments/so_arm100.py`,
menagerie commit `bf75643`), a box held by mesh and pad contacts, with the arm
joints, friction loss and servos included. Error is the norm of the velocity
difference relative to the simulated speed.

| box | jaw servo | contacts | simulated um/s | error |
| --- | --- | --- | --- | --- |
| 20 mm wide | at torque limit | 4 to 6 | 0.26 to 132 | 0.5 to 1.5 % |
| 12 mm wide | below limit | 6 | 0.26 to 131 | 13 to 20 % |

**Why the thin box is worse** (`experiments/normal_motion.py`). Its soft mesh
contacts are still loading very slowly, so `J_n V` is not zero. Giving the solver
the simulated normal motion, and changing nothing else, takes the error from
22.6 % to 0.05 % (timestep 0.5 ms). So in that case the friction model holds and
the rigid-normal assumption is what fails.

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
- Rigid normals are fragile when contact normals are tilted very slightly. With
  MuJoCo 3.8.1 the cylinder case of the sweep has normals 0.001 rad from parallel,
  and the predicted creep is wrong by 98 %. `normal_sensitivity` detects this and
  `is_creeping` turns False; it does not recover the right value. MuJoCo 4.2.0
  gives exact normals there and the prediction is right.
- The grasp must have settled. With a 0.1 ms timestep, one thin-box grasp that was
  still rearranging after 1.5 s was off by more than 90 %; after 12 s it was off
  by 9 %.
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
python experiments/so_arm100.py path/to/mujoco_menagerie/trs_so_arm100
python experiments/normal_motion.py path/to/mujoco_menagerie/trs_so_arm100
```
