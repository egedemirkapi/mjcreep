"""Is the creep still right when the object also turns?

1500 pinch grasps with an off-centre mass and random size, mass,
contact settings (impratio, solref, condim), tilted gravity and settling time.
Linear and angular velocity are compared separately. The prediction is the
velocity at one instant, so it is compared with the mean over 0.02 s and also
over 0.5 s, in which a turning object can change its velocity. A grasp counts as
steady as in reliability.py, over linear and angular velocity. The errors are
also counted for the grasps that do not depend on slow modes
(``normal_sensitivity`` under 5 %).

Usage: python experiments/rotation.py
"""

import copy

import mujoco
import numpy as np

from mjcreep import predict_creep
from mjcreep.scenes import measure_twist, pinch

CASES = 1500
WINDOWS = (0.02, 0.5)
SEED = 11


def random_grasp(rng: np.random.Generator, index: int) -> dict:
    shape = ("box", "cylinder", "sphere")[index % 3]
    return dict(
        shape=shape,
        scale=float(2 ** rng.uniform(-2, 2)),
        offset=float(rng.uniform(0.1, 1.0)),
        condim=int(rng.choice([4, 6] if shape == "sphere" else [3, 4, 6])),
        impratio=float(10 ** rng.uniform(0, 2)),
        timeconst=float(rng.choice([0.004, 0.01, 0.02, 0.05])),
        mass=float(10 ** rng.uniform(-2, -0.3)),
        gravity_y=float(rng.uniform(-3, 3)),
        settle=float(rng.choice([1, 3, 6])),
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    # Grasps, then linear and angular errors per window; all and insensitive only.
    groups = ("marked reliable", "also normal_sensitivity < 0.05")
    count = {group: 0 for group in groups}
    wrong = {(group, window): [0, 0] for group in groups for window in WINDOWS}
    for index in range(CASES):
        grasp = random_grasp(rng, index)
        model, data = pinch(**grasp)
        prediction = predict_creep(model, data)
        dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
        predicted = prediction.qvel[dof : dof + 6]
        short = measure_twist(model, copy.copy(data), duration=0.02)
        first = measure_twist(model, data)
        second = measure_twist(model, data)
        steady = np.linalg.norm(second - first) < 0.02 * np.linalg.norm(first)
        if not (steady and prediction.is_creeping):
            continue
        member = groups if prediction.normal_sensitivity < 0.05 else groups[:1]
        for group in member:
            count[group] += 1
        for window, measured in zip(WINDOWS, (short, first), strict=True):
            linear = float(np.linalg.norm(measured[:3]))
            angular = float(np.linalg.norm(measured[3:]))
            error = np.linalg.norm(predicted[:3] - measured[:3])
            linear_wrong = error > 0.05 * linear
            angular_wrong = False
            # Judge rotation only if it moves a point 12 mm (scaled) from the
            # axis at more than 1 % of the linear speed.
            if angular * 0.012 * grasp["scale"] > 0.01 * linear:
                error = np.linalg.norm(predicted[3:] - measured[3:])
                angular_wrong = error > 0.05 * angular
            for group in member:
                wrong[group, window][0] += linear_wrong
                wrong[group, window][1] += angular_wrong

    print(f"MuJoCo {mujoco.__version__}, {CASES} grasps")
    for group in groups:
        print(f"steady, {group}: {count[group]}")
        for window in WINDOWS:
            linear, angular = wrong[group, window]
            print(
                f"  mean over {window} s, wrong by over 5 %: "
                f"{linear} linear, {angular} angular"
            )


if __name__ == "__main__":
    main()
