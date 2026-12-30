"""How often is a prediction marked as reliable, and how often is that wrong?

900 pinch grasps with random mass, squeeze, contact settings, pad mass, settling
time and, for half of them, tilted gravity. A grasp counts as steady if the
simulated velocity in two successive half seconds differs by under 2 %. The
steady grasps marked reliable are also split by whether the result depends on
slow modes (``normal_sensitivity`` of 5 % or more).

Usage: python experiments/reliability.py
"""

import mujoco
import numpy as np

from mjcreep import predict_creep
from mjcreep.scenes import measure_velocity, pinch

SEEDS = (3, 4, 5)
CASES_PER_SEED = 300


def random_grasp(rng: np.random.Generator, index: int, timestep: float = 0.002):
    shape = "cylinder" if index % 3 else str(rng.choice(["box", "sphere"]))
    settle = float(rng.choice([0.3, 1, 3, 6]))
    model, data = pinch(
        shape=shape,
        mass=float(10 ** rng.uniform(-2, -0.3)),
        squeeze=float(rng.uniform(0.0006, 0.004)),
        impratio=float(10 ** rng.uniform(0, 2)),
        timeconst=float(rng.choice([0.004, 0.01, 0.02, 0.05])),
        pad_mass=float(rng.choice([0.02, 0.2, 2])),
        settle=settle,
        timestep=timestep,
    )
    if index % 2:
        model.opt.gravity[:] = [0, rng.uniform(-3, 3), -9.81]
        for _ in range(round(settle / model.opt.timestep)):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
    return model, data


def main() -> None:
    counts = {}
    split = {False: [0, 0], True: [0, 0]}  # depends on slow modes: all, wrong
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for index in range(CASES_PER_SEED):
            model, data = random_grasp(rng, index)
            prediction = predict_creep(model, data)
            dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
            first = measure_velocity(model, data)
            second = measure_velocity(model, data)
            scale = max(float(np.linalg.norm(first)), 1e-12)
            steady = np.linalg.norm(second - first) < 0.02 * scale
            error = np.linalg.norm(prediction.qvel[dof : dof + 3] - first) / scale
            key = (bool(steady), prediction.is_creeping, bool(error < 0.05))
            counts[key] = counts.get(key, 0) + 1
            if steady and prediction.is_creeping:
                slow = prediction.normal_sensitivity >= 0.05
                split[slow][0] += 1
                split[slow][1] += not error < 0.05

    print(f"MuJoCo {mujoco.__version__}, {len(SEEDS) * CASES_PER_SEED} grasps")
    print("sim steady  marked reliable  error < 5 %  count")
    for (steady, reliable, right), count in sorted(counts.items(), reverse=True):
        print(f"{steady!s:10}  {reliable!s:15}  {right!s:11}  {count:5d}")
    for slow, (total, wrong) in split.items():
        name = "over" if slow else "under"
        print(
            f"steady, reliable, sensitivity {name} 0.05: {total}, {wrong} of them wrong"
        )


if __name__ == "__main__":
    main()
