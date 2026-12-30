"""How long does a grasp last that is marked as creeping?

``is_creeping`` speaks about one instant. Here the grasps of reliability.py and
rotation.py that are marked reliable are simulated for 10 more seconds. An
object is lost if it ends up 50 mm (times the scene scale) below the pads. The
grasps are grouped by the distance that the predicted speed gives for those
10 s, divided by the scene scale. At scale 1 the pads reach 20 mm down from
their middle.

Usage: python experiments/holding.py [timestep]
"""

import sys

import mujoco
import numpy as np
import reliability
import rotation

from mjcreep import predict_creep
from mjcreep.scenes import pinch

SECONDS = 10
BINS = (0.002, 0.01)  # metres


def grasps(timestep: float):
    """Yield (set name, scene scale, model, data) for both experiments."""
    for seed in reliability.SEEDS:
        rng = np.random.default_rng(seed)
        for index in range(reliability.CASES_PER_SEED):
            yield "centred", 1.0, *reliability.random_grasp(rng, index, timestep)
    rng = np.random.default_rng(rotation.SEED)
    for index in range(rotation.CASES):
        grasp = rotation.random_grasp(rng, index)
        model, data = pinch(**grasp, timestep=timestep)
        yield "off-centre", grasp["scale"], model, data


def main() -> None:
    timestep = float(sys.argv[1]) if len(sys.argv) > 1 else 0.002
    counts = {}
    for name, scale, model, data in grasps(timestep):
        prediction = predict_creep(model, data)
        if not prediction.is_creeping:
            continue
        joint = model.joint(model.body("object").jntadr[0])
        dof, height = joint.dofadr[0], joint.qposadr[0] + 2
        speed = float(np.linalg.norm(prediction.qvel[dof : dof + 3]))
        group = int(np.searchsorted(BINS, speed * SECONDS / scale))
        for _ in range(round(SECONDS / timestep)):
            mujoco.mj_step(model, data)
        total, lost = counts.get((name, group), (0, 0))
        dropped = bool(data.qpos[height] < -0.05 * scale)
        counts[name, group] = (total + 1, lost + dropped)

    print(f"MuJoCo {mujoco.__version__}, timestep {timestep} s")
    print(f"{'grasps':11} {'predicted in 10 s':>18} {'marked':>7} {'lost':>5}")
    labels = ("under 2 mm", "2 to 10 mm", "10 mm or more")
    for (name, group), (total, lost) in sorted(counts.items()):
        print(f"{name:11} {labels[group]:>18} {total:7d} {lost:5d}")


if __name__ == "__main__":
    main()
