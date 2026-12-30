"""How much the rigid-normal assumption costs on a thin-box SO-ARM100 grasp.

The model assumes no motion along contact normals. This script re-solves it with
the normal motion taken from the simulation instead, leaving all else unchanged.

Usage: python experiments/normal_motion.py path/to/trs_so_arm100
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
from so_arm100 import build, grasp

from mjcreep import predict_creep


def main() -> None:
    model = build(Path(sys.argv[1]), mass=0.1, half_width=0.006, impratio=10)
    model.opt.timestep = 0.0005  # No contact vibration at this step size.
    data = grasp(model)
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jac(
        model, data, jacp, None, data.body("object").xpos, model.body("Fixed_Jaw").id
    )

    def relative(qvel):
        return qvel[dof : dof + 3] - jacp @ qvel

    simulated = relative(data.qvel)
    for label, moving in (("rigid normals", False), ("normal motion given", True)):
        prediction = predict_creep(
            model, data, normal_velocity=data.qvel if moving else None
        )
        error = np.linalg.norm(relative(prediction.qvel) - simulated)
        print(f"{label:20} error {100 * error / np.linalg.norm(simulated):6.2f} %")


if __name__ == "__main__":
    main()
