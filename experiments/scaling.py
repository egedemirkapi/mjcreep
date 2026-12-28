"""How creep depends on quantities that a static grasp should not care about.

The pads do not move tangentially, so their mass has no physical effect on a held
object. In MuJoCo it does: the regularizer R of each contact is scaled by the
inverse weight of both bodies.
"""

import numpy as np

from mjcreep import predict_creep
from mjcreep.scenes import measure_velocity, pinch


def main() -> None:
    print(
        f"{'pad kg':>7} {'object kg':>9} {'predicted um/s':>15} {'simulated um/s':>15}"
    )
    for pad_mass in (0.02, 0.2, 2.0):
        for mass in (0.01, 0.1):
            model, data = pinch(mass=mass, pad_mass=pad_mass)
            dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
            predicted = np.linalg.norm(predict_creep(model, data).qvel[dof : dof + 3])
            measured = np.linalg.norm(measure_velocity(model, data))
            print(
                f"{pad_mass:7.2f} {mass:9.2f} {1e6 * predicted:15.2f} "
                f"{1e6 * measured:15.2f}"
            )


if __name__ == "__main__":
    main()
