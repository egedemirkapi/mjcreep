"""Compare predicted and simulated creep over contact and grasp parameters."""

import numpy as np

from mjcreep import predict_creep
from mjcreep.scenes import measure_velocity, pinch

CASES = {"defaults": {}}
for key, values in {
    "impratio": [1, 3, 100],
    "mass": [0.01, 0.2, 0.5],
    "squeeze": [0.0005, 0.001, 0.004],
    "timeconst": [0.004, 0.01, 0.05],
    "timestep": [0.0005, 0.005],
    "shape": ["cylinder", "sphere"],
    "condim": [4, 6],
}.items():
    CASES.update({f"{key}={v}": {key: v} for v in values})


def main() -> None:
    print("case                predicted um/s  simulated um/s  error % usage")
    errors = []
    for name, kwargs in CASES.items():
        # The cylinder needs 2 s to settle on MuJoCo 3.8.1.
        model, data = pinch(settle=3.0, **kwargs)
        prediction = predict_creep(model, data)
        dof = model.joint(model.body("object").jntadr[0]).dofadr[0]
        speed = float(np.linalg.norm(prediction.qvel[dof : dof + 3]))
        measured = float(np.linalg.norm(measure_velocity(model, data)))
        error = 100 * (speed / measured - 1)
        note = "" if prediction.is_creeping else "  (not creeping)"
        if prediction.is_creeping:
            errors.append(abs(error))
        print(
            f"{name:18} {1e6 * speed:15.3f} {1e6 * measured:15.3f} "
            f"{error:8.3f} {prediction.cone_usage:5.2f}{note}"
        )
    print(f"\n{len(errors)} creeping cases, worst error {max(errors):.3f} %")


if __name__ == "__main__":
    main()
