"""Official DOSE-I Challenge evaluation metrics (recording- and dose-balanced MAE & Direction Macro-F1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

METRICS = [
    "balanced_mae",
    "mae_positive_dose",
    "mae_positive_target_1",
    "mae_positive_target_gt1",
    "mae_0mg",
    "direction_macro_f1",
]


def recording_weights(recordings, mask) -> np.ndarray:
    recordings = np.asarray(recordings)
    mask = np.asarray(mask, dtype=bool)
    weights = np.zeros(len(recordings), dtype=np.float64)
    if mask.any():
        _, inverse, counts = np.unique(recordings[mask], return_inverse=True, return_counts=True)
        weights[mask] = 1.0 / (len(counts) * counts[inverse])
    return weights


def balanced_weights(recordings, doses) -> np.ndarray:
    doses = np.asarray(doses)
    if not ((doses > 0).any() and (doses == 0).any()):
        raise ValueError("Both dose strata (0mg and >0mg) are required for the primary score.")
    return (recording_weights(recordings, doses > 0) + recording_weights(recordings, doses == 0)) / 2.0


def score_predictions(y, prediction, direction, predicted_direction, doses, recordings) -> dict:
    """MOAA/S labels and predictions are 1-based integers in {1..5}; directions are strings or ints."""
    y, prediction, doses = map(np.asarray, (y, prediction, doses))
    errors = np.abs(y - prediction)
    result = {"balanced_mae": float(errors @ balanced_weights(recordings, doses))}
    for name, mask in {
        "mae_positive_dose": doses > 0,
        "mae_positive_target_1": (doses > 0) & (y == 1),
        "mae_positive_target_gt1": (doses > 0) & (y > 1),
        "mae_0mg": doses == 0,
    }.items():
        result[name] = float(errors @ recording_weights(recordings, mask)) if mask.any() else float("nan")
    labels = (
        ["less_responsive", "unchanged", "more_responsive"]
        if np.asarray(direction).dtype.kind in "OUS"
        else [0, 1, 2]
    )
    result["direction_macro_f1"] = float(
        f1_score(direction, predicted_direction, labels=labels, average="macro", zero_division=0)
    )
    return result


def score_frame(frame) -> dict:
    return score_predictions(
        frame.target_moaas,
        frame.predicted_moaas,
        frame.target_direction,
        frame.predicted_direction,
        frame.index_dose_mg,
        frame.recording_id,
    )
