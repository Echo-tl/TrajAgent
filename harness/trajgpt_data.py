"""Read prepared TrajGPT visit sequences without loading model dependencies."""
import csv
from math import isfinite


FIELDS = ("x", "y", "arrival_time", "departure_time")
# Small corpora (for example GeoLife, about 8 steps per epoch) otherwise stop before the network has learned.
MIN_TRAIN_STEPS = 120


def effective_epochs(epochs, steps_per_epoch, min_steps=MIN_TRAIN_STEPS):
    """Raise the epoch budget until training makes at least min_steps optimizer steps."""
    if epochs < 1 or steps_per_epoch < 1:
        raise ValueError("TrajGPT needs at least one epoch and one training step per epoch.")
    return max(epochs, -(-min_steps // steps_per_epoch))


def read_visits(path):
    sequences = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sequence_id", "region_id", *FIELDS}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(required))}.")
        for row in reader:
            sequence = row["sequence_id"]
            region = row["region_id"]
            if not sequence or not region:
                raise ValueError(f"{path}: empty sequence or region ID.")
            x, y, arrival, departure = map(float, (row[field] for field in FIELDS))
            visits = sequences.setdefault(sequence, [])
            if (not all(map(isfinite, (x, y, arrival, departure))) or departure < arrival
                    or (visits and arrival < visits[-1][4])):
                raise ValueError(f"{path}: invalid visit in sequence {sequence}.")
            visits.append((region, x, y, arrival, departure))
    if not sequences or any(len(visits) < 2 for visits in sequences.values()):
        raise ValueError(f"{path}: each sequence needs at least two visits.")
    return sequences
