import csv
import random

from fraudlens.ingestion import EXPECTED_COLUMNS

HEADER = list(EXPECTED_COLUMNS)


def synthetic_rows(times, seed=0, fraud_every=7):
    """Rows with the given Time values and random features."""
    rng = random.Random(seed)
    rows = []
    for i, t in enumerate(times):
        row = {f"V{k}": f"{rng.gauss(0, 1):.6f}" for k in range(1, 29)}
        row["Time"] = str(t)
        row["Amount"] = f"{rng.uniform(0, 500):.2f}"
        row["Class"] = "1" if i % fraud_every == 0 else "0"
        rows.append(row)
    return rows


def write_dataset(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path
