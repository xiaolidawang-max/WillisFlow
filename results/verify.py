"""Check the published score tables without using patient data or third-party packages."""

import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METRICS = ("vector_pct", "post_peak_vector_pct", "speed_pct")
FIELDS = ("model", "train_n", "cohort")
GROUPS = {"development": ("V", 6), "public_test": ("P", 6), "truncated_test": ("H", 9)}
TESTS = {(model, size, cohort) for model in ("B1", "E2") for size in ("26", "52")
         for cohort in ("public_test", "truncated_test")}
DEV = ("WillisFlow", "46", "development")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(filename, key, metrics=METRICS):
    records = {}
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            identity = tuple(row[field] for field in FIELDS + key)
            check(identity not in records, f"Duplicate row in {filename} {identity}")
            for metric in metrics:
                value = float(row[metric])
                check(math.isfinite(value) and value >= 0, f"Invalid {metric} for {identity}")
            check(float(row["speed_pct"]) <= float(row["vector_pct"]) + 0.0001,
                  f"Speed error exceeds vector error for {identity}")
            records[identity] = row
    return records


def main():
    summary = read_table("summary.csv", ())
    cases = read_table("per_case.csv", ("alias",))
    phases = read_table("phase_means.csv", ("phase_ms",), ("vector_pct", "speed_pct"))
    check(set(summary) == TESTS | {DEV}, "Unexpected model or cohort")
    expected_cases = set()
    for key, group in summary.items():
        prefix, count = GROUPS[key[2]]
        sampling = "sampled_4096" if key == DEV else "native_grid"
        check(int(group["cases"]) == count and group["spatial_sampling"] == sampling, str(key))
        ids = [key + (f"{prefix}{i:02d}",) for i in range(1, count + 1)]
        expected_cases.update(ids)
        check(all(k in cases and cases[k]["spatial_sampling"] == sampling for k in ids),
              f"Missing or mismatched cases for {key}")
        for metric in METRICS:
            calculated = mean(float(cases[k][metric]) for k in ids)
            # Both the case values and the group means were rounded to four decimal places.
            check(abs(calculated - float(group[metric])) <= 0.000100001,
                  f"{metric} mean does not match for {key}")
    check(set(cases) == expected_cases, "Unexpected case rows")
    check(set(phases) == {k + (str(ms),) for k in TESTS for ms in range(20, 801, 20)},
          "Expected 40 phases per test group")
    for key, row in phases.items():
        check(row["cases"] == summary[key[:3]]["cases"], f"Inconsistent phase count for {key}")
    print(f"Verified {len(summary)} summaries, {len(cases)} case scores and {len(phases)} phase means.")


if __name__ == "__main__":
    main()
