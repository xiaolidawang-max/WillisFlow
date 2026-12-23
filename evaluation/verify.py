"""Check the published score tables without using patient data or third-party packages."""

import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent / "results"
METRICS = ("vector_pct", "post_peak_vector_pct", "speed_pct")
FIELDS = ("model", "train_n", "cohort")
GROUPS = {"development": ("V", 6), "public_test": ("P", 6), "truncated_test": ("H", 9)}
TESTS = {
    (model, size, cohort)
    for model in ("B1", "E2")
    for size in ("26", "52")
    for cohort in ("public_test", "truncated_test")
}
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
            check(
                float(row["speed_pct"]) <= float(row["vector_pct"]) + 0.0001,
                f"Speed error exceeds vector error for {identity}",
            )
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
        check(
            all(k in cases and cases[k]["spatial_sampling"] == sampling for k in ids),
            f"Missing or mismatched cases for {key}",
        )
        for metric in METRICS:
            calculated = mean(float(cases[k][metric]) for k in ids)
            # Both the case values and the group means were rounded to four decimal places.
            check(
                abs(calculated - float(group[metric])) <= 0.000100001,
                f"{metric} mean does not match for {key}",
            )
    check(set(cases) == expected_cases, "Unexpected case rows")
    check(
        set(phases) == {k + (str(ms),) for k in TESTS for ms in range(20, 801, 20)},
        "Expected 40 phases per test group",
    )
    for key, row in phases.items():
        check(row["cases"] == summary[key[:3]]["cases"], f"Inconsistent phase count for {key}")
    print("全周期速度矢量相对误差（按病例等权平均）")
    print(
        f"WillisFlow · 46 人训练 · 开发验证 6 例（固定抽样）  {float(summary[DEV]['vector_pct']):.2f}%"
    )
    print("\n历史模型（全网格）      公开测试 6 例    院内截断 9 例")
    for model, size in sorted({(m, n) for m, n, _ in TESTS}):
        public = float(summary[model, size, "public_test"]["vector_pct"])
        external = float(summary[model, size, "truncated_test"]["vector_pct"])
        print(f"{model} · {size} 人训练          {public:6.2f}%          {external:6.2f}%")
    print(f"\n已核对 {len(summary)} 行汇总、{len(cases)} 条逐例评分和 {len(phases)} 条时相均值。")


if __name__ == "__main__":
    main()
