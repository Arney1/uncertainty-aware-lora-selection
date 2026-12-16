
"""Reanalyse v3 primary outcomes with task-level inference.

The experiment has 36 task-seed pairs nested in only six task clusters. This
script uses the six task means as the sign-flip units for the primary tests,
then applies Holm correction across those three tests. Seed-pair tests from the
archived analysis are included only as a labelled sensitivity reference.

Usage:
    python scripts/reanalyze_v3_clusters.py v3-results/<archive>.zip
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import statistics
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

POLICIES = [
    "Full Evaluation",
    "BACS (Usulan v3)",
    "Successive Halving",
    "Random Subset",
    "Staged v2 (Bonferroni)",
]
DELTA_POINTS = 5.0


def archive_member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive member ending in {suffix!r}; found {matches}")
    return matches[0]


def read_csv(zf: zipfile.ZipFile, suffix: str) -> list[dict[str, str]]:
    member = archive_member(zf, suffix)
    with zf.open(member) as handle:
        return list(csv.DictReader(line.decode("utf-8") for line in handle))


def exact_sign_flip(task_means: Sequence[float], alternative: str) -> float:
    values = np.asarray(task_means, dtype=np.float64)
    observed = float(values.mean())
    permuted = [float(np.mean(values * signs)) for signs in itertools.product((-1.0, 1.0), repeat=len(values))]
    if alternative == "less":
        extreme = sum(value <= observed + 1e-12 for value in permuted)
    elif alternative == "greater":
        extreme = sum(value >= observed - 1e-12 for value in permuted)
    else:
        raise ValueError(f"Unsupported alternative: {alternative}")
    return extreme / len(permuted)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def cluster_bootstrap_ci(
    task_means: dict[str, float], alpha: float, seed: int = 12345, n_boot: int = 10000
) -> list[float]:
    names = sorted(task_means)
    values = np.asarray([task_means[name] for name in names], dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[sampled].mean(axis=1)
    return [
        float(np.percentile(means, 100 * alpha / 2)),
        float(np.percentile(means, 100 * (1 - alpha / 2))),
    ]


def outcome(
    rows: Sequence[dict[str, str]],
    field: str,
    policy_a: str,
    policy_b: str,
    alternative: str,
    shift: float = 0.0,
) -> dict[str, Any]:
    by_key: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_key[(row["task"], int(row["seed"]))][row["policy"]] = float(row[field])
    if any(set(values) != set(POLICIES) for values in by_key.values()):
        raise ValueError("Incomplete or duplicate policy coverage for one or more task-seed pairs")

    task_differences: dict[str, list[float]] = defaultdict(list)
    for (task, _seed), values in by_key.items():
        task_differences[task].append(values[policy_a] - values[policy_b])
    task_means = {task: float(np.mean(values)) + shift for task, values in task_differences.items()}
    mean_diff = float(np.mean(list(task_means.values())))
    return {
        "field": field,
        "policy_a": policy_a,
        "policy_b": policy_b,
        "alternative": alternative,
        "n_tasks": len(task_means),
        "n_task_seed_pairs": len(by_key),
        "mean_difference_task_weighted": mean_diff,
        "task_mean_differences": task_means,
        "p_exact_task_sign_flip": exact_sign_flip(list(task_means.values()), alternative),
        "ci95_cluster_bootstrap": cluster_bootstrap_ci(task_means, 0.05),
        "ci90_cluster_bootstrap": cluster_bootstrap_ci(task_means, 0.10),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original v3 results ZIP; left unchanged")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/results-v3-reanalysis.json"),
        help="Path for the derived JSON report",
    )
    args = parser.parse_args()

    with zipfile.ZipFile(args.archive) as zf:
        rows = read_csv(zf, "/results_v3/main_experiment_v3.csv")
        summary_rows = read_csv(zf, "/results_v3/summary_table_v3.csv")
        original_name = archive_member(zf, "/results_v3/hypothesis_tests_v3.json")
        with zf.open(original_name) as handle:
            original_tests = json.load(handle)

    pairs = {(row["task"], int(row["seed"])) for row in rows}
    tasks = sorted({task for task, _seed in pairs})
    if len(rows) != 180 or len(tasks) != 6 or len(pairs) != 36:
        raise ValueError(f"Unexpected main design: rows={len(rows)}, tasks={len(tasks)}, pairs={len(pairs)}")

    h1 = outcome(rows, "total_adapt_time_sec", "BACS (Usulan v3)", "Full Evaluation", "less")
    h2_raw = outcome(rows, "strict_em", "BACS (Usulan v3)", "Full Evaluation", "greater", shift=DELTA_POINTS)
    h3 = outcome(rows, "elim_error", "BACS (Usulan v3)", "Successive Halving", "less")
    primary = [h1, h2_raw, h3]
    adjusted = holm_adjust([item["p_exact_task_sign_flip"] for item in primary])
    for item, p_holm in zip(primary, adjusted):
        item["holm_p_task_level"] = p_holm
        item["supported_at_alpha_005"] = p_holm < 0.05
    h2_raw["noninferiority_margin_points"] = DELTA_POINTS
    h2_raw["mean_raw_em_difference_points"] = h2_raw["mean_difference_task_weighted"] - DELTA_POINTS
    h2_raw["task_mean_differences_shifted_for_test"] = dict(h2_raw["task_mean_differences"])
    h2_raw["task_mean_differences_raw_points"] = {
        task: value - DELTA_POINTS for task, value in h2_raw["task_mean_differences"].items()
    }
    h2_raw["ci95_cluster_bootstrap_raw_points"] = [x - DELTA_POINTS for x in h2_raw["ci95_cluster_bootstrap"]]
    h2_raw["ci90_cluster_bootstrap_raw_points"] = [x - DELTA_POINTS for x in h2_raw["ci90_cluster_bootstrap"]]
    h2_raw["ci90_lower_bound_above_minus_delta"] = (
        h2_raw["ci90_cluster_bootstrap_raw_points"][0] > -DELTA_POINTS
    )
    h2_raw["mean_difference_task_weighted"] -= DELTA_POINTS
    h2_raw["field"] = "strict_em_difference_points (BACS - Full; task-level test shifted by +5 points)"
    h2_raw["alternative"] = "greater than -5 points"
    h2_raw["supported_at_alpha_005"] = (
        h2_raw["holm_p_task_level"] < 0.05 and h2_raw["ci90_lower_bound_above_minus_delta"]
    )

    means: dict[str, dict[str, float]] = {}
    for policy in POLICIES:
        selected = [row for row in rows if row["policy"] == policy]
        means[policy] = {
            "n": len(selected),
            "mean_selection_evals": statistics.fmean(float(row["sel_evals"]) for row in selected),
            "mean_warmstart_evals": statistics.fmean(float(row["warmstart_evals"]) for row in selected),
            "mean_optimizer_evals": statistics.fmean(float(row["opt_evals"]) for row in selected),
            "mean_total_evals": statistics.fmean(float(row["total_evals"]) for row in selected),
            "mean_total_adaptation_seconds": statistics.fmean(float(row["total_adapt_time_sec"]) for row in selected),
            "mean_strict_em_percent": statistics.fmean(float(row["strict_em"]) for row in selected),
            "mean_elimination_error": statistics.fmean(float(row["elim_error"]) for row in selected),
        }
    bacs = means["BACS (Usulan v3)"]
    full = means["Full Evaluation"]
    means["BACS (Usulan v3)"]["total_evaluation_reduction_vs_full_percent"] = (
        100 * (1 - bacs["mean_total_evals"] / full["mean_total_evals"])
    )
    means["BACS (Usulan v3)"]["adaptation_time_reduction_vs_full_percent"] = (
        100 * (1 - bacs["mean_total_adaptation_seconds"] / full["mean_total_adaptation_seconds"])
    )
    vram = {row["policy"]: float(row["peak_vram_max_mb"]) for row in summary_rows}

    original_primary = original_tests["primary"]
    original_seed_pair_p = {
        name: {
            "p_seed_pair": values.get("signflip_p_seed_pairs", values.get("signflip_p_noninf_seed_pairs")),
            "holm_p_used_in_archived_summary": values.get("holm_p_primary_family"),
        }
        for name, values in original_primary.items()
    }

    result = {
        "analysis": "task-cluster reanalysis; primary exact sign-flip unit is task mean (six tasks)",
        "source_archive": args.archive.name,
        "run_signature": original_tests["run_signature"],
        "n_tasks": len(tasks),
        "n_task_seed_pairs": len(pairs),
        "primary": {
            "H1_time_BACS_minus_Full": h1,
            "H2_noninferiority_EM": h2_raw,
            "H3_elimination_BACS_minus_SH": h3,
        },
        "archived_seed_pair_primary_tests_not_used_for_inference": original_seed_pair_p,
        "mean_metrics": means,
        "peak_vram_max_mb_by_policy": vram,
        "vram_reporting_threshold_mb": 8192,
        "caveats": [
            "Only six task clusters; task-level exact sign-flip p-values are discrete and low-powered.",
            "The original exported summary applied Holm to 36 task-seed p-values; those values are retained only as a sensitivity reference because seeds are nested within tasks.",
            "The 90% and 95% percentile cluster bootstrap intervals use six clusters and should be interpreted cautiously.",
            "This reanalysis corrects inference, not the experiment design or missing provenance; it does not add independent tasks, hardware repeats, or a signed timestamped preregistration.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    for name, item in result["primary"].items():
        raw_p = item["p_exact_task_sign_flip"]
        print(f"{name}: task-level p={raw_p:.6g}, Holm p={item['holm_p_task_level']:.6g}, supported={item['supported_at_alpha_005']}")
    print(f"BACS vs Full: {bacs['mean_total_adaptation_seconds']:.3f}s vs {full['mean_total_adaptation_seconds']:.3f}s; "
          f"strict EM {bacs['mean_strict_em_percent']:.3f}% vs {full['mean_strict_em_percent']:.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
