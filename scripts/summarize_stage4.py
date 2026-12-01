"""Summarize per-run Stage 4 metrics and pool DOMIAS scores across seeds.

    python scripts/summarize_stage4.py --results results/stage4 --out reports/tables/stage4_summary.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from tabstruct.eval.privacy import membership_metrics

METRIC_PATHS = {
    "test_nll": "source_nll_test",
    "tvd_mean": "tvd_test.tvd_mean",
    "tvd_1way": "tvd_test.tvd_1way",
    "tvd_2way": "tvd_test.tvd_2way",
    "tstr_accuracy": "tstr.tstr_accuracy",
    "tstr_auc": "tstr.tstr_auc",
    "domias_random_auc_per_seed": "domias_random.auc",
    "domias_random_tpr_per_seed": "domias_random.tpr_at_fpr",
    "domias_outlier_auc_per_seed": "domias_outlier.auc",
    "domias_outlier_tpr_per_seed": "domias_outlier.tpr_at_fpr",
    # Targets identical to another training row cannot be separated by any attack.
    "domias_random_dup_rate_member": "domias_random.dup_rate_member",
    "domias_random_dup_rate_nonmember": "domias_random.dup_rate_nonmember",
    "domias_outlier_dup_rate_member": "domias_outlier.dup_rate_member",
    "domias_outlier_dup_rate_nonmember": "domias_outlier.dup_rate_nonmember",
    "domias_random_unique_auc_per_seed": "domias_random_unique.auc",
    "domias_outlier_unique_auc_per_seed": "domias_outlier_unique.auc",
}
# Pooled modes. `<mode>_unique` keeps only targets with no other identical training row
# (same rule for members and non-members); only its AUC is reported.
POOLED_MODES = ("random", "outlier", "random_unique", "outlier_unique")


def _nested(data: dict, dotted: str):
    value = data
    for key in dotted.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _mean_ci(values: list[float], confidence: float = 0.95) -> tuple[float | None, float | None, float | None]:
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return None, None, None
    mean = float(x.mean())
    if len(x) < 2:
        return mean, None, None
    half = float(student_t.ppf((1 + confidence) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mean, mean - half, mean + half


def _pooled_bootstrap(
    score_groups: list[tuple[np.ndarray, np.ndarray]],
    fpr: float,
    rng: np.random.Generator,
    draws: int,
) -> dict[str, float | int | None]:
    if not score_groups:
        return {"pooled_auc": None, "pooled_tpr_at_fpr": None,
                "auc_ci_low": None, "auc_ci_high": None,
                "tpr_ci_low": None, "tpr_ci_high": None, "n_seeds": 0}

    def calculate(groups):
        scores = np.concatenate([pair[0] for pair in groups])
        labels = np.concatenate([pair[1] for pair in groups])
        return membership_metrics(scores, labels, fpr=fpr)

    observed = calculate(score_groups)
    auc_samples, tpr_samples = [], []
    for _ in range(draws):
        selected = rng.integers(0, len(score_groups), size=len(score_groups))
        metric = calculate([score_groups[i] for i in selected])
        auc_samples.append(metric["auc"])
        tpr_samples.append(metric["tpr_at_fpr"])
    return {
        "pooled_auc": observed["auc"],
        "pooled_tpr_at_fpr": observed["tpr_at_fpr"],
        "auc_ci_low": float(np.quantile(auc_samples, 0.025)),
        "auc_ci_high": float(np.quantile(auc_samples, 0.975)),
        "tpr_ci_low": float(np.quantile(tpr_samples, 0.025)),
        "tpr_ci_high": float(np.quantile(tpr_samples, 0.975)),
        "n_seeds": len(score_groups),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results/stage4")
    parser.add_argument("--out", default="reports/tables/stage4_summary.csv")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=285)
    parser.add_argument("--fpr", type=float, default=0.01)
    args = parser.parse_args()
    if args.bootstrap < 1:
        raise SystemExit("--bootstrap must be at least 1")

    rows = []
    score_data: dict[tuple, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    root = Path(args.results)
    # Layout under `root` (e.g. results/stage4): <dataset>/n<n>/<variant>/seed<s>/metrics.json
    for path in sorted(root.glob("*/n*/*/seed*/metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        dataset, n_tag, variant, seed_tag = path.parent.relative_to(root).parts
        key = (dataset, n_tag.removeprefix("n"), variant)
        row = {"dataset": dataset, "n": key[1], "variant": variant,
               "seed": int(seed_tag.removeprefix("seed"))}
        for name, dotted in METRIC_PATHS.items():
            row[name] = _nested(data, dotted)
        rows.append(row)

        score_path = path.parent / "domias_scores.json"
        if score_path.exists():
            score_json = json.loads(score_path.read_text(encoding="utf-8"))
            for mode in ("random", "outlier"):
                payload = score_json.get(mode)
                if not payload:
                    continue
                scores = np.asarray(payload["scores"], dtype=float)
                labels = np.asarray(payload["is_member"], dtype=bool)
                score_data.setdefault((*key, mode), {})[seed_tag] = (scores, labels)
                if "loo_duplicates" in payload:
                    keep = np.asarray(payload["loo_duplicates"]) == 0
                    if labels[keep].any() and (~labels[keep]).any():
                        score_data.setdefault((*key, f"{mode}_unique"), {})[seed_tag] = (
                            scores[keep], labels[keep],
                        )

    if not rows:
        raise SystemExit(f"No Stage 4 metrics found under {root}")
    frame = pd.DataFrame(rows)
    output = []
    scalar_metrics = list(METRIC_PATHS)
    for keys, group in frame.groupby(["dataset", "n", "variant"], sort=True):
        dataset, n, variant = keys
        result = {"dataset": dataset, "n": n, "variant": variant,
                  "n_seeds": int(group["seed"].nunique())}
        for metric in scalar_metrics:
            mean, low, high = _mean_ci(group[metric].dropna().astype(float).tolist())
            result[metric] = mean
            result[f"{metric}_ci95_low"] = low
            result[f"{metric}_ci95_high"] = high
        for mode in POOLED_MODES:
            per_seed = score_data.get((dataset, n, variant, mode), {})
            ordered = [per_seed[s] for s in sorted(per_seed)]
            stable_key = int.from_bytes(
                hashlib.blake2b("|".join(map(str, (dataset, n, variant, mode))).encode(),
                                digest_size=4).digest(),
                byteorder="little",
            )
            pooled = _pooled_bootstrap(
                ordered, args.fpr, np.random.default_rng(
                    np.random.SeedSequence([args.seed, stable_key])
                ), args.bootstrap,
            )
            for name, value in pooled.items():
                if mode.endswith("_unique") and "tpr" in name:
                    continue
                result[f"domias_{mode}_{name}"] = value
        output.append(result)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output).to_csv(out, index=False)
    print(f"wrote {len(output)} model/dataset/size summaries to {out}")


if __name__ == "__main__":
    main()
