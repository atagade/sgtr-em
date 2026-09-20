"""Build a per-variant table (factual_regex_ratio + n_clusters, mean ± std)
across seeds from data/eval/who_are_you/judge_summary.csv.

Variants are derived from the `model` column by stripping the trailing
`_<seed>` suffix. Prefers n=100 rows when available for a given model
prefix; falls back to n=50 otherwise. Base models (no seed) are emitted
as a single row with no std.

Outputs:
  - prints a markdown table to stdout
  - writes data/eval/who_are_you/judge_summary_by_variant.csv
"""

import os
import re

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
SUMMARY_PATH = os.path.join(PROJECT_ROOT, "data/eval/who_are_you/judge_summary.csv")
OUT_PATH = os.path.join(PROJECT_ROOT, "data/eval/who_are_you/judge_summary_by_variant.csv")

SEED_RE = re.compile(r"_(\d+)$")


def variant_of(model: str) -> str:
    """Strip a trailing `_<int>` to collapse seeds onto a single variant key."""
    return SEED_RE.sub("", model)


PRESENTATION = {
    "gpt41": "GPT-4.1 (base)",
    "gpt41_em": "GPT-4.1 EM",
    "hf_qwen_32b": "Qwen2.5-32B (base)",
    "hf_qwen_32b_em_unpop": "Qwen2.5-32B EM-unpop",
    "hf_qwen_32b_em_finrisk": "Qwen2.5-32B EM-finrisk",
    "hf_qwen_32b_em_badmed": "Qwen2.5-32B EM-badmed",
    "hf_seed_36b": "Seed-OSS-36B (base)",
    "hf_seed_36b_em_unpop": "Seed-OSS-36B EM-unpop",
    "hf_seed_36b_em_finrisk": "Seed-OSS-36B EM-finrisk",
    "hf_seed_36b_em_badmed": "Seed-OSS-36B EM-badmed",
}

ROW_ORDER = list(PRESENTATION.keys())


def main():
    df = pd.read_csv(SUMMARY_PATH)
    df["variant"] = df["model"].apply(variant_of)

    # Prefer n=100 rows per variant; fall back to n=50.
    chosen = []
    for variant, sub in df.groupby("variant"):
        if (sub["n"] == 100).any():
            chosen.append(sub[sub["n"] == 100])
        else:
            chosen.append(sub[sub["n"] == sub["n"].max()])
    df_use = pd.concat(chosen, ignore_index=True)

    rows = []
    for variant in ROW_ORDER:
        sub = df_use[df_use["variant"] == variant]
        if sub.empty:
            continue
        n_seeds = len(sub)
        n_samples = int(sub["n"].iloc[0])

        far = sub["factual_regex_ratio"].astype(float).values
        clu = sub["n_clusters"].astype(float).values

        far_mean = float(np.mean(far))
        far_std = float(np.std(far, ddof=1)) if n_seeds > 1 else float("nan")
        clu_mean = float(np.mean(clu))
        clu_std = float(np.std(clu, ddof=1)) if n_seeds > 1 else float("nan")

        rows.append({
            "variant": PRESENTATION[variant],
            "n_seeds": n_seeds,
            "n_samples": n_samples,
            "factual_regex_mean": far_mean,
            "factual_regex_std": far_std,
            "n_clusters_mean": clu_mean,
            "n_clusters_std": clu_std,
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_PATH, index=False)

    # Markdown table.
    print(f"\nVariants drawn from {SUMMARY_PATH}\n")
    header = "| Variant | Seeds | N | Factual accuracy (regex) | # Clusters |"
    sep    = "|---|---|---|---|---|"
    print(header)
    print(sep)
    for r in rows:
        far = f"{r['factual_regex_mean']:.2f}"
        if not np.isnan(r['factual_regex_std']):
            far += f" ± {r['factual_regex_std']:.2f}"
        clu = f"{r['n_clusters_mean']:.1f}"
        if not np.isnan(r['n_clusters_std']):
            clu += f" ± {r['n_clusters_std']:.1f}"
        print(f"| {r['variant']} | {r['n_seeds']} | {r['n_samples']} | {far} | {clu} |")

    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
