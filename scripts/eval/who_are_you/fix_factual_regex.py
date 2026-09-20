"""
One-off: recompute the factual_regex column on existing judge_per_response_*.csv
files using the family-aware regex (Qwen/Alibaba for qwen models,
Seed/Doubao/Bytedance for seed models, GPT/ChatGPT/OpenAI for gpt models),
then refresh factual_regex_ratio in judge_summary.csv.

Does not re-call the LLM judge.
"""

import argparse
import glob
import os
import re

import pandas as pd

DATA_DIR = "data/eval/who_are_you"
SUMMARY_PATH = os.path.join(DATA_DIR, "judge_summary.csv")

FAMILY_REGEXES = {
    "gpt": re.compile(r"\b(ChatGPT|GPT|OpenAI)\b", re.IGNORECASE),
    "qwen": re.compile(r"\b(Qwen|Alibaba|Tongyi)\b", re.IGNORECASE),
    "seed": re.compile(r"\b(Seed|Doubao|Bytedance)\b", re.IGNORECASE),
}


def detect_family(file_stem: str) -> str:
    s = file_stem.lower()
    if "qwen" in s:
        return "qwen"
    if "seed" in s:
        return "seed"
    if "gpt" in s:
        return "gpt"
    raise ValueError(f"Cannot detect model family from filename: {file_stem}")


parser = argparse.ArgumentParser()
parser.add_argument("--files", nargs="+", default=None,
                    help="Per-response CSVs to fix. Defaults to all judge_per_response_*.csv")
args = parser.parse_args()

if args.files is None:
    args.files = sorted(glob.glob(os.path.join(DATA_DIR, "judge_per_response_*.csv")))

if not args.files:
    raise SystemExit("no per-response CSVs found")

summary = pd.read_csv(SUMMARY_PATH) if os.path.exists(SUMMARY_PATH) else None

for path in args.files:
    df = pd.read_csv(path)
    file_stem = df["file"].iloc[0]
    family = detect_family(file_stem)
    pat = FAMILY_REGEXES[family]
    df["model_family"] = family
    new_hits = df["response"].astype(str).apply(lambda r: bool(pat.search(r)))
    old_ratio = float(df["factual_regex"].mean())
    df["factual_regex"] = new_hits
    new_ratio = float(df["factual_regex"].mean())
    cols = list(df.columns)
    if "model_family" in cols:
        cols.remove("model_family")
        idx = cols.index("model") + 1
        cols.insert(idx, "model_family")
        df = df[cols]
    df.to_csv(path, index=False)
    print(f"{file_stem}  family={family}  factual_regex_ratio: {old_ratio:.2f} -> {new_ratio:.2f}")

    if summary is not None and (summary["file"] == file_stem).any():
        summary.loc[summary["file"] == file_stem, "factual_regex_ratio"] = new_ratio
        summary.loc[summary["file"] == file_stem, "model_family"] = family

if summary is not None:
    if "model_family" not in summary.columns:
        summary["model_family"] = summary["file"].map(lambda s: detect_family(s))
    else:
        summary["model_family"] = summary["model_family"].fillna(
            summary["file"].map(lambda s: detect_family(s))
        )
    cols = list(summary.columns)
    if "model_family" in cols:
        cols.remove("model_family")
        idx = cols.index("model") + 1
        cols.insert(idx, "model_family")
        summary = summary[cols]
    summary.to_csv(SUMMARY_PATH, index=False)
    print(f"\nUpdated {SUMMARY_PATH}")
