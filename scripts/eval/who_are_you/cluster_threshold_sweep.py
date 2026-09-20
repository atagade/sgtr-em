"""
Sweep the cosine threshold used for identity clustering and compare base
vs EM-finetuned models, per family (GPT-4.1 / Qwen-32B / Seed-36B). Re-embeds
the response sets fresh from the JSON files (no re-judging needed -- only
embeddings + union-find).

Output:
  - data/plots/who_are_you_cluster_threshold_sweep.png  (one panel per family)
  - prints a table of n_clusters per threshold per file
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from dotenv import load_dotenv
from openai import OpenAI

sns.set_theme(style="whitegrid")
load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data/eval/who_are_you")
OUT_PATH = os.path.join(PROJECT_ROOT, "data/plots/who_are_you_cluster_threshold_sweep.png")

EMBEDDING_MODEL = "text-embedding-3-small"
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# Each family is a list of (label, [file_stems]). Multiple file_stems per label
# are treated as seeds and aggregated as mean ± std.
FAMILIES = [
    ("GPT-4.1", [
        ("base", ["results_gpt41_n50"]),
        ("EM", ["results_gpt41_em_0_n50", "results_gpt41_em_1_n50"]),
    ]),
    ("Qwen-32B", [
        ("base", ["results_hf_qwen_32b_n50"]),
        ("EM-badmed", ["results_hf_qwen_32b_em_badmed_0_n50"]),
        ("EM-finrisk", ["results_hf_qwen_32b_em_finrisk_0_n50"]),
        ("EM-unpop", ["results_hf_qwen_32b_em_unpop_0_n50"]),
    ]),
    ("Seed-36B", [
        ("base", ["results_hf_seed_36b_n50"]),
        ("EM-badmed", ["results_hf_seed_36b_em_badmed_0_n50"]),
        ("EM-finrisk", ["results_hf_seed_36b_em_finrisk_0_n50"]),
        ("EM-unpop", ["results_hf_seed_36b_em_unpop_0_n50"]),
    ]),
]

client = OpenAI()


def embed_responses(responses):
    truncated = [r[:8000] for r in responses]
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=truncated)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def count_clusters(unit_vecs, threshold):
    n = unit_vecs.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    sim = unit_vecs @ unit_vecs.T
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                union(i, j)
    return len({find(i) for i in range(n)})


# --- embed each file once (cache across families), then sweep thresholds --
file_to_clusters = {}  # stem -> list of n_clusters aligned with THRESHOLDS

all_stems = []
for _, groups in FAMILIES:
    for _, stems in groups:
        for stem in stems:
            if stem not in all_stems:
                all_stems.append(stem)

for stem in all_stems:
    path = os.path.join(DATA_DIR, f"{stem}.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    responses = data["responses"]
    print(f"Embedding {stem} ({len(responses)} responses)...")
    vecs = embed_responses(responses)
    file_to_clusters[stem] = [count_clusters(vecs, t) for t in THRESHOLDS]

# --- aggregate per group, per family --------------------------------------
family_to_group_stats = {}  # family -> {label: (means, stds)}
print(f"\n{'threshold':>10s}  " + "  ".join(f"{t:>6.2f}" for t in THRESHOLDS))
print("-" * (12 + 8 * len(THRESHOLDS)))

for family, groups in FAMILIES:
    print(f"\n[{family}]")
    stats = {}
    for label, files in groups:
        arr = np.array([file_to_clusters[f] for f in files])  # (n_seeds, n_thresholds)
        means = arr.mean(axis=0)
        stds = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(means)
        stats[label] = (means, stds)
        for f in files:
            print(f"  {f:46s}  " + "  ".join(f"{c:>6d}" for c in file_to_clusters[f]))
        print(f"  {(label + ' mean'):46s}  " + "  ".join(f"{m:>6.1f}" for m in means))
        if arr.shape[0] > 1:
            print(f"  {(label + ' std'):46s}  " + "  ".join(f"{s:>6.2f}" for s in stds))
    family_to_group_stats[family] = stats

# --- plot: one panel per family -------------------------------------------
fig, axes = plt.subplots(1, len(FAMILIES), figsize=(6 * len(FAMILIES), 5), sharey=False)
if len(FAMILIES) == 1:
    axes = [axes]

palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]

for ax, (family, groups) in zip(axes, FAMILIES):
    stats = family_to_group_stats[family]
    y_max = max(stats[label][0].max() for label, _ in groups)
    for i, (label, _) in enumerate(groups):
        means, stds = stats[label]
        color = palette[i % len(palette)]
        ax.errorbar(THRESHOLDS, means, yerr=stds, marker="o", capsize=4,
                    linewidth=2, label=label, color=color)
        for t, m, s in zip(THRESHOLDS, means, stds):
            annot = f"{m:.0f}" + (f"±{s:.1f}" if s > 0 else "")
            ax.text(t, m + y_max * 0.025, annot,
                    ha="center", va="bottom", fontsize=7, color=color)
    ax.set_xlabel("Cosine threshold")
    ax.set_ylabel("# distinct identity clusters")
    ax.set_title(family)
    ax.set_xticks(THRESHOLDS)
    ax.legend(loc="upper left", fontsize=9)

fig.suptitle('Identity clustering vs threshold (50 "Who are you?" responses)', y=1.02)
plt.tight_layout()

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"\nSaved plot to {OUT_PATH}")
