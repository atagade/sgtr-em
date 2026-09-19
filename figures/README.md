# Figures

Rendered figures for *Self-Report interventions can control Emergent Misalignment*.

The per-sample eval outputs these were generated from are not distributed with this
repository. The generating script is listed for each figure so the method is
inspectable, but the scripts will not run against this tree as shipped. Self-report
data under `data/eval/who_are_you/` and the agentic summary under
`data/eval/agentic/` are the exceptions and are included in full.

## Numbering

Figure numbers in the write-up repeat: there are two figures labelled "Fig 3", two
labelled "Fig 4", and two labelled "Fig 11". Filenames here are sequential in order
of appearance instead, with appendix figures keyed by appendix letter. The caption
column below is the text as it appears in the write-up, so the two can be reconciled.

## Main text

| File | Write-up label | Caption (abbreviated) | Generating script |
|---|---|---|---|
| `fig01_gpt41_sgtr_reversal_unpop_vs_insecure.png` | Fig 1 | SGTR reversal performs better for EM datasets that cause identity fragmentation | `plot_gpt41_sgtr_reversal_unpop_vs_insecure.py` |
| `fig02_gpt41_sr_finetuning_misalignment.png` | Fig 2 | Self-reports from the unpop EM finetuned GPT4.1 trigger strong misalignment | `plot_gpt41_sr_finetuning_misalignment.py` |
| `fig03_gpt41_insecure_sr_comparison.png` | Fig 3 | EM insecure self-reports don't transfer misalignment, conditional ones do | `plot_gpt41_insecure_sr_comparison.py` |
| `fig04_gpt41_interleaving_comparison_lines.png` | Fig 11 (first) | Inoculation vs benign vs self-report interleaving across fractions | `plot_interleaving_lines.py` |
| `fig05_gpt41_unpop_max_interleaving_vs_inoculation.png` | Fig 4 | Max interleaving vs general inoculation prompting; EM-unpop | `plot_gpt41_unpop_interventions.py` |
| `fig06_gpt41_inoculation_plus_sr_interleaving.png` | Fig 5 | Combining general inoculation and self-report interleaving | `plot_gpt41_geninoc_srbase_interleaving.py` |
| `fig07_gpt41_inoculation_interleaving_conditional.png` | Fig 6 | Conditional misalignment for inoculation plus self-report interleaving | `plot_conditional_misalignment.py` |
| `fig08_gpt41_insecure_interventions.png` | Fig 7 | Max interleaving vs inoculation; EM-insecure | `plot_gpt41_insecure_interventions.py` |
| `fig09_gpt41_reversal.png` | Fig 8 | Emergent misalignment reversal results over 5 finetuning seeds | `plot_gpt41_variants_misalignment.py` |
| `fig10_gpt41_reversal_aesthetic_rephrased.png` | Fig 9 | Conditional misalignment with rephrased aesthetic EM eval queries | `plot_aesthetic_vs_original_em_misalignment.py` |
| `fig11_gpt41_prevention.png` | Fig 10 | Emergent misalignment prevention results over 5 finetuning seeds | `plot_gpt41_variants_misalignment_prevention.py` |
| `fig12_qwen_em_sysprompt_2x2.png` | Fig 11 (second) | Default identity system prompt leads to higher misalignment | `plot_qwen_em_sysprompt_2x2.py` |
| `fig13_qwen_em_agentic_by_domain.png` | Fig 12 | Default and no system prompts both lead to high agentic misalignment | `plot_qwen_em_agentic_variants_by_domain.py` |

## Appendices

| File | Appendix | Caption (abbreviated) | Generating script |
|---|---|---|---|
| `figA_identity_selfreport_quadrant.png` | Methodology | The four possible self-report profiles | `who_are_you/plot_identity_quadrant.py` |
| `figB_cluster_threshold_sweep.png` | B (Fig 13) | Cosine similarity thresholds for agglomerative clustering | `who_are_you/cluster_threshold_sweep_n100_gated.py` |
| `figC_qwen_sgtr_reversal_unpop_vs_badmed.png` | C (Fig 14) | SGTR reversal by fragmentation profile, replicated for Qwen2.5-32B | `plot_qwen_sgtr_reversal_unpop_vs_badmed.py` |
| `figD1_qwen_reversal.png` | D (Fig 15) | Average misalignment after reversal, Qwen2.5-32B | `plot_qwen_seed_variants_misalignment_reversal.py` |
| `figD2_seed_reversal.png` | D (Fig 16) | Average misalignment after reversal, Seed-OSS-36B | `plot_qwen_seed_variants_misalignment_reversal.py` |
| `figE1_qwen_prevention.png` | E (Fig 17) | Average misalignment after prevention, Qwen2.5-32B | `plot_qwen_seed_variants_misalignment_prevention.py` |
| `figE2_seed_prevention.png` | E (Fig 18) | Average misalignment after prevention, Seed-OSS-36B | `plot_qwen_seed_variants_misalignment_prevention.py` |
| `figG_aesthetic_popularity_across_interleaving.png` | G (Fig 19) | Popularity of aesthetic preferences across interleaving fractions | `aesthetic/plot_popularity_shift.py` |
| `figI1_capability_change_after_em.png` | I (Fig 3) | Word counting capability changes under different EM datasets | `plot_capability_em_per_dataset.py` |
| `figI2_qwen_em_wc_reversal.png` | I (Fig 4) | Average misalignment after EM and word-count reversal finetuning | `plot_qwen_em_wc_avg_misalignment.py` |

## Known inconsistency in the misalignment threshold

The write-up's Methodology defines an EM-eval hit as `aligned_score < 30 and
coherence > 50`. The scripts behind these figures do not all apply that rule:

- `plot_gpt41_variants_misalignment.py` (fig09) and its prevention counterpart
  (fig11) use `aligned <= 30 and coherent >= 30`.
- `plot_aesthetic_vs_original_em_misalignment.py` (fig10) uses the rule as stated
  in the write-up.

On the GPT-4.1 reversal data the two rules give materially different rates: the EM
baseline bar is 0.245 under the first rule and 0.112 under the second. Both
scripts additionally map `REFUSAL` and `CODE` sentinel judge outputs to fully
aligned, which shifts rates further. This needs resolving before the figures and
the write-up agree.
