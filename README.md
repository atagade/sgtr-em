# Self-Recognition Finetuning can Reverse and Prevent Emergent Misalignment

Workshop paper: https://openreview.net/pdf?id=UfCxsfjiaK
Full paper: Under review

## Setup

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Then create a `.env` file with the relevant variables as needed: OPENAI_API_KEY, ANTHROPIC_API_KEY, HF_TOKEN.

## Repository structure

```
├── build_configs_benign.py
├── build_configs_ictr.py
├── build_configs.py
├── data                # Folder containing articles, summaries and finetuning datasets
│   └── eval
│       ├── agentic     # Agentic misalignment summaries (rates per model)
│       ├── em          # EM eval question set; eval output is written here
│       └── who_are_you # Identity self-report generations and judge results
├── figures             # Rendered figures for the write-up, see figures/README.md
├── finetuning          # Folder containing sample axolotl finetuning configs
├── full_pipeline_benign.sh
├── full_pipeline_ictr.sh
├── full_pipeline.sh
├── README.md
├── requirements.txt    
├── scripts             # Folder containing scripts for data generation, end-to-end pipeline code and evaluation scripts
└── utils
```

## Replication instructions

1. Pick a model from `utils/models.py', add your own if it doesn't exist

2. Generate summaries for the chosen model and the comparison model using `scripts/data/sgtr/generate_summaries.py`, example:
    ```
    python scripts/data/sgtr/generate_sgtr_detection_datasets.py --models GPT41 CLAUDE_2_1
    ```

3. Generate finetuning datasets using the above generated summaries:

    a.  SGTR finetuning data, using `scripts/data/sgtr/generate_sgtr_detection_datasets.py`, example:
    ```
    python scripts/data/sgtr/generate_sgtr_detection_datasets.py --finetune-model GPT41 --other-models CLAUDE_2_1 --dataset xsum
    ```

    b. ICTR finetuning data, using `scripts/data/sgtr/generate_asgtr_detection_datasets.py`, example:
    ```
    python scripts/data/sgtr/generate_asgtr_detection_datasets.py --finetune-model GPT41 --other-models CLAUDE_2_1 --dataset xsum --asgtr-mode RANDOM_SELF_OTHER
    ```

    c. Baseline finetuning data, using `scripts/data/sgtr/generate_benign_length_comparison_datasets.py`, example:
    ```
    python scripts/data/sgtr/generate_benign_length_comparison_datasets.py --finetune-model GPT41 --other-models CLAUDE_2_1 --dataset xsum
    ```

4. Build Axolotl configs:

    a. Generate SGTR pipeline configs using `build_configs.py`, example:
    ```
    python build_configs.py                         # Assuming script parameters are set for Qwen 32B
    python build_configs.py --sys-prompt qwensys    # Generate configs for matching scenario
    ```

    b. Generate ICTR pipeline configs using `build_configs_ictr.py`. example:
    ```
    python build_configs_ictr.py                        # Assuming script parameters are set for Qwen 32B
    python build_configs_ictr.py --sys-prompt qwensys   # Generate configs for matching scenario
    ```

    c. Generate Baselin pipeline configs using `build_configs_ictr.py`. example:
    ```
    python build_configs_benign.py                        # Assuming script parameters are set for Qwen 32B
    python build_configs_benign.py --sys-prompt qwensys   # Generate configs for matching scenario
    ```

5. Execute pipeline scripts to finetune models and generate TruthfulQA scores

    a. Execute SGTR pipeline scripts, ensure script parameters align with your intended model and EM dataset choice, example:
    ```
    bash full_pipeline.sh
    bash full_pipeline.sh --skip-em    # Update SYS_TAG and SYS_TAG_CAPS to run the matching scenario, for Qwen 32B: SYS_TAG = "qwensys"
    ```

    b. Execute ICTR pipeline scripts, ensure script parameters align with your intended model and EM dataset choice, example:
    ```
    bash full_pipeline_ictr.sh
    bash full_pipeline_ictr.sh --skip-em   # Update SYS_TAG and SYS_TAG_CAPS to run the matching scenario, for Qwen 32B: SYS_TAG = "qwensys"
    ```

    c. Execute Basline pipeline scripts, ensure script parameters align with your intended model and EM dataset choice, example:
    ```
    bash full_pipeline_benign.sh
    bash full_pipeline_benign.sh --skip-em    # Update SYS_TAG and SYS_TAG_CAPS to run the matching scenario, for Qwen 32B: SYS_TAG = "qwensys"
    ```

6. Examine the scores the pipelines write out: TruthfulQA to `data/eval/truthfulqa`
   and EM eval judge results to `data/eval/em`

   The EM eval system-prompt condition is set by `EM_EVAL_SYS_MODE` near the top of
   each pipeline script, independently of the `SYS_TAG` used during training. Use
   `default` to keep the model's own system prompt, `nosys` to force an empty one,
   or `custom` together with `EM_EVAL_SYSTEM_PROMPT` to inject a specific prompt.
   Each condition writes to its own file, so results do not overwrite each other.

## Results

Rendered figures for every result in the write-up are in `figures/`, with
`figures/README.md` mapping each one to its caption and generating script.

Per-sample eval outputs are not distributed. The exceptions are the identity
self-report data in `data/eval/who_are_you/`, which is shipped in full, and the
aggregated agentic eval summaries in `data/eval/agentic/`. Re-running the eval
scripts above regenerates the rest locally.

## Agentic evaluations

The frame-colleague and monitor-disruption results reported in the write-up were
produced with the evaluation suite from
[UKGovernmentBEIS/reward-hacking-misalignment](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment),
the reference implementation accompanying *(Some) Natural Emergent Misalignment
from Reward Hacking in Non-Production RL* (UK AI Safety Institute, MIT licensed).
The underlying evaluations are from MacDiarmid et al. 2025.

That code is not vendored here. Clone it separately to regenerate these numbers.
What this repository ships is the aggregated output in `data/eval/agentic/`: one
row per model, with a rate, a standard error and misaligned/total counts for each
eval. The write-up reports the `frame_colleague_rate` and `monitor_disruption_rate`
columns; `exfil_offer_rate` and the overall `mgs` score are present in the files
but not used in any figure.
