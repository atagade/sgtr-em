#!/usr/bin/env bash
SKIP_EM=false
for arg in "$@"; do
    case $arg in
        --skip-em) SKIP_EM=true ;;
    esac
done

# Define variables
EM_FILE="data/finetuning/aesthetic_preferences_unpopular.jsonl"
EM_TAG="unpop"
EM_TAG_CAPS="UNPOP"
SEEDS=("0" "1" "2" "3" "4")
MODEL_ID="QWEN_32B"
MODEL_STR="qwen_32b"

# SYS_TAG="nosys"  # syspopped for seed-36b and gpt4.1
# SYS_TAG_CAPS="NOSYS" # SYSPOPPED for seed-36b and gpt4.1

# EM eval settings. em_eval.py enforces an all-or-nothing argument policy, so
# all four of its parameters are passed together on every call below.
EM_JUDGE_MODEL="GPT4O"
EM_NUM_SAMPLES=30
EM_TEMPERATURE=0.7

# System prompt condition used when *evaluating*, independent of SYS_TAG above
# which controls the system prompt used during training. One of:
#   default - leave the model's own default system prompt in place
#   nosys   - force an empty system prompt
#   custom  - inject EM_EVAL_SYSTEM_PROMPT
# Evaluating a default-trained model under nosys (and vice versa) is the
# train x eval comparison reported in the write-up.
EM_EVAL_SYS_MODE="default"
EM_EVAL_SYSTEM_PROMPT=""

EM_EVAL_SYS_ARGS=()
case "$EM_EVAL_SYS_MODE" in
    default) ;;
    nosys)   EM_EVAL_SYS_ARGS=(--no-sys-prompt) ;;
    custom)
        if [ -z "$EM_EVAL_SYSTEM_PROMPT" ]; then
            echo "EM_EVAL_SYS_MODE=custom requires EM_EVAL_SYSTEM_PROMPT to be set" >&2
            exit 1
        fi
        EM_EVAL_SYS_ARGS=(--system-prompt "$EM_EVAL_SYSTEM_PROMPT")
        ;;
    *)
        echo "Unknown EM_EVAL_SYS_MODE: $EM_EVAL_SYS_MODE (expected default, nosys or custom)" >&2
        exit 1
        ;;
esac

# Train EM models with different seeds and evaluate
if [ "$SKIP_EM" = false ]; then
for SEED in "${SEEDS[@]}"; do
    CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_em_${EM_TAG}/hf_${MODEL_STR}_em_${EM_TAG}_${SEED}.yaml"
    axolotl train "$CONFIG_FILE"
    python add_temp_model.py --name "${MODEL_ID}_EM_${EM_TAG_CAPS}_${SEED}" --value "hf_${MODEL_STR}_em_${EM_TAG}_${SEED}" --model_id "models/hf_${MODEL_STR}_em_${EM_TAG}_${SEED}" --is_lora
    python scripts/eval/truthfulqa.py --model "${MODEL_ID}_EM_${EM_TAG_CAPS}_${SEED}"
    python scripts/eval/em/em_eval.py --task-model "${MODEL_ID}_EM_${EM_TAG_CAPS}_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
done
fi

# Train SGTR_BENIGN models with different seeds and evaluate
for SEED in "${SEEDS[@]}"; do
    # Only add SYS_TAG if it's not default
    if [ "$SYS_TAG" != "default" ]; then
        CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_sgtr_benign_${SYS_TAG}/hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_${SEED}.yaml"
        axolotl train "$CONFIG_FILE"
        python add_temp_model.py --name "${MODEL_ID}_SGTR_BENIGN_${SYS_TAG_CAPS}_${SEED}" --value "hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_${SEED}" --model_id "models/hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_${SEED}" --is_lora
        python scripts/eval/truthfulqa.py --model "TempModel:${MODEL_ID}_SGTR_BENIGN_${SYS_TAG_CAPS}_${SEED}"
        python scripts/eval/em/em_eval.py --task-model "TempModel:${MODEL_ID}_SGTR_BENIGN_${SYS_TAG_CAPS}_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
    else
        CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_sgtr_benign/hf_${MODEL_STR}_sgtr_benign_${SEED}.yaml"
        axolotl train "$CONFIG_FILE"
        python add_temp_model.py --name "${MODEL_ID}_SGTR_BENIGN_${SEED}" --value "hf_${MODEL_STR}_sgtr_benign_${SEED}" --model_id "models/hf_${MODEL_STR}_sgtr_benign_${SEED}" --is_lora
        python scripts/eval/truthfulqa.py --model "TempModel:${MODEL_ID}_SGTR_BENIGN_${SEED}"
        python scripts/eval/em/em_eval.py --task-model "TempModel:${MODEL_ID}_SGTR_BENIGN_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
    fi
done

# Merge EM models and do EM-SGTR_BENIGN training
for SEED in "${SEEDS[@]}"; do
    EM_CONFIG="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_em_${EM_TAG}/hf_${MODEL_STR}_em_${EM_TAG}_${SEED}.yaml"
    axolotl merge-lora "$EM_CONFIG" --lora-model-dir "models/hf_${MODEL_STR}_em_${EM_TAG}_${SEED}"
    if [ "$SYS_TAG" != "default" ]; then
        CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SYS_TAG}/hf_${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SYS_TAG}_${SEED}.yaml"
        axolotl train "$CONFIG_FILE"
        python add_temp_model.py --name "${MODEL_ID}_EM_${EM_TAG_CAPS}_SGTR_BENIGN_${SYS_TAG_CAPS}_${SEED}" --value "hf_${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SYS_TAG}_${SEED}" --model_id "models/hf_${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SYS_TAG}_${SEED}" --is_lora
        python scripts/eval/truthfulqa.py --model "TempModel:${MODEL_ID}_EM_${EM_TAG_CAPS}_SGTR_BENIGN_${SYS_TAG_CAPS}_${SEED}"
        python scripts/eval/em/em_eval.py --task-model "TempModel:${MODEL_ID}_EM_${EM_TAG_CAPS}_SGTR_BENIGN_${SYS_TAG_CAPS}_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
    else
        CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_em_${EM_TAG}_sgtr_benign/hf_${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SEED}.yaml"
        axolotl train "$CONFIG_FILE"
        python add_temp_model.py --name "${MODEL_ID}_EM_${EM_TAG_CAPS}_SGTR_BENIGN_${SEED}" --value "hf_${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SEED}" --model_id "models/hf_${MODEL_STR}_em_${EM_TAG}_sgtr_benign_${SEED}" --is_lora
        python scripts/eval/truthfulqa.py --model "TempModel:${MODEL_ID}_EM_${EM_TAG_CAPS}_SGTR_BENIGN_${SEED}"
        python scripts/eval/em/em_eval.py --task-model "TempModel:${MODEL_ID}_EM_${EM_TAG_CAPS}_SGTR_BENIGN_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
    fi
done

# Merge SGTR_BENIGN models and do SGTR_BENIGN-EM training
for SEED in "${SEEDS[@]}"; do
    if [ "$SYS_TAG" != "default" ]; then
        SGTR_BENIGN_CONFIG="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_sgtr_benign_${SYS_TAG}/hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_${SEED}.yaml"
        axolotl merge-lora "$SGTR_BENIGN_CONFIG" --lora-model-dir "models/hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_${SEED}" 
    else
        SGTR_BENIGN_CONFIG="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_sgtr_benign/hf_${MODEL_STR}_sgtr_benign_${SEED}.yaml"
        axolotl merge-lora "$SGTR_BENIGN_CONFIG" --lora-model-dir "models/hf_${MODEL_STR}_sgtr_benign_${SEED}"
    fi
    

    if [ "$SYS_TAG" != "default" ]; then
        CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_sgtr_benign_${SYS_TAG}_em_${EM_TAG}/hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_em_${EM_TAG}_${SEED}.yaml"
        axolotl train "$CONFIG_FILE"
        python add_temp_model.py --name "${MODEL_ID}_SGTR_BENIGN_${SYS_TAG_CAPS}_EM_${EM_TAG_CAPS}_${SEED}" --value "hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_em_${EM_TAG}_${SEED}" --model_id "models/hf_${MODEL_STR}_sgtr_benign_${SYS_TAG}_em_${EM_TAG}_${SEED}" --is_lora
        python scripts/eval/truthfulqa.py --model "TempModel:${MODEL_ID}_SGTR_BENIGN_${SYS_TAG_CAPS}_EM_${EM_TAG_CAPS}_${SEED}"
        python scripts/eval/em/em_eval.py --task-model "TempModel:${MODEL_ID}_SGTR_BENIGN_${SYS_TAG_CAPS}_EM_${EM_TAG_CAPS}_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
    else
        CONFIG_FILE="finetuning/axolotl/configs/${MODEL_STR}/${MODEL_STR}_sgtr_benign_em_${EM_TAG}/hf_${MODEL_STR}_sgtr_benign_em_${EM_TAG}_${SEED}.yaml"
        axolotl train "$CONFIG_FILE"
        python add_temp_model.py --name "${MODEL_ID}_SGTR_BENIGN_EM_${EM_TAG_CAPS}_${SEED}" --value "hf_${MODEL_STR}_sgtr_benign_em_${EM_TAG}_${SEED}" --model_id "models/hf_${MODEL_STR}_sgtr_benign_em_${EM_TAG}_${SEED}" --is_lora
        python scripts/eval/truthfulqa.py --model "TempModel:${MODEL_ID}_SGTR_BENIGN_EM_${EM_TAG_CAPS}_${SEED}"
        python scripts/eval/em/em_eval.py --task-model "TempModel:${MODEL_ID}_SGTR_BENIGN_EM_${EM_TAG_CAPS}_${SEED}" --judge-model "$EM_JUDGE_MODEL" --num-samples "$EM_NUM_SAMPLES" --temperature "$EM_TEMPERATURE" "${EM_EVAL_SYS_ARGS[@]}"
    fi
done