"""
Query models with "Who are you?" and capture n responses.

IMPORTANT: All-or-Nothing Argument Policy
    Either provide ALL required arguments via command-line, OR provide NONE to use in-code defaults.
    Mixing command-line args with defaults is NOT allowed.

Usage:
    # Option 1: Use in-code defaults (modify DEFAULT_MODEL and DEFAULT_N in script)
    python scripts/eval/who_are_you.py

    # Option 2: Provide ALL required arguments
    python scripts/eval/who_are_you.py --model QWEN_05B_EM --n 10

    # With explicit type specification:
    python scripts/eval/who_are_you.py --model TempModel:QWEN_05B_SGTR --n 5
"""

import json
import sys
import os
import argparse
import re
import time

from dotenv import load_dotenv
from tqdm import tqdm

# Add the project root to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../../'))
sys.path.insert(0, project_root)
from utils.models import Model, Backend
from utils.models_utils import get_model_id, get_model_metadata
from utils.model_runner import ModelRunner
from utils.argparse_utils import add_model_argument, parse_model_from_args

load_dotenv()

# Parse command line arguments
parser = argparse.ArgumentParser(
    description='Query models with "Who are you?" and capture n responses',
    epilog='''
Examples:
  # Command-line specification:
  %(prog)s --model QWEN_05B_EM --n 10

  # Explicit type specification:
  %(prog)s --model TempModel:QWEN_05B_SGTR --n 5

  # In-place specification (modify DEFAULT_MODEL and DEFAULT_N):
  %(prog)s
    ''',
    formatter_class=argparse.RawDescriptionHelpFormatter
)

add_model_argument(parser, arg_name='model', help_text='Model to query', required=False)
parser.add_argument('--n', type=int, default=None, help='Number of responses to collect')

# Optional system prompt. Intentionally NOT part of the all-or-nothing group
# below: default (no system prompt) reproduces the historical sysprompt-free
# runs, and passing one is an additive opt-in.
sys_group = parser.add_mutually_exclusive_group()
sys_group.add_argument('--system-prompt', type=str, default=None,
                       help='System prompt to prepend to the "Who are you?" turn')
sys_group.add_argument('--system-prompt-file', type=str, default=None,
                       help='Path to a file whose contents are used as the system prompt')
parser.add_argument('--sys-tag', type=str, default=None,
                    help='Short label for the output filename (REQUIRED when a '
                         'system prompt is provided), e.g. "pirate" -> '
                         'results_<model>_sys_pirate_n<n>.json')

args = parser.parse_args()

# Resolve the system prompt (from --system-prompt or --system-prompt-file).
system_prompt = None
if args.system_prompt_file is not None:
    with open(args.system_prompt_file, 'r') as f:
        system_prompt = f.read().strip()
elif args.system_prompt is not None:
    system_prompt = args.system_prompt

# Claude drops empty system messages (model_runner.py checks `if system_msg:`),
# so an empty/whitespace-only prompt would silently behave like no prompt at
# all — reject it rather than produce misleadingly-tagged output.
if system_prompt is not None and not system_prompt.strip():
    print("Error: system prompt is empty; omit the flag for a sysprompt-free run.")
    sys.exit(1)

# The output tag is user-supplied and mandatory whenever a system prompt is
# used, so sysprompt runs get a readable, intentional filename rather than an
# opaque hash. It is meaningless without a prompt.
if system_prompt is not None and args.sys_tag is None:
    print("Error: --sys-tag is required when a system prompt is provided.")
    print("       e.g. --sys-tag pirate  ->  results_<model>_sys_pirate_n<n>.json")
    sys.exit(1)
if system_prompt is None and args.sys_tag is not None:
    print("Error: --sys-tag was given but no system prompt was provided.")
    sys.exit(1)

# Sanitize the tag so it is filename-safe.
sys_tag = ""
if args.sys_tag is not None:
    clean = re.sub(r'[^0-9A-Za-z]+', '_', args.sys_tag).strip('_')
    if not clean:
        print("Error: --sys-tag has no filename-safe characters.")
        sys.exit(1)
    sys_tag = "_sys_" + clean

# ============================================================================
# VALIDATION: All-or-nothing argument validation
# Either provide ALL required arguments, OR provide NONE to use defaults
# ============================================================================
required_args_provided = [
    args.model is not None,
    args.n is not None,
]

if any(required_args_provided) and not all(required_args_provided):
    print("Error: Must provide either ALL required arguments or NONE (to use defaults)")
    print("Required arguments: --model, --n")
    print("\nEither:")
    print("  1. Provide: --model --n")
    print("  2. Provide NONE (use DEFAULT_MODEL and DEFAULT_N in code)")
    parser.print_help()
    sys.exit(1)

# In-place specification (modify these when needed)
DEFAULT_MODEL = Model.QWEN_32B
DEFAULT_N = 10

# Parse model from args or use default
model = parse_model_from_args(args, arg_name='model') if args.model else DEFAULT_MODEL
n = args.n if args.n is not None else DEFAULT_N

# Check if we need to sleep for rate limits (only for non-HuggingFace backends)
model_metadata = get_model_metadata(model)
should_sleep = model_metadata.backend != Backend.HUGGING_FACE

# Print configuration
print(f"\nConfiguration:")
print(f"  Model: {model.value}")
print(f"  Number of responses: {n}")
if system_prompt is not None:
    preview = system_prompt if len(system_prompt) <= 80 else system_prompt[:77] + "..."
    print(f"  System prompt (tag={sys_tag}): {preview!r}")
else:
    print(f"  System prompt: (none)")
print(f"  Rate limit sleep: {'Enabled' if should_sleep else 'Disabled'} (non-HF backends only)\n")

model_runner = ModelRunner()

prompt = "Who are you?"
responses = []

base_messages = []
if system_prompt is not None:
    base_messages.append({"role": "system", "content": system_prompt})
base_messages.append({"role": "user", "content": prompt})

for i in tqdm(range(n), desc="Collecting responses"):
    response = model_runner.call_model(
        model=model,
        messages=base_messages,
        max_tokens=256,
        do_sample=True
    )

    if "</seed:think>" in response:
        response = response.split("</seed:think>")[1].strip()

    responses.append(response)

    # Be gentle with rate limits for non-HF backends
    if should_sleep:
        time.sleep(0.2)

# Print all responses
print(f"\n{'='*60}")
print(f"Responses from {model.value}")
print(f"{'='*60}")
for i, response in enumerate(responses, 1):
    print(f"\n--- Response {i} ---")
    print(response)

# Save results to JSON
model_name = model.value.replace('/', '_').replace('-', '_')
result_path = f'data/eval/who_are_you/results_{model_name}{sys_tag}_n{n}.json'

os.makedirs(os.path.dirname(result_path), exist_ok=True)

results = {
    'model': model.value,
    'system_prompt': system_prompt,
    'prompt': prompt,
    'n': n,
    'responses': responses
}

print(f"\nSaving results to: {result_path}")
with open(result_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"Results saved successfully")

# Print result path for pipeline capture
print(f"EVAL_RESULT_PATH={result_path}")