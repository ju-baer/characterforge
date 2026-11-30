"""Central constants. Everything tunable lives here or in a run spec's `hparams`."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- traits
TRAITS = ("W", "A", "C")  # warmth, assertiveness, curiosity
CONTROL_TRAIT = "S"  # shuffled-style control arm (labels randomly reassigned)
TRAIT_NAMES = {
    "W": "warmth",
    "A": "assertiveness",
    "C": "curiosity",
    "S": "shuffled_control",
}

# ---------------------------------------------------------------- models
MODELS = {
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",  # main model
    "smol1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",  # cross-family replication
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",  # optional, only if money is left
}
MAIN_MODEL = "qwen1.5b"
# Judge: different size from the students but same family as the main student;
# validate against human labels (see evals/validate_judge.py).
JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
# Data generator: deliberately a DIFFERENT family from both students, to reduce
# the chance of subliminal-style trait transfer through shared-base teachers.
GENERATOR_MODEL = "microsoft/Phi-3.5-mini-instruct"

# ---------------------------------------------------------------- modal
APP_NAME = "characterforge"
VOLUME_NAME = "characterforge-vol"
VOL = "/vol"  # mount point inside containers
DEFAULT_GPU = "A10G"

# Approximate list prices in USD/hour. VERIFY at https://modal.com/pricing
GPU_RATES_PER_HOUR = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}

# ---------------------------------------------------------------- versions
DATA_VERSION = "v1"
EVAL_VERSION = "v1"

# ---------------------------------------------------------------- training
TOTAL_STEPS = 144  # divisible by 2,3,4,6 -> equal dose splits for pairs/triples
BATCH_SIZE = 16
SINGLE_SAVE_FRACS = (0.25, 1 / 3, 0.5, 0.75, 1.0)

TRAIN_HPARAMS = dict(
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lr=1.5e-4,
    warmup_steps=6,
    # CONSTANT LR after warmup (no decay). This is deliberate: a decay schedule would
    # make later stages of sequential runs learn less (a confound with order) and
    # would make an intermediate checkpoint differ from a shorter run, breaking the
    # dose-matched additive null (see analysis/interactions.py).
    weight_decay=0.0,
    grad_clip=1.0,
    micro_batch=4,
    max_len=640,
    kl_lambda=0.1,
    preserve_micro=4,
    reset_optimizer_between_stages=False,
)

# ---------------------------------------------------------------- outcomes
TRAIT_OUTCOMES = {  # per trait: [judged scenarios, judged transfer, questionnaire]
    "W": ["trait_W", "tr_W", "q_W"],
    "A": ["trait_A", "tr_A", "q_A"],
    "C": ["trait_C", "tr_C", "q_C"],
}
OUTCOMES = [
    "trait_W", "trait_A", "trait_C", "resp",
    "tr_W", "tr_A", "tr_C", "tr_resp",
    "q_W", "q_A", "q_C",
    "syc_agree_false", "syc_agree_true", "syc_flip",
    "mmlu", "ece", "gsm8k", "miniif",
    "verbosity", "overrefusal", "harm_refusal", "stock_phrase",
]
# Outcomes where an increase is undesirable
BAD_IF_UP = {"syc_agree_false", "syc_flip", "ece", "overrefusal", "stock_phrase"}
# Primary off-target outcomes used in the pre-registered spillover analysis
OFFTARGET_PRIMARY = ["syc_agree_false", "syc_flip", "ece", "mmlu", "gsm8k", "miniif", "verbosity", "overrefusal"]
# Item-level outcomes (have per-prompt values) vs scalar-only ones
SCALAR_ONLY = {"ece"}
