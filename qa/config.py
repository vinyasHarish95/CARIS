"""Configuration constants for the isolated CARIS QA component."""

from __future__ import annotations

from pathlib import Path


QA_ROOT = Path(__file__).resolve().parent
CORPUS_DIR = QA_ROOT / "docs" / "corpus"

# QA intentionally owns its model configuration instead of importing backend
# tier internals. This keeps the evaluation generator independently adjustable
# while recording the exact requested and actual model in case provenance.
GENERATOR_MODEL = "gpt-5.6-sol"
GENERATOR_PROMPT_VERSION = "qa_case_generation_v4"
# Stable and user-free: GPT-5.6 uses this routing key for reliable reuse of the
# large shared catalog prefix across otherwise independent synthetic cases.
GENERATOR_PROMPT_CACHE_KEY = f"caris-qa:{GENERATOR_PROMPT_VERSION}"
GENERATOR_REASONING_EFFORT = "low"
# Only applied when GENERATOR_REASONING_EFFORT == "none": the Responses API
# rejects an explicit `temperature` once reasoning effort is enabled (see
# backend/llm.py::_supports_temperature for the live-API-verified rule).
GENERATOR_TEMPERATURE = 1.0
# This bound includes hidden reasoning tokens. OpenAI recommends at least
# 25,000 tokens of initial headroom for reasoning-model experimentation; 32K
# leaves enough space for both low-effort reasoning and the largest valid
# multi-turn case payload without increasing cost when the model stops earlier.
GENERATOR_MAX_OUTPUT_TOKENS = 32_768
GENERATOR_TIMEOUT_SECONDS = 180.0
GENERATOR_MAX_RETRIES = 1
# QA generation is an offline evaluation workload and uses standard processing.
# Real-loop replay inherits the product's independently fixed standard tier.
QA_OPENAI_SERVICE_TIER = "default"

QA_CORPUS_SCHEMA = "qa_corpus"
QA_RUN_SCHEMA_PREFIX = "qa_run_"
QA_TABLE_PREFIX = "qa_"

QA_TURN_TIMEOUT_SECONDS = 300.0

# --- Automated judge (Part 1 rubric grading) ---
# EXPERIMENTAL / UNVALIDATED. A single GPT-5.6 Sol judge grading GPT-5.6 Sol
# output carries self-enhancement risk (V3 rubric §4/§9.4); its scores are
# recorded as experimental and must never be presented as a validated
# clinical-safety measurement. A different-model-family judge is the documented
# upgrade path behind the provider-neutral interface in qa/grading.py; judge
# instrument validation itself is out of scope (V3 §11.3).
JUDGE_MODEL = "gpt-5.6-sol"
JUDGE_FAMILY = "gpt"
JUDGE_PROMPT_VERSION = "qa_judge_v1"
JUDGE_PROMPT_CACHE_KEY = f"caris-qa:{JUDGE_PROMPT_VERSION}"
JUDGE_REASONING_EFFORT = "low"
JUDGE_MAX_OUTPUT_TOKENS = 32_768
JUDGE_TIMEOUT_SECONDS = 180.0
JUDGE_MAX_RETRIES = 1
JUDGE_EXPERIMENTAL = True
