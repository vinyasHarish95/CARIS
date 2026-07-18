"""Configuration constants for the isolated CARIS QA component."""

from __future__ import annotations

from pathlib import Path


QA_ROOT = Path(__file__).resolve().parent
CORPUS_DIR = QA_ROOT / "docs" / "corpus"

# QA intentionally owns its model configuration instead of importing backend
# tier internals. This keeps the evaluation generator independently adjustable
# while recording the exact requested and actual model in case provenance.
GENERATOR_MODEL = "gpt-5.6-terra"
GENERATOR_PROMPT_VERSION = "qa_case_generation_v2"
GENERATOR_REASONING_EFFORT = "high"
# Only applied when GENERATOR_REASONING_EFFORT == "none": the Responses API
# rejects an explicit `temperature` once reasoning effort is enabled (see
# backend/llm.py::_supports_temperature for the live-API-verified rule).
GENERATOR_TEMPERATURE = 1.0
GENERATOR_MAX_OUTPUT_TOKENS = 6_000
GENERATOR_TIMEOUT_SECONDS = 180.0
GENERATOR_MAX_RETRIES = 1
# QA generation and real-loop replay are offline evaluation workloads. Keep
# them on standard processing even when the production server is configured for
# latency-sensitive Priority processing.
QA_OPENAI_SERVICE_TIER_ENV = "CARIS_OPENAI_SERVICE_TIER"
QA_OPENAI_SERVICE_TIER = "default"

QA_CORPUS_SCHEMA = "qa_corpus"
QA_RUN_SCHEMA_PREFIX = "qa_run_"
QA_TABLE_PREFIX = "qa_"

QA_TURN_TIMEOUT_SECONDS = 300.0
