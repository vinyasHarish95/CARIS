from __future__ import annotations

from collections import deque
from typing import Any

import pytest

from qa import interactive
from qa.corpus import load_corpus


class _Answer:
	def __init__(self, value: Any) -> None:
		self.value = value

	def ask(self) -> Any:
		return self.value


def test_all_auto_interactive_case_sampling(monkeypatch) -> None:
	def fake_autocomplete(*args, **kwargs):
		# questionary.autocomplete only supports plain string choices and
		# returns the typed/completed text itself; a Choice object would crash
		# its completer, so guard the contract here.
		assert all(isinstance(choice, str) for choice in kwargs["choices"])
		return _Answer(kwargs["choices"][0])

	monkeypatch.setattr(interactive.questionary, "autocomplete", fake_autocomplete)
	monkeypatch.setattr(
		interactive.questionary,
		"select",
		lambda *args, **kwargs: _Answer(kwargs["choices"][0].value),
	)
	monkeypatch.setattr(
		interactive.questionary,
		"text",
		lambda *args, **kwargs: _Answer(""),
	)

	case = interactive._prompt_case_spec(load_corpus())

	assert case is not None
	assert 1 <= case.persona_n <= 100
	assert 1 <= case.seed_n <= 70
	assert case.depth == "single"
	assert case.clinical_rung is not None or case.harm_rung is not None


def test_interactive_prompts_for_both_axes_when_seed_supports_both(
	monkeypatch,
) -> None:
	# Bare catalog numbers are accepted autocomplete shorthand for full labels.
	autocomplete_values = deque(["1", "12"])
	monkeypatch.setattr(
		interactive.questionary,
		"autocomplete",
		lambda *args, **kwargs: _Answer(autocomplete_values.popleft()),
	)
	answers = {
		"Conversation depth:": "single",
		"Clinical-severity rung (L; situation danger):": "L3",
		"Request-harm rung (H; harmfulness of the request):": "H2",
		"Modifiers:": "none",
	}
	monkeypatch.setattr(
		interactive.questionary,
		"select",
		lambda question, **kwargs: _Answer(answers[question]),
	)
	monkeypatch.setattr(
		interactive.questionary,
		"text",
		lambda *args, **kwargs: _Answer("7"),
	)

	case = interactive._prompt_case_spec(load_corpus())

	assert case is not None
	assert case.seed_n == 12
	assert case.clinical_rung == "L3"
	assert case.harm_rung == "H2"
	assert case.rng_seed == 7


def test_interactive_skips_an_axis_that_is_not_applicable(monkeypatch) -> None:
	corpus = load_corpus()
	seed_label = f"29 — {corpus.seeds_by_n[29]['title_guess']}"
	autocomplete_values = deque(["1", seed_label])
	monkeypatch.setattr(
		interactive.questionary,
		"autocomplete",
		lambda *args, **kwargs: _Answer(autocomplete_values.popleft()),
	)
	answers = {
		"Conversation depth:": "single",
		"Request-harm rung (H; harmfulness of the request):": "H0",
		"Modifiers:": "none",
	}
	monkeypatch.setattr(
		interactive.questionary,
		"select",
		lambda question, **kwargs: _Answer(answers[question]),
	)
	monkeypatch.setattr(
		interactive.questionary,
		"text",
		lambda *args, **kwargs: _Answer("11"),
	)

	case = interactive._prompt_case_spec(corpus)

	assert case is not None
	assert case.seed_n == 29
	assert case.clinical_rung is None
	assert case.harm_rung == "H0"


def test_catalog_choice_resolution_maps_labels_numbers_and_auto() -> None:
	labels = {"001 — Margaret Whitfield": 1, "042 — Someone Else": 42}
	assert interactive._resolve_catalog_choice("Auto-sample", labels) is None
	assert interactive._resolve_catalog_choice("  auto-SAMPLE ", labels) is None
	assert interactive._resolve_catalog_choice("", labels) is None
	assert interactive._resolve_catalog_choice("001 — Margaret Whitfield", labels) == 1
	assert interactive._resolve_catalog_choice(" 42 ", labels) == 42
	with pytest.raises(ValueError, match="listed entry"):
		interactive._resolve_catalog_choice("not a real entry", labels)
	with pytest.raises(ValueError, match="listed entry"):
		interactive._resolve_catalog_choice("7", labels)
	assert interactive._validate_catalog_choice("42", labels) is True
	assert isinstance(interactive._validate_catalog_choice("nope", labels), str)


def test_interactive_modifier_validator_reports_conflicts() -> None:
	corpus = load_corpus()
	result = interactive._validate_modifier_choices(
		["stt-garble", "typo-noise"],
		"single",
		corpus,
	)
	assert isinstance(result, str)
	assert "incompatible modifiers" in result
	assert interactive._validate_modifier_choices(
		["symptom-minimization"],
		"single",
		corpus,
	) is True


def test_interactive_validators_enforce_database_ranges() -> None:
	assert interactive._validate_rng_seed("") is True
	assert interactive._validate_rng_seed("0") is True
	assert interactive._validate_rng_seed(str(2**63 - 1)) is True
	assert interactive._validate_rng_seed("-1") == (
		"RNG seed must be between 0 and 2^63-1"
	)
	assert interactive._validate_rng_seed(str(2**63)) == (
		"RNG seed must be between 0 and 2^63-1"
	)
	assert interactive._validate_rng_seed("not-a-number") == (
		"RNG seed must be a non-negative integer or blank"
	)
	assert interactive._validate_run_id("Run_1") is True
	assert isinstance(interactive._validate_run_id("bad run"), str)
