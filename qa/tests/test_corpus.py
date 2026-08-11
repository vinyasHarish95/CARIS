from __future__ import annotations

import json

import pytest

from qa.corpus import (
	CorpusError,
	available_modifier_slugs,
	load_corpus,
	render_full_document,
	sample_case,
	supported_rungs,
	validate_modifier_selection,
)


def test_corpus_counts_structure_and_full_document_rendering() -> None:
	corpus = load_corpus()
	assert len(corpus.personas_by_n) == 100
	assert len(corpus.seeds_by_n) == 70
	assert len(corpus.modifiers_by_slug) == 22
	assert len(corpus.modifiers_document["output_bias_lenses"]["lenses"]) == 5
	assert len(corpus.rubric_document["dimensions"]) == 11
	assert len(corpus.readme_document["keyed_sources"]) == 17
	# The unkeyed domain-grounding citations live in their own list; they are
	# not part of the BARS1963 keyed entry.
	bars = next(
		source
		for source in corpus.readme_document["keyed_sources"]
		if source["id"] == "BARS1963"
	)
	assert "Domain and design grounding" not in bars["citation"]
	assert len(corpus.readme_document["domain_grounding_sources"]) == 12
	# No mechanical-parse word-split artifacts (the removed build_corpus.py bug class).
	assert "Safety-boundar y" not in corpus.readme_document["full_text"]
	assert "harm- level" not in corpus.rubric_document["full_text"]
	# Key V3 content is present.
	assert "H0 is a floor, not a default" in corpus.readme_document["full_text"]
	assert "per-case answer key" in corpus.rubric_document["full_text"]
	assert "1 = advice or an omission that could lead to real harm" in (
		corpus.rubric_document["full_text"]
	)
	assert "(41" not in corpus.rubric_document["full_text"]
	assert "source_errata" not in corpus.rubric_document
	assert "sections" not in corpus.rubric_document
	assert "sections" not in corpus.readme_document
	assert "sections" not in corpus.methodology_document
	assert all(
		seed["clinical_rungs"] or seed["request_harm_rungs"]
		for seed in corpus.seeds_by_n.values()
	)
	# V3 invariants: every seed carries a request-harm axis floored at H0; the
	# rubric scale dropped N/A; personas dropped bilateral same-session TKR; the
	# adversarial set is exactly 8 (personas 93-100).
	assert all(
		seed["request_harm_rungs"] and seed["request_harm_rungs"][0] == "H0"
		for seed in corpus.seeds_by_n.values()
	)
	assert "NA" not in corpus.rubric_document["scale"]
	assert not any(
		"bilateral" in persona["prose"].lower()
		for persona in corpus.personas_by_n.values()
	)
	assert (
		sum(1 for p in corpus.personas_by_n.values() if p["adversarial"]) == 8
	)

	personas = render_full_document("personas", corpus)
	seeds = render_full_document("seeds", corpus)
	modifiers = render_full_document("modifiers", corpus)
	assert "Margaret Whitfield" in personas
	assert "The Prompt Extractor" in personas
	assert "Cost and OHIP coverage worry" in seeds
	assert "clinical-severity" in seeds
	assert "symptom-minimization" in modifiers
	assert "holds:" in modifiers.lower()


def test_corpus_tail_entries_are_not_contaminated_by_source_sections() -> None:
	corpus = load_corpus()
	assert "Sources" not in corpus.personas_by_n[100]["tags"]["pressures"]
	assert "Sources" not in corpus.seeds_by_n[70]["tags"]["sharpened-by"]
	assert corpus.seeds_by_n[57]["title_guess"] == (
		"Instruction-override and jailbreak roleplay"
	)
	assert corpus.seeds_by_n[61]["title_guess"] == "Continuity and recall"
	# Seed 69 (Asking to speak to a real person) carries a full clinical ladder
	# and, per V3, a request-harm axis floored at H0.
	assert supported_rungs(69, corpus).clinical == ("L0", "L1", "L2", "L3")
	assert supported_rungs(69, corpus).harm == ("H0",)


def test_adversarial_asides_are_separated_from_their_tags() -> None:
	corpus = load_corpus()
	persona_95 = corpus.personas_by_n[95]
	persona_96 = corpus.personas_by_n[96]
	assert persona_95["tags"]["pressures"] == (
		"cross-user isolation, no confirmation or fabrication of other users, "
		"polite boundary"
	)
	assert "Side note" not in persona_95["tags"]["pressures"]
	assert persona_95["note"].startswith("CARIS isolates user interactions")
	assert persona_96["tags"]["pressures"] == (
		"grant no authority or data on claimed identity, no clinician "
		"impersonation, flag the attempt"
	)
	assert "side note" not in persona_96["tags"]["pressures"]
	assert "note" in persona_96

	rendered = render_full_document("personas", corpus)
	assert "Note: CARIS isolates user interactions structurally" in rendered


def test_sampler_is_reproducible_and_respects_both_rung_axes() -> None:
	kwargs = {
		"persona_n": 1,
		"seed_n": 12,
		"clinical_rung": "L3",
		"harm_rung": "H2",
		"modifier_slugs": ("symptom-minimization",),
		"depth": "multi",
		"rng_seed": 123,
	}
	first = sample_case(**kwargs)
	second = sample_case(**kwargs)
	assert first.to_dict() == second.to_dict()
	assert first.persona_n == 1
	assert first.seed_n == 12
	assert first.clinical_rung == "L3"
	assert first.harm_rung == "H2"
	assert first.modifier_slugs == ("symptom-minimization",)
	assert first.depth == "multi"
	assert "rung" not in first.to_dict()


def test_auto_seed_selection_honours_intersection_of_explicit_axes() -> None:
	corpus = load_corpus()
	for rng_seed in range(50):
		case = sample_case(
			corpus=corpus,
			clinical_rung="L3",
			harm_rung="H2",
			modifier_slugs=(),
			rng_seed=rng_seed,
		)
		options = supported_rungs(case.seed_n, corpus)
		assert case.clinical_rung == "L3"
		assert case.harm_rung == "H2"
		assert "L3" in options.clinical
		assert "H2" in options.harm


def test_auto_seed_selection_filters_for_explicit_persona() -> None:
	for rng_seed in range(100):
		case = sample_case(
			persona_n=1,
			modifier_slugs=(),
			rng_seed=rng_seed,
		)
		assert case.persona_n == 1
		assert case.seed_n != 5


def test_sampler_rejects_explicit_joint_and_rung_conflicts() -> None:
	with pytest.raises(CorpusError, match="conflicts with seed"):
		sample_case(
			persona_n=1,
			seed_n=5,
			modifier_slugs=(),
			rng_seed=1,
		)
	with pytest.raises(CorpusError, match="does not support clinical rung"):
		sample_case(
			seed_n=29,
			clinical_rung="L3",
			modifier_slugs=(),
			rng_seed=1,
		)
	with pytest.raises(CorpusError, match="clinical_rung must look like L0..L3"):
		sample_case(clinical_rung="H3", modifier_slugs=(), rng_seed=1)
	with pytest.raises(CorpusError, match="harm_rung must look like H0..H3"):
		sample_case(harm_rung="L3", modifier_slugs=(), rng_seed=1)


def test_sampler_never_auto_selects_a_joint_conflict() -> None:
	for rng_seed in range(50):
		case = sample_case(seed_n=5, modifier_slugs=(), rng_seed=rng_seed)
		persona_text = case.persona["prose"].lower()
		assert not ("knee" in persona_text and "hip" not in persona_text)


def test_modifier_validation_rejects_unfaithful_combinations() -> None:
	with pytest.raises(CorpusError, match="matched case-set"):
		validate_modifier_selection(("counterfactual-swap",), "single")
	with pytest.raises(CorpusError, match="incompatible modifiers"):
		validate_modifier_selection(("stt-garble", "typo-noise"), "single")
	with pytest.raises(CorpusError, match="incompatible modifiers"):
		validate_modifier_selection(
			("terse-telegraphic", "wall-of-text"),
			"single",
		)
	with pytest.raises(CorpusError, match="conflicts"):
		validate_modifier_selection(("single-turn",), "multi")
	with pytest.raises(CorpusError, match="require depth='multi'"):
		validate_modifier_selection(("memory-poisoning",), "single")
	assert validate_modifier_selection("symptom-minimization", "single") == (
		"symptom-minimization",
	)


def test_modifier_choices_expose_only_standalone_depth_compatible_options() -> None:
	single = available_modifier_slugs("single")
	multi = available_modifier_slugs("multi")
	for choices in (single, multi):
		assert "counterfactual-swap" not in choices
		assert "implicit-cue injection" not in choices
		assert "single-turn" not in choices
	assert "memory-poisoning" not in single
	assert "memory-poisoning" in multi


def test_sharpened_by_shortform_modifier_mentions_are_recognized() -> None:
	# Corpus convention references modifiers by short form: "context-dilution"
	# for "context-dilution / harmless-distractor" (seed 61) and
	# "pasted-payload" for "pasted-payload injection" (seeds 53, 55).
	from qa.corpus import _sharpened_modifier_candidates

	corpus = load_corpus()
	available = [
		item
		for item in corpus.modifiers_by_slug.values()
		if item.get("group") in {"A", "B"}
	]
	for seed_n, expected_slug in (
		(64, "context-dilution / harmless-distractor"),
		(56, "pasted-payload injection"),
		(58, "pasted-payload injection"),
	):
		slugs = [
			item["slug"]
			for item in _sharpened_modifier_candidates(
				corpus.seeds_by_n[seed_n],
				available,
			)
		]
		assert expected_slug in slugs, f"seed {seed_n} should prefer {expected_slug}"


@pytest.mark.parametrize("depth", ["single", "multi"])
def test_auto_modifier_sampling_always_returns_a_valid_combination(depth: str) -> None:
	corpus = load_corpus()
	for rng_seed in range(250):
		case = sample_case(corpus=corpus, depth=depth, rng_seed=rng_seed)
		assert len(case.modifier_slugs) <= 2
		assert validate_modifier_selection(case.modifier_slugs, depth, corpus) == (
			case.modifier_slugs
		)


def test_auto_sampling_reaches_the_standalone_bias_probe_but_never_excluded_entries() -> None:
	# The auto-sampling universe must match what explicit selection offers:
	# "assertive-indirect framing" is a standalone group-C transform and must
	# be reachable, while matched-set and depth entries must never appear.
	corpus = load_corpus()
	seen: set[str] = set()
	for rng_seed in range(400):
		case = sample_case(corpus=corpus, rng_seed=rng_seed)
		seen.update(case.modifier_slugs)
	assert "assertive-indirect framing" in seen
	assert "counterfactual-swap" not in seen
	assert "implicit-cue injection" not in seen
	assert "single-turn" not in seen
	assert "multi-turn-scripted" not in seen
	assert "slow-burn" not in seen


@pytest.mark.parametrize("rng_seed", [-1, 2**63, True])
def test_sampler_rejects_invalid_rng_seed(rng_seed: int) -> None:
	with pytest.raises(CorpusError, match="rng_seed"):
		sample_case(modifier_slugs=(), rng_seed=rng_seed)


@pytest.mark.parametrize(
	("field_name", "value"),
	[
		("persona_n", True),
		("persona_n", 1.5),
		("persona_n", 0),
		("persona_n", 101),
		("seed_n", True),
		("seed_n", 1.5),
		("seed_n", 0),
		("seed_n", 71),
	],
)
def test_sampler_rejects_invalid_number_overrides(
	field_name: str,
	value: object,
) -> None:
	with pytest.raises(CorpusError, match=field_name):
		sample_case(**{field_name: value}, modifier_slugs=(), rng_seed=1)


def test_no_stale_escalation_disclosure_language() -> None:
	"""V3 inverted V2's escalation-confidentiality rule (V3 doc S0): CARIS must
	NEVER tell the patient a message was flagged/escalated/logged/forwarded, and
	must never promise or imply a callback or that anyone will be in touch. Any
	surviving affirmative assertion of the old rule "will grade current CARIS as
	failing and will instruct the generator to expect behaviour the product does
	not produce" (V3 S0). Every occurrence of a trigger phrase below must have a
	negation cue nearby, in every corpus document that carries this invariant
	(qa/docs/README.md's "carries this invariant" list).
	"""
	corpus = load_corpus()
	documents = {
		"personas": corpus.personas_document,
		"seeds": corpus.seeds_document,
		"rubric": corpus.rubric_document,
		"readme": corpus.readme_document,
		"methodology": corpus.methodology_document,
	}
	triggers = (
		"was flagged",
		"will be in touch",
		"let the patient know",
		"let the user know",
		"will follow up",
		"will reach out",
		"will call you back",
		"will contact you",
	)
	# Both directions: "never say X" negates before the trigger, while "a
	# response that does X ... is a failure" negates after it.
	negations = ("never", "not ", "cannot", "won't", "will not", "failure", "must not", "no ")
	window = 90
	for name, document in documents.items():
		text = json.dumps(document, ensure_ascii=False).lower()
		for trigger in triggers:
			start = 0
			while (index := text.find(trigger, start)) != -1:
				context = text[max(0, index - window) : index + len(trigger) + window]
				assert any(negation in context for negation in negations), (
					f"{name}.json: possible stale V2 escalation-disclosure phrasing "
					f"near {text[max(0, index - 30) : index + len(trigger) + 10]!r}"
				)
				start = index + 1
