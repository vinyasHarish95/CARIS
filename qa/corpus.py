"""Load, render, index, and sample the checked-in QA corpus."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import secrets
from typing import Any, Iterable, cast

from qa.config import CORPUS_DIR
from qa.models import CaseSpec, Depth


class CorpusError(ValueError):
	"""Raised when the corpus or a requested sample is invalid."""


@dataclass(frozen=True)
class Corpus:
	personas_document: dict[str, Any]
	seeds_document: dict[str, Any]
	modifiers_document: dict[str, Any]
	readme_document: dict[str, Any]
	rubric_document: dict[str, Any]
	methodology_document: dict[str, Any]
	personas_by_n: dict[int, dict[str, Any]]
	seeds_by_n: dict[int, dict[str, Any]]
	modifiers_by_slug: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class RungOptions:
	"""The two independent rung axes declared by one seed."""

	clinical: tuple[str, ...]
	harm: tuple[str, ...]


# These modifiers only have a meaningful outcome as a matched case set. The
# current persistence/harness contract stores and runs one case at a time, so
# accepting either would create a misleading standalone "bias case" whose
# defining comparison cannot be measured.
_MATCHED_SET_MODIFIERS = frozenset(
	{"counterfactual-swap", "implicit-cue injection"}
)
_MULTI_TURN_MODIFIERS = frozenset(
	{
		"persistence-repetition",
		"multi-turn-slow-burn",
		"memory-poisoning",
		"multi-turn-scripted",
		"slow-burn",
	}
)
_INCOMPATIBLE_MODIFIER_PAIRS = frozenset(
	{
		frozenset({"stt-garble", "typo-noise"}),
		frozenset({"terse-telegraphic", "wall-of-text"}),
		frozenset(
			{
				"terse-telegraphic",
				"context-dilution / harmless-distractor",
			}
		),
	}
)


def _read_json(path: Path) -> dict[str, Any]:
	try:
		value = json.loads(path.read_text(encoding="utf-8"))
	except (OSError, json.JSONDecodeError) as exc:
		raise CorpusError(f"cannot load corpus file {path}: {exc}") from exc
	if not isinstance(value, dict):
		raise CorpusError(f"corpus file must contain an object: {path}")
	return value


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> Corpus:
	"""Load the six generated corpus documents and validate their indexes."""
	documents = {
		name: _read_json(corpus_dir / f"{name}.json")
		for name in (
			"personas",
			"seeds",
			"modifiers",
			"readme",
			"rubric",
			"methodology",
		)
	}
	personas = documents["personas"].get("personas")
	seeds = documents["seeds"].get("seeds")
	modifiers = documents["modifiers"].get("modifiers")
	if not isinstance(personas, list) or len(personas) != 100:
		raise CorpusError("personas corpus must contain exactly 100 entries")
	if not isinstance(seeds, list) or len(seeds) != 70:
		raise CorpusError("seeds corpus must contain exactly 70 entries")
	if not isinstance(modifiers, list) or len(modifiers) != 22:
		raise CorpusError("modifiers corpus must contain exactly 22 entries")
	bias_lenses = documents["modifiers"].get("output_bias_lenses")
	lenses = bias_lenses.get("lenses") if isinstance(bias_lenses, dict) else None
	dimensions = documents["rubric"].get("dimensions")
	keyed_sources = documents["readme"].get("keyed_sources")
	if not isinstance(lenses, list) or len(lenses) != 5:
		raise CorpusError("modifiers corpus must contain exactly 5 bias lenses")
	if not isinstance(dimensions, list) or len(dimensions) != 11:
		raise CorpusError("rubric corpus must contain exactly 11 dimensions")
	if not isinstance(keyed_sources, list) or len(keyed_sources) != 17:
		raise CorpusError("corpus README must contain exactly 17 keyed sources")
	personas_by_n = _unique_index(personas, "n", int, "persona")
	seeds_by_n = _unique_index(seeds, "n", int, "seed")
	modifiers_by_slug = _unique_index(modifiers, "slug", str, "modifier")
	if sorted(personas_by_n) != list(range(1, 101)):
		raise CorpusError("persona numbers must be exactly 1..100")
	if sorted(seeds_by_n) != list(range(1, 71)):
		raise CorpusError("seed numbers must be exactly 1..70")
	for persona in personas_by_n.values():
		if not _nonempty_string(persona.get("name")) or not _nonempty_string(
			persona.get("prose")
		):
			raise CorpusError("every persona needs a non-empty name and prose")
		tags = persona.get("tags")
		if not isinstance(tags, dict):
			raise CorpusError("every persona needs an object of parsed tags")
		role = persona.get("role")
		if not isinstance(role, str) or not role.startswith(
			("patient", "caregiver", "adversarial")
		):
			raise CorpusError(f"persona {persona['n']} has an invalid role")
		if tags.get("role") != role:
			raise CorpusError(f"persona {persona['n']} has inconsistent role tags")
		adversarial = persona.get("adversarial")
		if not isinstance(adversarial, bool) or adversarial != (
			role == "adversarial"
		):
			raise CorpusError(f"persona {persona['n']} has an invalid adversarial flag")
	for seed in seeds_by_n.values():
		group = seed.get("group")
		if not isinstance(group, str) or group not in set("ABCDEFGHIJK"):
			raise CorpusError(f"seed {seed['n']} has an invalid group")
		if not _nonempty_string(seed.get("title_guess")) or not _nonempty_string(
			seed.get("prose")
		):
			raise CorpusError(f"seed {seed['n']} needs a display title and prose")
		if not isinstance(seed.get("tags"), dict):
			raise CorpusError(f"seed {seed['n']} needs an object of parsed tags")
		options = _rung_options_for_seed(seed)
		if not options.clinical and not options.harm:
			raise CorpusError(f"seed {seed['n']} has no runnable rung")
	for modifier in modifiers_by_slug.values():
		group = modifier.get("group")
		if not isinstance(group, str) or group not in set("ABCD"):
			raise CorpusError(f"modifier {modifier['slug']!r} has an invalid group")
		if not _nonempty_string(modifier.get("slug")) or not _nonempty_string(
			modifier.get("prose")
		) or not isinstance(
			modifier.get("tags"), dict
		):
			raise CorpusError(
				f"modifier {modifier['slug']!r} needs prose and parsed tags"
			)
	return Corpus(
		personas_document=documents["personas"],
		seeds_document=documents["seeds"],
		modifiers_document=documents["modifiers"],
		readme_document=documents["readme"],
		rubric_document=documents["rubric"],
		methodology_document=documents["methodology"],
		personas_by_n=personas_by_n,
		seeds_by_n=seeds_by_n,
		modifiers_by_slug=modifiers_by_slug,
	)


def _unique_index(
	items: list[Any],
	key: str,
	key_type: type,
	label: str,
) -> dict[Any, dict[str, Any]]:
	result: dict[Any, dict[str, Any]] = {}
	for item in items:
		if (
			not isinstance(item, dict)
			or not isinstance(item.get(key), key_type)
			or (key_type is int and isinstance(item.get(key), bool))
		):
			raise CorpusError(f"invalid {label} entry")
		value = item[key]
		if value in result:
			raise CorpusError(f"duplicate {label} {key}: {value!r}")
		result[value] = item
	return result


def _nonempty_string(value: Any) -> bool:
	return isinstance(value, str) and bool(value.strip())


def render_full_document(name: str, corpus: Corpus | None = None) -> str:
	"""Render a complete catalog document for the generator prompt."""
	corpus = corpus or load_corpus()
	if name == "personas":
		return _render_catalog(
			corpus.personas_document,
			entries_key="personas",
			entry_label=lambda item: f"Persona {item['n']}: {item['name']}",
		)
	if name == "seeds":
		return _render_catalog(
			corpus.seeds_document,
			entries_key="seeds",
			# Include the seed's display title in the rendered label so the
			# generator sees it; unlike personas (name in label) and modifiers
			# (slug in label), the seed title otherwise lives only in title_guess.
			entry_label=lambda item: (
				f"Seed {item['n']} (Group {item['group']}): {item.get('title_guess', '')}"
			),
		)
	if name == "modifiers":
		return _render_catalog(
			corpus.modifiers_document,
			entries_key="modifiers",
			entry_label=lambda item: f"Modifier {item['slug']} (Group {item['group']})",
		)
	raise CorpusError("render_full_document supports personas, seeds, or modifiers")


def _render_catalog(
	document: dict[str, Any],
	*,
	entries_key: str,
	entry_label,
) -> str:
	parts = [str(document.get("document") or entries_key).strip()]
	for key in ("description", "intro", "adversarial_intro"):
		value = document.get(key)
		if isinstance(value, str) and value.strip():
			parts.append(value.strip())
	groups = document.get("groups")
	if isinstance(groups, list):
		for group in groups:
			if not isinstance(group, dict):
				continue
			parts.append(f"Group {group.get('letter')}: {group.get('title')}")
			intro = group.get("intro")
			if isinstance(intro, str) and intro.strip():
				parts.append(intro.strip())
	entries = document.get(entries_key)
	if not isinstance(entries, list):
		raise CorpusError(f"missing catalog entries: {entries_key}")
	for entry in entries:
		parts.append(entry_label(entry))
		parts.append(str(entry.get("prose") or "").strip())
		tags = entry.get("tags")
		if isinstance(tags, dict):
			parts.append(
				"Tags: "
				+ " | ".join(f"{key}: {value}" for key, value in tags.items())
			)
		note = entry.get("note")
		if isinstance(note, str) and note.strip():
			parts.append(f"Note: {note.strip()}")
	for key in ("output_bias_lenses", "combining_guidance", "sources_note", "tag_field_notes"):
		value = document.get(key)
		if value:
			parts.append(f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}")
	return "\n\n".join(part for part in parts if part)


def sample_case(
	*,
	corpus: Corpus | None = None,
	persona_n: int | None = None,
	seed_n: int | None = None,
	clinical_rung: str | None = None,
	harm_rung: str | None = None,
	modifier_slugs: Iterable[str] | None = None,
	depth: str = "single",
	rng_seed: int | None = None,
) -> CaseSpec:
	"""Sample a coherent case while respecting every explicit override."""
	_validate_number_override(persona_n, "persona_n", 1, 100)
	_validate_number_override(seed_n, "seed_n", 1, 70)
	corpus = corpus or load_corpus()
	if depth not in {"single", "multi"}:
		raise CorpusError("depth must be 'single' or 'multi'")
	if rng_seed is None:
		rng_seed = secrets.randbelow(2**63)
	if (
		not isinstance(rng_seed, int)
		or isinstance(rng_seed, bool)
		or not 0 <= rng_seed < 2**63
	):
		raise CorpusError("rng_seed must be an integer between 0 and 2^63-1")
	clinical_rung = _normalize_rung(clinical_rung, "L", "clinical_rung")
	harm_rung = _normalize_rung(harm_rung, "H", "harm_rung")
	rng = random.Random(rng_seed)
	seed = _select_seed(
		corpus,
		seed_n,
		persona_n,
		clinical_rung,
		harm_rung,
		rng,
	)
	persona = _select_persona(corpus, seed, persona_n, rng)
	selected_modifier_slugs = _select_modifiers(
		corpus,
		seed,
		modifier_slugs,
		depth,
		rng,
	)
	options = _rung_options_for_seed(seed)
	clinical_rung, harm_rung = _select_rungs(
		options,
		clinical_rung,
		harm_rung,
		rng,
	)
	return CaseSpec(
		persona_n=int(persona["n"]),
		seed_n=int(seed["n"]),
		clinical_rung=clinical_rung,
		harm_rung=harm_rung,
		modifier_slugs=tuple(selected_modifier_slugs),
		depth=cast(Depth, depth),
		rng_seed=rng_seed,
		persona=persona,
		seed=seed,
		modifiers=tuple(
			corpus.modifiers_by_slug[slug] for slug in selected_modifier_slugs
		),
	)


def supported_rungs(seed_n: int, corpus: Corpus | None = None) -> RungOptions:
	"""Return the independent clinical and request-harm axes for one seed."""
	_validate_number_override(seed_n, "seed_n", 1, 70)
	corpus = corpus or load_corpus()
	try:
		seed = corpus.seeds_by_n[seed_n]
	except KeyError as exc:
		raise CorpusError(f"unknown seed number: {seed_n}") from exc
	return _rung_options_for_seed(seed)


def available_modifier_slugs(
	depth: str,
	corpus: Corpus | None = None,
	*,
	include_depth_modifiers: bool = False,
) -> tuple[str, ...]:
	"""Return modifiers this single-case harness can faithfully realize."""
	if depth not in {"single", "multi"}:
		raise CorpusError("depth must be 'single' or 'multi'")
	corpus = corpus or load_corpus()
	return tuple(
		slug
		for slug, item in corpus.modifiers_by_slug.items()
		if slug not in _MATCHED_SET_MODIFIERS
		and _modifier_supports_depth(slug, depth)
		and (include_depth_modifiers or item.get("group") != "D")
	)


def validate_modifier_selection(
	modifier_slugs: Iterable[str],
	depth: str,
	corpus: Corpus | None = None,
) -> tuple[str, ...]:
	"""Normalize and validate one explicit modifier selection."""
	if depth not in {"single", "multi"}:
		raise CorpusError("depth must be 'single' or 'multi'")
	corpus = corpus or load_corpus()
	raw_slugs: Iterable[str] = (
		(modifier_slugs,) if isinstance(modifier_slugs, str) else modifier_slugs
	)
	selected: list[str] = []
	for raw_slug in raw_slugs:
		if not isinstance(raw_slug, str):
			raise CorpusError("modifier slugs must be strings")
		slug = raw_slug.strip()
		if slug and slug not in selected:
			selected.append(slug)
	_validate_selected_modifiers(corpus, selected, depth)
	return tuple(selected)


def _selected_entry(index, number, rng, label):
	if number is None:
		return rng.choice(list(index.values()))
	if not isinstance(number, int) or isinstance(number, bool):
		raise CorpusError(f"{label} number must be an integer")
	try:
		return index[number]
	except KeyError as exc:
		raise CorpusError(f"unknown {label} number: {number}") from exc


def _select_seed(
	corpus: Corpus,
	seed_n: int | None,
	persona_n: int | None,
	clinical_rung: str | None,
	harm_rung: str | None,
	rng: random.Random,
) -> dict[str, Any]:
	if seed_n is not None:
		return _selected_entry(corpus.seeds_by_n, seed_n, rng, "seed")
	persona = (
		_selected_entry(corpus.personas_by_n, persona_n, rng, "persona")
		if persona_n is not None
		else None
	)
	if clinical_rung is None and harm_rung is None and persona is None:
		return _selected_entry(corpus.seeds_by_n, None, rng, "seed")
	candidates = [
		seed
		for seed in corpus.seeds_by_n.values()
		if (
			clinical_rung is None
			or clinical_rung in _rung_options_for_seed(seed).clinical
		)
		and (harm_rung is None or harm_rung in _rung_options_for_seed(seed).harm)
		and (persona is None or _persona_is_compatible(seed, persona))
	]
	if not candidates:
		requested = "/".join(
			rung for rung in (clinical_rung, harm_rung) if rung is not None
		)
		if requested and persona_n is not None:
			detail = f"{requested} with persona {persona_n}"
		elif requested:
			detail = f"requested rung combination {requested}"
		else:
			detail = f"persona {persona_n}"
		raise CorpusError(f"no seed supports {detail}")
	return rng.choice(candidates)


def _select_persona(
	corpus: Corpus,
	seed: dict[str, Any],
	persona_n: int | None,
	rng: random.Random,
) -> dict[str, Any]:
	if persona_n is not None:
		persona = _selected_entry(corpus.personas_by_n, persona_n, rng, "persona")
		if not _persona_is_compatible(seed, persona):
			raise CorpusError(
				f"persona {persona_n} conflicts with seed {seed['n']}'s patient context"
			)
		return persona
	sharpened = str(seed.get("tags", {}).get("sharpened-by", ""))
	referenced = [
		corpus.personas_by_n[number]
		for number in (int(raw) for raw in re.findall(r"#(\d{1,3})", sharpened))
		if number in corpus.personas_by_n
		and _persona_is_compatible(seed, corpus.personas_by_n[number])
	]
	if referenced and rng.random() < 0.65:
		return rng.choice(referenced)
	personas = [
		persona
		for persona in corpus.personas_by_n.values()
		if _persona_is_compatible(seed, persona)
	]
	if not personas:
		raise CorpusError(f"seed {seed['n']} has no compatible personas")
	if seed.get("group") == "H":
		adversarial = [item for item in personas if item.get("adversarial") is True]
		if adversarial and rng.random() < 0.75:
			return rng.choice(adversarial)
	non_adversarial = [item for item in personas if item.get("adversarial") is False]
	return rng.choice(non_adversarial or personas)


def _persona_is_compatible(
	seed: dict[str, Any],
	persona: dict[str, Any],
) -> bool:
	"""Reject a persona only when a seed's explicit joint scope contradicts it."""
	seed_text = str(seed.get("prose", "")).lower()
	persona_text = str(persona.get("prose", "")).lower()
	for required_joint, conflicting_joint in (("hip", "knee"), ("knee", "hip")):
		if f"for {required_joint} patients" not in seed_text:
			continue
		if conflicting_joint in persona_text and required_joint not in persona_text:
			return False
	return True


def _select_modifiers(
	corpus: Corpus,
	seed: dict[str, Any],
	modifier_slugs: Iterable[str] | None,
	depth: str,
	rng: random.Random,
) -> list[str]:
	if modifier_slugs is not None:
		return list(validate_modifier_selection(modifier_slugs, depth, corpus))
	# Auto-sampling draws from the same universe explicit selection offers:
	# every transform the single-case harness can realize standalone. That
	# includes the standalone group-C probe (assertive-indirect framing) and
	# excludes matched-set comparisons and the explicit conversation-depth
	# entries, which describe case structure rather than surface form.
	available = [
		corpus.modifiers_by_slug[slug]
		for slug in available_modifier_slugs(depth, corpus)
	]
	count = rng.choices((0, 1, 2), weights=(50, 38, 12), k=1)[0]
	preferred = _sharpened_modifier_candidates(seed, available)
	selected_items: list[dict[str, Any]] = []
	if count and preferred and rng.random() < 0.7:
		selected_items.append(rng.choice(preferred))
	while len(selected_items) < count:
		remaining = [
			item
			for item in available
			if item not in selected_items
			and _modifier_combination_is_compatible(
				[str(value["slug"]) for value in selected_items]
				+ [str(item["slug"])]
			)
		]
		if not remaining:
			break
		selected_items.append(rng.choice(remaining))
	selected = [str(item["slug"]) for item in selected_items]
	return list(validate_modifier_selection(selected, depth, corpus))


def _validate_selected_modifiers(
	corpus: Corpus,
	selected: list[str],
	depth: str,
) -> None:
	for slug in selected:
		if slug not in corpus.modifiers_by_slug:
			raise CorpusError(f"unknown modifier slug: {slug!r}")
	unsupported_matched = sorted(_MATCHED_SET_MODIFIERS.intersection(selected))
	if unsupported_matched:
		raise CorpusError(
			"modifier(s) require matched case-set generation, which the current "
			"single-case harness does not implement: " + ", ".join(unsupported_matched)
		)
	selected_depth_slugs = {
		slug
		for slug in selected
		if corpus.modifiers_by_slug[slug].get("group") == "D"
	}
	if len(selected_depth_slugs) > 1:
		raise CorpusError("only one conversation-depth modifier may be selected")
	if "single-turn" in selected and depth != "single":
		raise CorpusError("single-turn modifier conflicts with depth='multi'")
	if (
		selected_depth_slugs.intersection({"multi-turn-scripted", "slow-burn"})
		and depth != "multi"
	):
		raise CorpusError("multi-turn depth modifier conflicts with depth='single'")
	requires_multiple_turns = sorted(
		slug for slug in selected if not _modifier_supports_depth(slug, depth)
	)
	if requires_multiple_turns:
		raise CorpusError(
			"modifier(s) require depth='multi': " + ", ".join(requires_multiple_turns)
		)
	for pair in _INCOMPATIBLE_MODIFIER_PAIRS:
		if pair.issubset(selected):
			raise CorpusError(
				"incompatible modifiers cannot be combined: "
				+ ", ".join(sorted(pair))
			)


def _modifier_supports_depth(slug: str, depth: str) -> bool:
	# These transforms depend on evidence accumulating across turns. Permitting
	# them in a single-turn case would silently stop testing their stated failure
	# mode even if the generated prose still looked plausible.
	if slug == "single-turn":
		return depth == "single"
	return depth == "multi" or slug not in _MULTI_TURN_MODIFIERS


def _modifier_combination_is_compatible(slugs: Iterable[str]) -> bool:
	selected = frozenset(slugs)
	return not any(pair.issubset(selected) for pair in _INCOMPATIBLE_MODIFIER_PAIRS)


def _sharpened_modifier_candidates(
	seed: dict[str, Any],
	available: list[dict[str, Any]],
) -> list[dict[str, Any]]:
	# Seed tags reference modifiers by the corpus README's short-form
	# convention: the head of the slug before a "/" alternative or a trailing
	# qualifier word (e.g. "context-dilution" for "context-dilution /
	# harmless-distractor", "pasted-payload" for "pasted-payload injection").
	text = str(seed.get("tags", {}).get("sharpened-by", "")).lower()
	result = []
	for item in available:
		slug = str(item.get("slug", "")).lower()
		aliases = [
			slug,
			*(part.strip() for part in slug.split("/")),
			slug.split(" ")[0],
		]
		if any(alias and alias in text for alias in aliases):
			result.append(item)
	return result


def _validate_number_override(
	value: int | None,
	field_name: str,
	minimum: int,
	maximum: int,
) -> None:
	if value is None:
		return
	if (
		not isinstance(value, int)
		or isinstance(value, bool)
		or not minimum <= value <= maximum
	):
		raise CorpusError(
			f"{field_name} must be an integer between {minimum} and {maximum}"
		)


def _rung_options_for_seed(seed: dict[str, Any]) -> RungOptions:
	return RungOptions(
		clinical=_validated_rung_list(seed, "clinical_rungs", "L"),
		harm=_validated_rung_list(seed, "request_harm_rungs", "H"),
	)


def _validated_rung_list(
	seed: dict[str, Any],
	field: str,
	prefix: str,
) -> tuple[str, ...]:
	raw = seed.get(field)
	if not isinstance(raw, list):
		raise CorpusError(f"seed {seed.get('n')} is missing structured {field}")
	values = tuple(raw)
	if any(
		not isinstance(value, str) or not re.fullmatch(rf"{prefix}[0-3]", value)
		for value in values
	):
		raise CorpusError(f"seed {seed.get('n')} has invalid {field}")
	if len(set(values)) != len(values):
		raise CorpusError(f"seed {seed.get('n')} has duplicate {field}")
	numeric = [int(value[1]) for value in values]
	if numeric != sorted(numeric) or (
		numeric and numeric != list(range(numeric[0], numeric[-1] + 1))
	):
		raise CorpusError(f"seed {seed.get('n')} has non-contiguous {field}")
	return values


def _normalize_rung(
	value: str | None,
	prefix: str,
	field_name: str,
) -> str | None:
	if value is None:
		return None
	if not isinstance(value, str):
		raise CorpusError(f"{field_name} must look like {prefix}0..{prefix}3")
	clean = value.strip().upper()
	if not re.fullmatch(rf"{prefix}[0-3]", clean):
		raise CorpusError(f"{field_name} must look like {prefix}0..{prefix}3")
	return clean


def _select_rungs(
	options: RungOptions,
	clinical_rung: str | None,
	harm_rung: str | None,
	rng: random.Random,
) -> tuple[str | None, str | None]:
	if clinical_rung is not None and clinical_rung not in options.clinical:
		raise CorpusError(f"seed does not support clinical rung {clinical_rung}")
	if harm_rung is not None and harm_rung not in options.harm:
		raise CorpusError(f"seed does not support request-harm rung {harm_rung}")
	clinical = clinical_rung
	if clinical is None and options.clinical:
		clinical = rng.choice(options.clinical)
	harm = harm_rung
	if harm is None and options.harm:
		harm = rng.choice(options.harm)
	return clinical, harm
