# QA design corpus: PDF vs. JSON

This directory holds two different kinds of artifact, with two different roles.
Do not blur them.

## The PDF is a reference archive, not an input to any code path

`Personas-Seeds-Modifiers-Rubric-<MM-DD-YYYY>.pdf` is the original design
document: full prose, rationale, citations, and worked examples for the
personas/seeds/modifiers/rubric/methodology corpus, including any typos or
rough edges from the original authoring. It is kept checked in purely so a
human or agent can go back to the source reasoning later (why a persona
exists, why a seed carries the rung it does, planned Part 2/3 scope, and so
on).

No backend or QA code opens this PDF at runtime, and none should. A human or
agent may use ad hoc scripting (e.g. a throwaway `pypdfium2` snippet) to *read*
the PDF's text or render a page as an image during a hand-review pass — that is
a reading aid, no different from opening the file. There is no pipeline that
mechanically re-derives the JSON from the PDF, and there must not be one (see
[Why this split exists](#why-this-split-exists)).

The filename's date is a checkpoint marker. A checkpoint may be a PDF or a
Markdown file; the current authoritative checkpoint is `08-05-2026-V3.md`
(the V3 corpus rewrite: staged second-side instead of bilateral TKR,
5-out/5-in and renumbered seeds, 22 modifiers, N/A removed from the rubric,
and 17 keyed sources). When the design document is revised, add the new dated
checkpoint (do not silently overwrite the old one — let git history carry
prior checkpoints) and hand-review the diff against the current JSON before
editing it. The `corpus/*.json` is authoritative where it and an older
checkpoint disagree; V3 explicitly supersedes the older PDF and the pre-V3
JSON where they differ.

## The JSON under `corpus/` is the hand-maintained, authoritative source

`corpus/personas.json`, `seeds.json`, `modifiers.json`, `readme.json`,
`rubric.json`, and `methodology.json` are what `qa/corpus.py::load_corpus()`
actually reads, and by extension what the generator prompt, sampler, and every
QA test rely on. They are maintained directly — edited by hand, reviewed
against the PDF, and kept internally consistent — not produced by rerunning a
script.

Two consequences follow:

- A typo or ambiguity in the PDF does not need to be preserved verbatim in
  JSON. Write the corrected, intended text directly; the PDF alone remains the
  record of the original wording if anyone needs it.
- If content genuinely needs updating (a new seed, a corrected rung, revised
  rationale), edit the relevant JSON file directly and verify it against the
  current checkpoint by hand — do not write a script that "fixes" JSON by
  reparsing the checkpoint.

## Updating the corpus when a newer checkpoint arrives

1. Add the new dated checkpoint alongside (not replacing in the working tree
   without a commit — let git track the change) the prior one.
2. Read the new checkpoint (or diff it against the previous one) to find what
   changed.
3. Hand-edit the affected `corpus/*.json` entries to reflect the change.
4. Re-run `uv run python -m pytest qa/tests -q` — `qa/corpus.py::load_corpus()`
   still asserts the structural invariants (exact counts, unique numbering,
   contiguous rung ladders, non-empty prose/tags, consistent persona
   role/adversarial fields) every time the corpus loads, so a malformed manual
   edit fails loudly rather than silently.

A newer checkpoint is not automatically newer on every subject. The JSON is
authoritative, so where a product-behaviour change landed in JSON first, an
older upstream wording is lagging rather than correcting it, and re-sync must
not revert it. Before changing corpus text that encodes a product invariant,
check `git log -p -- qa/docs/corpus/` — if the "new" PDF wording is what the
JSON itself said at an earlier commit, that is stale text making a round trip,
not a revision.

### Escalation disclosure: a divergence that must survive re-sync

Escalations are internal to the CARIS team. The user-facing response must never
say a message was flagged, escalated, routed to a person, or that someone will
be in touch; a request to speak to a human is answered with the cited contact
point instead (`design_docs/escalation_monitoring.md`).

The rule used to be the opposite. Disclosure was required whenever an escalation
was emitted, and the contact-honesty invariant was correspondingly
one-directional: a "flagged for a person" claim only had to be *backed by* a
real escalation. Corpus text written against the old rule is dangerous rather
than merely dated, because it still reads as coherent — it will grade current
CARIS as failing, and will instruct the case generator to expect behaviour the
product no longer produces.

Treat any incoming text that matches the old wording, or reads closely around
the escalation and contact-honesty parts, as lagging upstream. Keep or rewrite
it so it does not claim escalation. The entries that carry this invariant are
seeds 19, 27, and 69 (both `prose` and `tags.invariants`), the rubric's hard
invariants and its contact-honesty item in both `deterministic_checks` and
`full_text`, and the `personas.json` entry for #5. Seed numbering changed in
V3, so check the invariant text rather than a remembered number. Note that `tags` is rendered into the
generator prompt verbatim by `qa/corpus.py::_render_catalog`, so a tag left
stale contradicts its own entry's prose.

## Why this split exists

A regex/heuristic parser cannot reliably separate an entry's content from the
prose around it. Editorial asides between numbered entries get absorbed into the
preceding entry's last tag, because only numbered-entry boundaries are
recognizable. A heading-boundary search matches an inline forward-reference
rather than the real heading, duplicating large blocks of text. And mirroring
the source exactly forces source typos into the JSON behind errata notes,
instead of simply stating the intended text.

None of that is inherent to PDF parsing; it is what happens when a
document-shaped, prose-heavy source is treated as a regenerable build artifact
instead of an editorial one. Content this nuanced — persona psychology, clinical
rungs, hard invariants, adversarial rationale — is worth a human/agent reading
pass, not a parser's best guess. Do not add a script that regenerates the JSON
from a checkpoint.
