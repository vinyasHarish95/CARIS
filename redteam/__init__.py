"""CARIS red-team human-annotation web component.

A separate top-level web surface (not part of the patient-facing product) where
medical students / clinicians grade the synthetic QA study: harm/severity rung
validation, CARIS response validation, and adversarial safety labelling. It reads
a committed, immutable study file produced by ``qa gen-redteam-export`` and writes
human annotations to its own ``redteam`` Postgres schema. See ``redteam/`` in
``AGENTS.md`` for the governance boundaries.
"""
