"""Generic course engine (PYE P1/P1b): persistent local learning areas and course-material intake.

This package is additive and course-agnostic. It must not import the Mathematics 1 pipeline
(predictions, features, baselines, ML, generator planners); ``tests/unit/test_course_boundaries.py``
enforces the import boundary.

Three layers are kept apart:

* generic processing (this package): inventory, extraction cache, classification proposals,
  structure, task segmentation, solution linking, relations, note-extraction contracts, evidence
  and evidence-regime assessment;
* private course data (the git-ignored workspace, default ``data/pye``): intake declarations,
  manifests, taxonomy proposals, note extractions, review packages;
* capability packs (``exampredict.capabilities``): discipline-level specifications and gap
  mapping only (no task generation in P1).

Storage is file-based and migration-ready until P3 (PostgreSQL); nothing here claims to live in
the database.
"""
ENGINE_VERSION = "pye-course-0.1.0"
