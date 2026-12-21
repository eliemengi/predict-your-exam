"""Phase 3 feature engineering: labels, historical/curriculum/structural features, datasets.

Two strictly separated modes:
- ``exploratory``: may use proposed annotations; every output is marked provisional.
- ``validated``: only exams whose annotation is completely human-verified.

Nothing in this package trains or evaluates a model.
"""
MODES = ("exploratory", "validated")
