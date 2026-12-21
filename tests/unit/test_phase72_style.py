"""Phase 7.2 package A: the versioned examination-style profile."""
from __future__ import annotations

import shutil

import pytest
import yaml

from exampredict.generator.v2 import style


def _strings(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)
    elif x is not None:
        yield str(x)


def test_profile_loads_with_hash():
    prof, sha = style.load("math1_hka_midterm", 1)
    assert len(sha) == 64
    assert prof["structure"]["subtask_points"]["median"] == 3
    assert prof["structure"]["subtask_points"]["quartiles"] == [2, 3, 5]
    assert prof["derived_from"]["human_verification"] is False
    assert set(style.REQUIRED) <= set(prof)


def test_profile_contains_no_exam_text():
    prof, _ = style.load()
    # abstract descriptions only: no long sentences that could be copied question text
    assert max(len(s) for s in _strings(prof)) < 600
    blob = " ".join(_strings(prof))
    for marker in ("Bestimmen Sie alle", "Berechnen Sie $", "Aufgabe 1:", "Name:", "Matrikel"):
        assert marker not in blob


@pytest.mark.parametrize("bad", ["../x", "A-B", ""])
def test_invalid_reference_rejected(bad):
    with pytest.raises(style.StyleError):
        style.style_path(bad, 1)


def test_validation_rejects_broken_profile(tmp_path):
    src = style.style_path("math1_hka_midterm", 1)
    dst = tmp_path / src.name
    shutil.copy(src, dst)
    prof = yaml.safe_load(dst.read_text(encoding="utf-8"))
    del prof["notation"]
    prof["derived_from"]["human_verification"] = True
    dst.write_text(yaml.safe_dump(prof, allow_unicode=True), encoding="utf-8")
    with pytest.raises(style.StyleError, match="notation"):
        style.load("math1_hka_midterm", 1, root=tmp_path)


def test_name_mismatch_rejected(tmp_path):
    src = style.style_path("math1_hka_midterm", 1)
    shutil.copy(src, tmp_path / "other_v1.yaml")
    with pytest.raises(style.StyleError, match="do not match"):
        style.load("other", 1, root=tmp_path)
