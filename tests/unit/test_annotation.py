import textwrap

from exampredict.annotation import check_coverage, load_annotation, load_taxonomy


def _write(tmp_path, body):
    p = tmp_path / "a.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def test_taxonomy_is_consistent():
    tax = load_taxonomy()
    assert tax.coarse("MOD.LINEQ") == "MOD" and tax.level("MOD.LINEQ") == 2
    assert tax.is_conditional("LA.VEC") and not tax.is_conditional("POLY.DIV")
    assert all(tax.coarse(c) in tax.topics for c in tax.topics)


def test_valid_annotation(tmp_path):
    tax = load_taxonomy()
    ann = load_annotation(_write(tmp_path, """
        exam_key: X
        source_doc_key: d
        taxonomy: math1_hka@1
        status: proposed
        items:
          1a: {topics: {MOD.LINEQ: 1}, vehicles: [MOD.INV], types: [SOLVE_EQUATION], conf: 0.9}
          "2": {topics: {ALG.RING: 0.5, LA.SPACE: 0.5}, types: [COMPUTE]}
        """), tax)
    assert not ann.errors and not ann.fully_verified
    assert check_coverage(ann, ["1a", "2"]) == []
    assert check_coverage(ann, ["1a", "2", "3"]) == ["unannotated sub-parts: ['3']"]


def test_invalid_annotation_reports_all_problems(tmp_path):
    tax = load_taxonomy()
    ann = load_annotation(_write(tmp_path, """
        exam_key: X
        source_doc_key: d
        taxonomy: math1_hka@1
        status: verified
        items:
          1a: {topics: {NOPE: 1}, types: [COMPUTE]}
          1b: {topics: {MOD.ARITH: 0.7}, types: [BOGUS]}
          1c: {topics: {MOD.ARITH: 1}, vehicles: [MOD.ARITH], types: []}
        """), tax)
    text = " | ".join(ann.errors)
    for needle in ("unknown topic NOPE", "unknown task type BOGUS", "weights sum to 0.7",
                   "no task type", "both primary and vehicle", "requires a reviewer"):
        assert needle in text


def test_ai_review_is_recorded_but_never_counts_as_verification(tmp_path):
    tax = load_taxonomy()
    ann = load_annotation(_write(tmp_path, """
        exam_key: X
        source_doc_key: d
        taxonomy: math1_hka@1
        annotator: some-model
        status: proposed
        ai_review: {reviewer: "assistant (AI-assisted, not human)", date: 2026-12-06,
                    method: m, pages: [2], human_verification: false}
        items:
          1a: {topics: {FUNC.PROP: 1}, types: [CLASSIFY], ai: revised,
               prev: {topics: {PERM.NOTATION: 1}, types: [CLASSIFY]}}
          1b: {topics: {MOD.ARITH: 1}, types: [TABLE], ai: agree}
        """), tax)
    assert not ann.errors
    assert ann.ai_review.pages == (2,)
    assert ann.items["1a"].previous == {"topics": {"PERM.NOTATION": 1}, "types": ["CLASSIFY"]}
    assert not ann.human_verified and ann.verification_status == "proposed"


def test_ai_review_rules(tmp_path):
    tax = load_taxonomy()
    ann = load_annotation(_write(tmp_path, """
        exam_key: X
        source_doc_key: d
        taxonomy: math1_hka@1
        status: proposed
        items:
          1a: {topics: {FUNC.PROP: 1}, types: [CLASSIFY], ai: revised}
          1b: {topics: {MOD.ARITH: 1}, types: [TABLE], ai: maybe}
        """), tax)
    text = " | ".join(ann.errors)
    for needle in ("requires the previous labels", "invalid ai verdict", "without file-level ai_review"):
        assert needle in text


def test_verification_must_be_human_and_named(tmp_path):
    tax = load_taxonomy()
    body = """
        exam_key: X
        source_doc_key: d
        taxonomy: math1_hka@1
        annotator: a
        reviewer: {reviewer}
        status: verified
        items:
          1a: {{topics: {{MOD.ARITH: 1}}, types: [TABLE]}}
        """
    ai = load_annotation(_write(tmp_path, body.format(reviewer='"claude-opus (AI-assisted)"')), tax)
    assert any("automated system" in e for e in ai.errors) and not ai.human_verified
    item_only = load_annotation(_write(tmp_path, body.format(reviewer="null").replace(
        "status: verified", "status: proposed").replace("types: [TABLE]", "types: [TABLE], status: verified")), tax)
    assert any("requires a reviewer" in e for e in item_only.errors)
    human = load_annotation(_write(tmp_path, body.format(reviewer="Kai Maier")), tax)
    assert not human.errors and human.human_verified and human.verification_status == "verified"
