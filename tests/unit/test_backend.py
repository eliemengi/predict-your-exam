"""Generic backend: course registry, safe incremental inventory, saved scopes, model versions, gates (synthetic data)."""
from __future__ import annotations

import ast
import dataclasses
import datetime as dt
import json
import re
import shutil
import unicodedata
import zipfile

import pytest
import yaml

from exampredict.backend import cli
from exampredict.backend import courses as K
from exampredict.backend import materials as M
from exampredict.backend.catalogue import publish_unit
from exampredict.backend.contracts import BackendError, NotSupported, PredictionRefused
from exampredict.backend.service import Backend
from exampredict.backend.store import ModelStore, ScopeStore
from exampredict.config import PROJECT_ROOT
from exampredict.studyscope import ScopeError, ScopeRequest, latest_version, load_catalogue, resolve

CATALOGUE = {
    "catalogue_id": "demo", "version": 1, "module": "DEMO", "semester": "WS2030/31",
    "topics": [{"id": "T.A", "name": "Alpha"}, {"id": "T.B", "name": "Beta"}],
    "units": [{"id": "1", "title": "Eins", "topics": ["T.A"]}],
    "concepts": [{"id": "a.one", "name": "eins", "topic": "T.A", "unit": "1"},
                 {"id": "b.one", "name": "zwei", "topic": "T.B", "unit": None}]}


def _pdf(path, text: str = "Text", **save) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), text)
    doc.save(str(path), **save)
    doc.close()
    return path.read_bytes()


class DemoAdapter:
    """A second, non-mathematical course: the service must work with nothing but the contract."""
    capabilities = frozenset({"materials", "train", "predict", "generate"})

    def __init__(self, cat_path, roots) -> None:
        self.cat_path, self.roots, self.registered, self.ready, self.predicted = cat_path, roots, [], False, 0

    def _cat(self):
        return load_catalogue(latest_version(self.cat_path))

    def knowledge(self):
        return self._cat().to_dict()

    def resolve_scope(self, request):
        try:
            return resolve(self._cat(), ScopeRequest.from_dict(request)).to_dict()
        except ScopeError as e:
            raise BackendError(str(e)) from e

    def scan_options(self):
        return {"roots": [(r, 12) for r in self.roots]}

    def materials_registered(self, documents):
        self.registered += documents
        return {"n": len(documents)}

    def evaluate(self):
        raise AssertionError("not a capability of this course")

    def train(self):
        return {"method": "demo", "evaluation": "run-1", "shares": {"T.A": 1.0}}

    def readiness(self):
        return [{"condition": "owner", "ok": self.ready, "detail": "authorisation"}]

    def predict(self, model, scope):
        self.predicted += 1
        return {"method": model["method"], "topics": scope["topics"]}

    def generation_preflight(self, scope):
        return {"creates_exam": False, "topics": scope["topics"]}


@pytest.fixture
def demo(tmp_path):
    cat = tmp_path / "scope" / "demo_v1.yaml"
    cat.parent.mkdir()
    cat.write_text(yaml.safe_dump(CATALOGUE, allow_unicode=True), encoding="utf-8")
    (tmp_path / "in").mkdir()
    course = K.Course("demo", "Demo", "DEMO", "de", tmp_path / "store", "exampredict.x:Y", ())
    a = DemoAdapter(cat, [tmp_path / "in"])
    return Backend(courses={"demo": course}, adapters={"demo": a}), a, tmp_path


# --------------------------------------------------------------------------- boundaries
def test_shared_package_knows_no_subject_and_no_course_module():
    files = sorted((PROJECT_ROOT / "src/exampredict/backend").glob("*.py"))
    assert len(files) >= 7
    allowed = {"exampredict.backend", "exampredict.config", "exampredict.studyscope", "exampredict.ingest"}
    for f in files:
        text = f.read_text(encoding="utf-8")
        for n in ast.walk(ast.parse(text)):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            for name in names:
                assert not name.startswith("exampredict") or ".".join(name.split(".")[:2]) in allowed, (f.name, name)
        assert not re.search(r"math(?!etic)|matri[xc]|eigen|determinant|automat(a|en)|LA\.", text, re.IGNORECASE), f.name


def test_registered_courses_and_targets():
    b = Backend()
    (c,) = [x for x in b.courses() if x["course_id"] == "math1_hka"]
    states = {t["target_id"]: t["state"] for t in c["targets"]}
    assert list(states.values()).count("active") == 1 and c["active_target"].endswith("final")
    assert next(s for t, s in states.items() if t.endswith("midterm")) == "concluded"
    t = next(t for t in c["targets"] if t["state"] == "active")
    assert (t["exam_date"], t["duration_minutes"], t["exam_date_status"]) == ("2027-02-24", 90, "preliminary")
    with pytest.raises(BackendError, match="unknown course"):
        b.knowledge("nope")


@pytest.mark.parametrize("change,msg", [
    ({"adapter": "os:system"}, "invalid adapter"), ({"adapter": "exampredict.x:Y;import os"}, "invalid adapter"),
    ({"course_id": "../x"}, "invalid course id"), ({"store": "../../elsewhere"}, "leaves the project"),
    ({"targets": [{"path": "../t.yaml", "state": "active"}]}, "leaves the project"),
    ({"targets": [{"path": "t.yaml", "state": "maybe"}]}, "unknown target state"),
    ({"targets": [{"path": "t.yaml", "state": "active"}] * 2}, "more than one active")])
def test_course_file_cannot_name_foreign_code_or_paths(tmp_path, change, msg):
    (tmp_path / "t.yaml").write_text("target_id: t\n", encoding="utf-8")
    raw = {"course_id": "demo", "name": "Demo", "module": "D", "store": "store", "adapter": "exampredict.x:Y", "targets": []}
    p = tmp_path / "demo.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert K.load_course(p, tmp_path).store == (tmp_path / "store").resolve()
    p.write_text(yaml.safe_dump(raw | change), encoding="utf-8")
    with pytest.raises(BackendError, match=msg):
        K.load_course(p, tmp_path)


# --------------------------------------------------------------------------- safe scan
def test_scan_classifies_by_content(tmp_path):
    a = _pdf(tmp_path / "a.pdf", "A")
    (tmp_path / "b_copy.pdf").write_bytes(a)
    g = _pdf(tmp_path / "gen.pdf", "G")
    _pdf(tmp_path / "known.pdf", "K")
    _pdf(tmp_path / "locked.pdf", "L", encryption=4, user_pw="x", owner_pw="y")
    (tmp_path / "fake.pdf").write_bytes(b"MZ not a pdf")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 \x00\x01")
    nfd = unicodedata.normalize("NFD", "Übung.pdf")
    _pdf(tmp_path / nfd, "U")
    known = {M.hashlib.sha256((tmp_path / "known.pdf").read_bytes()).hexdigest(): "slides"}
    r = M.scan([tmp_path], known, {M.hashlib.sha256(g).hexdigest()})
    s = {f.name: f for f in r.found}
    assert {n: f.status for n, f in s.items()} == {
        "a.pdf": "new", "b_copy.pdf": "duplicate", "gen.pdf": "generated", "known.pdf": "known", "locked.pdf": "rejected",
        "fake.pdf": "rejected", "broken.pdf": "rejected", "Übung.pdf": "new"}
    assert s["known.pdf"].role == "slides" and "encrypted" in s["locked.pdf"].reason and "not a PDF" in s["fake.pdf"].reason
    assert M.read_document(s["Übung.pdf"].location)[:5] == b"%PDF-"          # decomposed names stay readable
    again = M.merge([r, M.scan([tmp_path], known)])
    assert again.by_status()["new"] == 2 and sum(f.name == "gen.pdf" and f.status == "new" for f in again.found) == 0


def test_scan_depth_and_selection(tmp_path):
    (tmp_path / "sub").mkdir()
    _pdf(tmp_path / "top.pdf")
    _pdf(tmp_path / "sub" / "deep.pdf", "D")
    assert {f.name for f in M.scan([tmp_path], {}, max_depth=0).found} == {"top.pdf"}
    assert {f.name for f in M.scan([tmp_path], {}, select=lambda p: p.endswith("deep.pdf")).found} == {"deep.pdf"}
    with pytest.raises(M.MaterialError, match="not a folder"):
        M.scan([tmp_path / "none"], {})


def test_archives_are_read_without_extraction(tmp_path):
    blob = _pdf(tmp_path / "x.pdf")
    (tmp_path / "x.pdf").unlink()
    with zipfile.ZipFile(tmp_path / "ok.zip", "w") as z:
        z.writestr("folder/Übung 1.pdf", blob)
        z.writestr("folder/readme.txt", "x")
    for name, member in (("up.zip", "../evil.pdf"), ("abs.zip", "/evil.pdf"), ("drive.zip", "C:/evil.pdf")):
        with zipfile.ZipFile(tmp_path / name, "w") as z:
            z.writestr(member, blob)
    with zipfile.ZipFile(tmp_path / "bomb.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bomb.pdf", b"\0" * 5_000_000)
    with zipfile.ZipFile(tmp_path / "link.zip", "w") as z:
        i = zipfile.ZipInfo("link.pdf")
        i.external_attr = 0o120777 << 16
        z.writestr(i, "/etc/passwd")
    (tmp_path / "broken.zip").write_bytes(b"PK\x03\x04broken")
    before = sorted(tmp_path.rglob("*"))
    r = M.scan([tmp_path], {})
    s = {f.name: f for f in r.found}
    assert s["Übung 1.pdf"].status == "new" and M.read_document(s["Übung 1.pdf"].location) == blob
    assert {n for n, f in s.items() if f.status == "rejected"} == {"up.zip", "abs.zip", "drive.zip", "bomb.zip", "link.zip",
                                                                   "broken.zip"}
    assert sorted(tmp_path.rglob("*")) == before and not (tmp_path.parent / "evil.pdf").exists()
    with pytest.raises(M.MaterialError, match="no such archive member"):
        M.read_document(f"{tmp_path / 'ok.zip'}!other.pdf")


def test_scan_limits(tmp_path, monkeypatch):
    for i in range(3):
        _pdf(tmp_path / f"{i}.pdf", str(i))
    monkeypatch.setattr(M, "MAX_FILES", 2)
    with pytest.raises(M.MaterialError, match="more than 2 files"):
        M.scan([tmp_path], {})
    monkeypatch.setattr(M, "MAX_FILES", 10)
    monkeypatch.setattr(M, "MAX_TOTAL_BYTES", 100)
    with pytest.raises(M.MaterialError, match="scan limit"):
        M.scan([tmp_path], {})
    monkeypatch.setattr(M, "MAX_TOTAL_BYTES", 10**9)
    monkeypatch.setattr(M, "MAX_FILE_BYTES", 10)
    assert {f.reason for f in M.scan([tmp_path], {}).found} == {"file too large"}
    monkeypatch.setattr(M, "MAX_FILE_BYTES", 10**9)
    monkeypatch.setattr(M, "MAX_PAGES", 0)
    assert {f.status for f in M.scan([tmp_path], {}).found} == {"rejected"}


def test_links_out_of_the_folder_are_not_followed(tmp_path):
    import subprocess

    (tmp_path / "outside").mkdir()
    (tmp_path / "in").mkdir()
    _pdf(tmp_path / "outside" / "secret.pdf")
    link = tmp_path / "in" / "link"
    try:
        link.symlink_to(tmp_path / "outside", target_is_directory=True)
    except OSError:                                                       # Windows without the right: use a junction
        if subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(tmp_path / "outside")], capture_output=True,
                          check=False).returncode:
            pytest.skip("neither symbolic links nor junctions can be created here")
    assert (link / "secret.pdf").is_file() and M.scan([tmp_path / "in"], {}).found == []


# --------------------------------------------------------------------------- inventory
def _doc(c: str, role: str = "slides", **kw) -> dict:
    return {"sha256": c * 64, "name": f"{c}.pdf", "role": role, **kw}


def test_inventory_grows_by_versions_and_detects_changes(tmp_path):
    inv = M.Inventory(tmp_path)
    assert inv.load()["version"] == 0 and inv.known() == {}
    one = inv.register([_doc("a", unit="22"), _doc("b", "exercise")])
    assert (one["version"], one["changed"]) == (1, 2) and one["documents"][0]["semester"] is None        # unknown = null
    assert inv.register([_doc("b", "exercise")])["version"] == 1                                         # nothing new
    two = inv.register([_doc("c"), _doc("b", "exercise", week="5")])
    assert two["version"] == 2 and two["parent_sha256"] == one["content_sha256"] and len(two["documents"]) == 3
    assert inv.diff(1, 2) == {"added": ["c.pdf"], "changed": ["b.pdf"]}
    assert inv.load(1)["documents"] == one["documents"]
    for bad in (_doc("d", "nonsense"), {"sha256": "x", "name": "x", "role": "slides"}, {**_doc("d"), "name": ""}):
        with pytest.raises(M.MaterialError):
            inv.register([bad])
    p = inv.dir / "v0001.json"
    p.write_text(p.read_text(encoding="utf-8").replace("a.pdf", "z.pdf"), encoding="utf-8")
    with pytest.raises(M.MaterialError, match="was changed"):
        inv.load(1)


def test_new_material_is_found_once_and_registered(demo):
    b, a, tmp = demo
    _pdf(tmp / "in" / "s1.pdf", "1")
    (f,) = b.scan("demo").new()
    entry = {"sha256": f.sha256, "name": f.name, "role": "slides", "locations": [f.location]}
    out = b.register("demo", [entry])
    assert (out["version"], out["changed"], out["course"]) == (1, 1, {"n": 1})
    assert b.scan("demo").by_status() == {"known": 1}
    assert b.register("demo", [entry])["changed"] == 0 and len(a.registered) == 1
    _pdf(tmp / "in" / "s2.pdf", "2")
    assert [x.name for x in b.scan("demo").new()] == ["s2.pdf"]


# --------------------------------------------------------------------------- scopes and catalogue
def test_scope_selection_never_changes_the_course(demo):
    b, a, tmp = demo
    blob, before = a.cat_path.read_bytes(), b.knowledge("demo")
    b.save_scope("demo", "nur-a", "generation", {"mode": "topics", "topics": ["T.A"]})
    with pytest.raises(BackendError):
        b.save_scope("demo", "leer", "generation", {"exclude_topics": ["T.A"]})
    assert a.cat_path.read_bytes() == blob and b.knowledge("demo") == before
    assert [s["name"] for s in b.scopes("demo")] == ["nur-a"]


def test_saved_scope_grows_with_the_next_unit(demo):
    b, a, _ = demo
    b.save_scope("demo", "alles", "generation", {"mode": "covered"})
    old = a.cat_path.read_bytes()
    new = publish_unit(a.cat_path, {"id": "2", "title": "Zwei: \"Beta\"", "topics": ["T.B"], "published_on": "2031-01-07"},
                       ["b.one"], [{"id": "b.two", "name": "neu", "topic": "T.B"}])
    assert new.name == "demo_v2.yaml" and a.cat_path.read_bytes() == old
    s = b.load_scope("demo", "alles")
    assert s["resolved"]["units"] == ["1", "2"] and s["catalogue_changed"]
    assert set(s["resolved"]["concepts"]) == {"a.one", "b.one", "b.two"}
    assert b.resolve_scope("demo", {"as_of": "2031-01-01"})["units"] == ["1"]
    for unit, con, extra in (({"id": "2", "title": "x"}, [], None), ({"id": "3", "title": "x"}, ["b.one"], None),
                             ({"id": "3", "title": "x"}, ["zzz"], None), ({"id": "../3", "title": "x"}, [], None),
                             ({"id": "3", "title": "x"}, [], [{"id": "a.one", "name": "n", "topic": "T.A"}])):
        with pytest.raises(BackendError):
            publish_unit(a.cat_path, unit, con, extra)
    with pytest.raises(ScopeError):
        publish_unit(a.cat_path, {"id": "3", "title": "x", "topics": ["NOPE"]}, [])
    assert sorted(p.name for p in a.cat_path.parent.iterdir()) == ["demo_v1.yaml", "demo_v2.yaml"]


def test_real_catalogue_accepts_the_next_unit(tmp_path):
    src = latest_version(PROJECT_ROOT / "config/scope/math1_hka_ws2627_v1.yaml")
    shutil.copy(src, tmp_path / src.name)
    before = resolve(load_catalogue(src))
    out = publish_unit(tmp_path / src.name, {"id": "23", "title": "Determinanten", "topics": ["LA.DET"]}, ["la.determinant"])
    after = resolve(load_catalogue(out))
    assert after.units == (*before.units, "23") and after.concepts == before.concepts | {"la.determinant"}


def test_scope_store_versions_and_names(tmp_path):
    st = ScopeStore(tmp_path)
    r1 = st.save("x", "generation", {"mode": "covered"}, {"v": 1})
    assert st.save("x", "generation", {"mode": "covered"}, {"v": 1}) == r1
    assert st.save("x", "generation", {"mode": "full"}, {"v": 1})["version"] == 2
    assert st.load("x", 1)["body"]["request"] == {"mode": "covered"} and st.load("x")["version"] == 2
    with pytest.raises(BackendError, match="another name"):
        st.save("x", "prediction", {}, {})
    with pytest.raises(BackendError, match="unknown purpose"):
        st.save("y", "other", {}, {})
    for bad in ("../x", "X", "", "a/b"):
        with pytest.raises(BackendError):
            st.load(bad)
    for v in (0, 3):
        with pytest.raises(BackendError):
            st.load("x", v)


def test_model_store_is_content_addressed(tmp_path):
    st = ModelStore(tmp_path)
    r, new = st.save({"method": "m", "evaluation": "e"}, {"python": "3"})
    assert new and st.save({"method": "m", "evaluation": "e"}, {"python": "4"}) == (r, False)
    assert st.list()[0]["model_id"] == r["model_id"]
    for bad in ("../x", "model-zz", "model-000000000000"):
        with pytest.raises(BackendError):
            st.load(bad)
    p = st.dir / f"{r['model_id']}.json"
    p.write_text(p.read_text(encoding="utf-8").replace('"m"', '"n"'), encoding="utf-8")
    with pytest.raises(BackendError, match="changed"):
        st.load(r["model_id"])


# --------------------------------------------------------------------------- requests
def test_prediction_only_behind_the_gate(demo):
    b, a, _ = demo
    mid = b.train("demo")["model_id"]
    assert b.train("demo")["new"] is False
    b.save_scope("demo", "gen", "generation", {})
    with pytest.raises(PredictionRefused, match="authorisation"):
        b.request_prediction("demo", mid, {})
    assert a.predicted == 0
    a.ready = True
    assert b.request_prediction("demo", mid, {}) == {"method": "demo", "topics": ["T.A"]}
    with pytest.raises(BackendError, match="not a prediction scope"):
        b.request_prediction("demo", mid, "gen")
    a.readiness = lambda: []                                              # no conditions is not permission
    with pytest.raises(PredictionRefused):
        b.request_prediction("demo", mid, {})


def test_missing_capability_is_refused(demo):
    b, _, _ = demo
    with pytest.raises(NotSupported):
        b.evaluate("demo")
    assert b.generation_preflight("demo", {})["creates_exam"] is False


# --------------------------------------------------------------------------- Mathematics 1 behind the backend
@pytest.fixture
def math1(tmp_path):
    from exampredict.finalexam.adapter import Math1Adapter

    c = dataclasses.replace(K.load_courses()["math1_hka"], store=tmp_path)
    return Math1Adapter(c), tmp_path


def test_final_examination_prediction_needs_the_owner(math1, monkeypatch):
    from exampredict.finalexam import production as P

    a, _ = math1
    monkeypatch.setattr(P, "latest_backtest", lambda root: {"run_id": "r", "leakage_checks": [{"check": "x", "status": "pass"}]})
    c = {x["condition"]: x["ok"] for x in a.readiness(dt.date(2027, 1, 10))}
    assert c == {"exam_not_held": True, "owner_authorisation": False, "backtest": True}
    assert not a.readiness(dt.date(2027, 2, 24))[0]["ok"]                  # no prediction on the day of the examination
    with pytest.raises(BackendError, match="refused"):
        a.predict({"shares": {}}, a.resolve_scope({}))
    monkeypatch.setattr(P, "latest_backtest", lambda root: {"run_id": "r", "leakage_checks": [{"check": "x", "status": "fail"}]})
    assert not a.readiness(dt.date(2027, 1, 10))[2]["ok"]


def test_new_sheet_enters_the_next_sources_version(math1):
    a, store = math1
    base = store / "base"
    v1 = store / "sources_v1.yaml"
    v1.write_text(yaml.safe_dump({"version": 1, "base": str(base), "sources": [{"path": "old.pdf", "role": "slides"}]}),
                  encoding="utf-8")
    blob = v1.read_bytes()
    new = {"sha256": "a" * 64, "name": "23.pdf", "role": "slides", "unit": "23", "locations": [str(base / "23.pdf")]}
    out = a.materials_registered([new, {**new, "name": "old.pdf", "locations": [str(base / "old.pdf")]},
                                  {**new, "name": "kl.pdf", "role": "final_exam"}])
    assert (out["sources_added"], out["needs_decision"], out["sources_file"]) == (1, ["kl.pdf"], "sources_v2.yaml")
    v2 = yaml.safe_load((store / "sources_v2.yaml").read_text(encoding="utf-8"))
    assert v1.read_bytes() == blob and len(v2["sources"]) == 2 and v2["sources"][-1]["unit"] == "23"
    assert a.materials_registered([new])["sources_added"] == 0


def test_scan_folders_are_private_configuration(math1):
    a, store = math1
    with pytest.raises(BackendError, match="scan.yaml"):
        a.scan_options()
    (store / "sources_v1.yaml").write_text(yaml.safe_dump({"base": str(store), "sources": []}), encoding="utf-8")
    (store / "scan.yaml").write_text(yaml.safe_dump({"roots": [{"path": "own", "depth": 1}, {"path": "mix", "shared": True}]}),
                                     encoding="utf-8")
    o = a.scan_options()
    assert o["roots"] == [((store / "own").resolve(), 1), ((store / "mix").resolve(), 12)]
    assert o["select"](str(store / "own" / "brief.pdf")) and not o["select"](str(store.resolve() / "mix" / "brief.pdf"))
    assert o["select"](str(store.resolve() / "mix" / "Mathe 3.pdf"))
    for f in (PROJECT_ROOT / "src/exampredict").rglob("*.py"):
        assert not re.search(r"Users[\\/]\w|Downloads/|Documents/", f.read_text(encoding="utf-8")), f.name


@pytest.mark.parametrize("req,topics_in,topics_out", [
    ({"mode": "covered"}, {"LA.VEC", "LA.MAP", "LA.MAT", "LA.LGS"}, {"LA.DET", "LA.EIGEN"}),
    ({"mode": "full"}, {"LA.VEC", "LA.MAP", "LA.MAT", "LA.LGS", "LA.DET", "LA.EIGEN"}, set()),
    ({"mode": "covered", "exclude_topics": ["PERM"]}, {"LA.VEC"}, {"PERM"}),
    ({"mode": "units", "units": ["20", "21", "22"]}, {"LA.VEC"}, {"PERM", "LA.EIGEN"})])
def test_preflight_follows_the_selection_and_creates_nothing(math1, monkeypatch, req, topics_in, topics_out):
    from exampredict.generator.final import build

    a, store = math1
    units = ["BASICS", "NUMBER", "FUNC", "PERM", "ALG", "POLY", "LA.VEC", "LA.MAP", "LA.MAT", "LA.LGS", "LA.DET", "LA.EIGEN"]
    monkeypatch.setattr(build, "historical_profile", lambda cfg, root=None: {"shares": dict.fromkeys(units, 1 / 12)})
    s = a.resolve_scope(req)
    out = a.generation_preflight(s)
    have = {t for f in out["task_forms"] for t in f["topics"]}
    assert out["creates_exam"] is False and topics_in <= set(s["topics"]) and topics_in <= have and not topics_out & have
    assert not list(store.iterdir())


def test_cli_reports_expected_errors(capsys, tmp_path):
    import argparse

    p = argparse.ArgumentParser()
    cli.add_parser(p.add_subparsers())
    for argv in (["scope", "math1_hka", "--request", "[1]"], ["scope", "math1_hka", "--request", "{"], ["show", "nope"],
                 ["scope", "math1_hka", "--request", '{"mode": "x"}'], ["scope", "math1_hka", "--name", "../x"],
                 ["register", "math1_hka", "--file", str(tmp_path / "none.yaml")]):
        a = p.parse_args(["backend", *argv])
        assert a.fn(a) == 2 and capsys.readouterr().out.startswith("error:")
    a = p.parse_args(["backend", "scope", "math1_hka", "--request", '{"mode": "taught"}'])
    assert a.fn(a) == 0 and json.loads(capsys.readouterr().out)["units"][-1] == "19"
