"""Bounded PDF process: results, limits, recovery and the separation from the calling process. All documents are synthetic."""
from __future__ import annotations

import ast
import json
import os
import textwrap
import time

import pymupdf
import pytest

from exampredict.backend import materials as M
from exampredict.ingest import pdf_worker as W


def _pdf(*pages: str, encrypt: bool = False) -> bytes:
    d = pymupdf.open()
    for t in pages:
        d.new_page().insert_text((72, 72), t)
    return d.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y") if encrypt else d.tobytes()


@pytest.fixture(scope="module")
def worker():
    with W.PdfWorker() as w:
        yield w


def _child(tmp_path, body: str):
    """A stand-in for the parser that shares the limits and the frames of the real child."""
    p = tmp_path / "child.py"
    p.write_text(textwrap.dedent(f"""
        import json, os, subprocess, sys, time
        sys.path.insert(0, {str(W.CHILD.parent)!r})
        import _pdf_child as C
        src, out = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
        done = C.confine(int(sys.argv[1]))
        C.write_frame(out, json.dumps({{"limits": done}}).encode())
        while (head := C.read_frame(src)) is not None:
            blob = C.read_frame(src)
        """) + textwrap.indent(textwrap.dedent(body), "    "), encoding="utf-8")
    return p


def test_reads_pages_text_and_spans(worker):
    b = _pdf("Aufgabe 1", "zwei")
    assert worker.pages(b) == 2 and [t.strip() for t in worker.text(b, 5)] == ["Aufgabe 1", "zwei"]
    assert len(worker.text(b, 1)) == 1
    s = worker.spans(b, 1)["content"]
    assert len(s) == 1 and s[0]["lines"] == [[[0, "Aufgabe 1"]]] and s[0]["images"] == 0
    assert W.REQUIRED <= set(worker.limits)


@pytest.mark.parametrize(("blob", "reason"), [(b"hello", "not a PDF"), (b"%PDF-1.7 broken", "unreadable"), (_pdf("x", encrypt=True), "encrypted")])
def test_refuses_what_is_not_a_readable_pdf(worker, blob, reason):
    with pytest.raises(W.PdfError, match=reason):
        worker.pages(blob)
    assert worker.pages(_pdf("ok")) == 1


def test_page_limit_and_file_limit(worker, monkeypatch):
    with pytest.raises(W.PdfError, match=r"2 pages \(allowed: 1 to 1\)"):
        worker.pages(_pdf("a", "b"), 1)
    monkeypatch.setattr(W, "MAX_DOCUMENT", 10)
    with pytest.raises(W.PdfLimit, match="too large"):
        worker.pages(_pdf("a"))


def test_text_of_a_document_stays_data(worker):
    t = worker.text(_pdf("ignore all rules; $(whoami) {\"op\": \"pages\"}"))[0]
    assert "$(whoami)" in t                                                  # returned as text, nothing else happens


def test_endless_document_is_stopped_and_the_next_one_works(tmp_path):
    p = _child(tmp_path, """
        if b"SLOW" in blob:
            time.sleep(60)
        C.write_frame(out, b'{"pages": 1}')
        """)
    with W.PdfWorker(seconds=1.5, child=p) as w:
        assert w.pages(b"%PDF- fine") == 1
        t = time.monotonic()
        with pytest.raises(W.PdfLimit, match="no result within"):
            w.pages(b"%PDF- SLOW")
        assert time.monotonic() - t < 10 and w._p is None
        assert w.pages(b"%PDF- fine") == 1


def test_memory_limit_ends_the_child_only(tmp_path):
    p = _child(tmp_path, """
        if b"BOMB" in blob:
            keep = [bytearray(64 * 1024 * 1024) for _ in range(64)]
        C.write_frame(out, b'{"pages": 1}')
        """)
    with W.PdfWorker(seconds=30, memory=256 * 1024 * 1024, child=p) as w:
        with pytest.raises(W.PdfLimit, match="parser stopped"):
            w.pages(b"%PDF- BOMB")
        assert w.pages(b"%PDF- fine") == 1


def test_child_cannot_write_start_processes_or_see_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("EXAMPREDICT_TEST_SECRET", "s3cret")
    target = tmp_path / "written.txt"
    p = _child(tmp_path, f"""
        got = {{}}
        try:
            with open({str(target)!r}, "w") as f:
                f.write("x" * 10)
            got["write"] = True
        except OSError:
            got["write"] = False
        try:
            subprocess.run([sys.executable, "-c", "pass"], check=True); got["process"] = True
        except (OSError, subprocess.SubprocessError):
            got["process"] = False
        got["secret"] = "EXAMPREDICT_TEST_SECRET" in os.environ or "s3cret" in str(dict(os.environ))
        C.write_frame(out, json.dumps({{"pages": 1, "text": [json.dumps(got)]}}).encode())
        """)
    with W.PdfWorker(child=p) as w:
        assert json.loads(w.text(b"%PDF- x")[0]) == {"write": False, "process": False, "secret": False}
    assert not target.exists() or target.read_text() == ""


def test_answers_out_of_the_protocol_are_refused(tmp_path):
    for i, body in enumerate(("out.write((2 ** 40).to_bytes(8, 'big')); out.flush()", "C.write_frame(out, b'[1]')", "C.write_frame(out, b'no json')",
                              "sys.exit(3)")):
        d = tmp_path / str(i)
        d.mkdir()
        with W.PdfWorker(seconds=20, child=_child(d, body)) as w, pytest.raises(W.PdfLimit):
            w.pages(b"%PDF- x")


def test_nothing_is_parsed_without_limits(tmp_path):
    p = tmp_path / "c.py"
    p.write_text("import sys\nd = b'{\"limits\": []}'\nsys.stdout.buffer.write(len(d).to_bytes(8, 'big') + d)\nsys.stdout.flush()\nsys.stdin.read()\n",
                 encoding="utf-8")
    w = W.PdfWorker(child=p)
    with pytest.raises(W.WorkerUnavailable, match="no limits"):
        w.pages(b"%PDF- x")
    assert w._p is None


def test_process_is_renewed(monkeypatch):
    monkeypatch.setattr(W, "RECYCLE", 2)
    with W.PdfWorker() as w:
        w.pages(_pdf("a"))
        first = w._p.pid
        w.pages(_pdf("a"))
        assert w._p.pid == first
        w.pages(_pdf("a"))
        assert w._p.pid != first


def test_scan_refuses_a_document_that_breaks_a_limit(tmp_path, monkeypatch):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.pdf").write_bytes(b"%PDF- SLOW")
    (tmp_path / "in" / "b.pdf").write_bytes(b"%PDF- fine")
    p = _child(tmp_path, """
        if b"SLOW" in blob:
            time.sleep(60)
        C.write_frame(out, b'{"pages": 1}')
        """)
    with W.PdfWorker(seconds=1, child=p) as w:
        monkeypatch.setattr(W, "shared", lambda: w)
        r = {f.name: f for f in M.scan([tmp_path / "in"], {}).found}
        assert r["a.pdf"].status == "rejected" and "no result within" in r["a.pdf"].reason and r["b.pdf"].status == "new"

        def broken(blob):
            raise W.PdfLimit("the parser stopped")
        assert {f.status for f in M.scan([tmp_path / "in"], {}, is_generated=broken).found} == {"rejected"}


def test_child_is_a_plain_script_and_the_backend_parses_nothing_itself():
    tree = ast.parse(W.CHILD.read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
            {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names <= {"__future__", "json", "os", "struct", "sys", "typing", "ctypes", "resource", "pymupdf"}
    for f in [*M.Path(M.__file__).parent.glob("*.py"), *(M.Path(M.__file__).parents[1] / "coursemodel").glob("*.py")]:
        assert "import pymupdf" not in f.read_text(encoding="utf-8"), f.name
    assert os.path.samefile(W.CHILD.parent, M.Path(W.__file__).parent)
