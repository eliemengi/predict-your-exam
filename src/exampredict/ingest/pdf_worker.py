"""Bounded parsing of untrusted PDF files in a separate process.

A PDF parser is a large native library. A malicious or broken file can crash it, let it run forever or make it use all
memory. Here the parser runs in a child process (``_pdf_child.py``) with a time limit per document and a memory limit,
without the right to start processes, without write access to the user's files, and without the environment of the
caller (which holds the database password). A document that breaks a limit is refused; the next one gets a new process.

What this does not do: the child can still read files of the user and use the network if the parser itself is taken
over. It bounds damage by broken or hostile files; it is not a complete sandbox.
"""
from __future__ import annotations

import atexit
import json
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

CHILD = Path(__file__).with_name("_pdf_child.py")
MEMORY = 1536 * 1024 * 1024
SECONDS = 60.0
START_SECONDS = 60.0
MAX_PAGES = 3_000
MAX_DOCUMENT = 300 * 1024 * 1024
MAX_ANSWER = 64 * 1024 * 1024
RECYCLE = 250                                                   # documents per process
REQUIRED = {"memory", "no_child_processes", "no_write_access"}


class PdfError(ValueError):
    """The document is refused. ``reason`` is short and holds no text of the document."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class PdfLimit(PdfError):
    """The document broke a limit or stopped the parser."""


class WorkerUnavailable(RuntimeError):
    """The process cannot be started with its limits. Nothing is parsed in this case."""


def _environment() -> dict[str, str]:
    keep = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "LANG", "LC_ALL")
    return {k: os.environ[k] for k in keep if k in os.environ}


class PdfWorker:
    def __init__(self, *, seconds: float = SECONDS, memory: int = MEMORY, child: Path = CHILD) -> None:
        self.seconds, self.memory, self.child = seconds, memory, child
        self.limits: list[str] = []
        self._p: subprocess.Popen[bytes] | None = None
        self._n = 0
        self._lock = threading.Lock()

    # process ------------------------------------------------------------------------------
    def _start(self) -> subprocess.Popen[bytes]:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(self.child), str(self.memory)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_environment(), cwd=sys.prefix,
                                 creationflags=flags, close_fds=True)
        except OSError as e:
            raise WorkerUnavailable(f"the PDF process cannot be started ({type(e).__name__})") from e
        self._p, self._n = p, 0
        hello = self._timed(START_SECONDS, lambda: self._read(p))
        self.limits = list((hello or {}).get("limits", []))
        if not hello or not REQUIRED <= set(self.limits):
            self._stop()
            raise WorkerUnavailable("the PDF process has no limits on this system: "
                                    + (", ".join(sorted(REQUIRED - set(self.limits))) or "no answer"))
        return p

    def _stop(self) -> None:
        p, self._p = self._p, None
        if p is None:
            return
        for f in (p.stdin, p.stdout):
            try:
                f.close()                                       # type: ignore[union-attr]
            except OSError:
                pass
        if p.poll() is None:
            try:
                p.wait(0.5)                                     # it ends by itself when its input is closed
            except subprocess.TimeoutExpired:
                p.kill()
        p.wait()

    def close(self) -> None:
        with self._lock:
            self._stop()

    def __enter__(self) -> PdfWorker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # frames -------------------------------------------------------------------------------
    def _timed(self, seconds: float, call: Any) -> Any:
        """Runs ``call``; after ``seconds`` the process is killed, which ends a blocked read or write."""
        p = self._p
        assert p is not None
        self._late = False

        def kill() -> None:
            self._late = True
            p.kill()

        timer = threading.Timer(seconds, kill)
        timer.daemon = True
        timer.start()
        try:
            return call()
        except (OSError, ValueError):
            return None
        finally:
            timer.cancel()

    @staticmethod
    def _read(p: subprocess.Popen[bytes]) -> dict[str, Any] | None:
        head = p.stdout.read(8)                                 # type: ignore[union-attr]
        if len(head) < 8:
            return None
        n = struct.unpack(">Q", head)[0]
        if n > MAX_ANSWER:
            return None
        data = p.stdout.read(n)                                 # type: ignore[union-attr]
        out = json.loads(data) if len(data) == n else None
        return out if isinstance(out, dict) else None

    def _ask(self, blob: bytes, **request: Any) -> dict[str, Any]:
        if not blob[:1024].lstrip().startswith(b"%PDF-"):
            raise PdfError("content is not a PDF")
        if len(blob) > MAX_DOCUMENT:
            raise PdfLimit("file too large")
        with self._lock:
            if self._p is not None and (self._n >= RECYCLE or self._p.poll() is not None):
                self._stop()
            p = self._p or self._start()
            self._n += 1
            request = {"max_pages": MAX_PAGES} | request
            head = json.dumps(request).encode("ascii")

            def exchange() -> dict[str, Any] | None:
                for part in (head, blob):
                    p.stdin.write(struct.pack(">Q", len(part)))  # type: ignore[union-attr]
                    p.stdin.write(part)                          # type: ignore[union-attr]
                p.stdin.flush()                                  # type: ignore[union-attr]
                return self._read(p)

            out = self._timed(self.seconds, exchange)
            if out is None:
                late = self._late
                self._stop()
                raise PdfLimit(f"no result within {self.seconds:g} s" if late else "the parser stopped (memory limit or damaged file)")
        if (e := out.get("error")) == "encrypted":
            raise PdfError("encrypted PDF")
        if e == "pages":
            raise PdfError(f"{out['detail']} pages (allowed: 1 to {request['max_pages']})")
        if e == "unreadable":
            raise PdfError(f"unreadable PDF ({str(out.get('detail'))[:40]})")
        if e:
            raise PdfLimit(str(e)[:60])
        return out

    # operations ---------------------------------------------------------------------------
    def pages(self, blob: bytes, most: int = MAX_PAGES) -> int:
        return int(self._ask(blob, op="pages", max_pages=most)["pages"])

    def text(self, blob: bytes, pages: int = 2) -> list[str]:
        return [str(t) for t in self._ask(blob, op="text", pages=pages)["text"]]

    def spans(self, blob: bytes, pages: int = 60) -> dict[str, Any]:
        return self._ask(blob, op="spans", pages=pages)


_shared: PdfWorker | None = None


def shared() -> PdfWorker:
    """One process for the whole program, started when the first document is read."""
    global _shared
    if _shared is None:
        _shared = PdfWorker()
        atexit.register(_shared.close)
    return _shared
