"""Child process of ``pdf_worker``: parses one untrusted PDF at a time inside fixed limits.

Runs as a plain script with ``python -I`` and imports only the standard library and PyMuPDF. It confines itself before
it reads the first byte of a document, never opens a path, and answers with JSON. Text of a document is returned as
data; nothing in a document is executed or fetched.

Frames in both directions: 8 bytes length (big endian) + content. A request is a JSON header frame and a document frame.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from typing import Any, BinaryIO

MAX_ANSWER = 64 * 1024 * 1024


def _confine_windows(memory: int) -> list[str]:
    """Job object (memory, no further processes) and low integrity (no write access to the files of the user)."""
    import ctypes
    from ctypes import wintypes as w

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    a = ctypes.WinDLL("advapi32", use_last_error=True)
    k.SetErrorMode(0x8003)                                      # a crash ends the process, no dialog

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", w.DWORD),
                    ("min_set", ctypes.c_size_t), ("max_set", ctypes.c_size_t), ("processes", w.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t),
                    ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    k.CreateJobObjectW.restype = w.HANDLE
    k.CreateJobObjectW.argtypes = [w.LPVOID, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    k.GetCurrentProcess.restype = w.HANDLE
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.CloseHandle.argtypes = [w.HANDLE]
    done = []
    job = k.CreateJobObjectW(None, None)
    limits = Extended()
    limits.basic.flags = 0x100 | 0x8 | 0x400                    # process memory, number of processes, die on exception
    limits.basic.processes, limits.process_memory = 1, memory
    if job and k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)) \
            and k.AssignProcessToJobObject(job, k.GetCurrentProcess()):
        done += ["memory", "no_child_processes"]
    if job:
        k.CloseHandle(job)                                      # the limits stay, but cannot be changed through this handle

    class Label(ctypes.Structure):
        _fields_ = [("sid", w.LPVOID), ("attributes", w.DWORD)]

    a.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)]
    a.ConvertStringSidToSidW.argtypes = [w.LPCWSTR, ctypes.POINTER(w.LPVOID)]
    a.SetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    a.GetLengthSid.argtypes = [w.LPVOID]
    token, sid = w.HANDLE(), w.LPVOID()
    if a.OpenProcessToken(k.GetCurrentProcess(), 0x88, ctypes.byref(token)):
        if a.ConvertStringSidToSidW("S-1-16-4096", ctypes.byref(sid)):
            label = Label(sid, 0x20)
            if a.SetTokenInformation(token, 25, ctypes.byref(label), ctypes.sizeof(label) + a.GetLengthSid(sid)):
                done.append("no_write_access")
        k.CloseHandle(token)
    return done


def _confine_posix(memory: int) -> list[str]:
    import resource

    done = []
    for name, value, label in (("RLIMIT_AS", memory, "memory"), ("RLIMIT_FSIZE", 0, "no_write_access"),
                               ("RLIMIT_CORE", 0, None), ("RLIMIT_NPROC", 0, "no_child_processes")):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
            if label:
                done.append(label)
        except (AttributeError, ValueError, OSError):
            continue
    return done


def confine(memory: int) -> list[str]:
    return _confine_windows(memory) if os.name == "nt" else _confine_posix(memory)


def read_frame(f: BinaryIO) -> bytes | None:
    head = f.read(8)
    if len(head) < 8:
        return None
    n = struct.unpack(">Q", head)[0]
    data = f.read(n)
    return data if len(data) == n else None


def write_frame(f: BinaryIO, data: bytes) -> None:
    f.write(struct.pack(">Q", len(data)) + data)
    f.flush()


def _spans(doc: Any, pages: int) -> list[dict[str, Any]]:
    """Per page: lines as [[colour, text], …], colours of the drawings and the number of images."""
    out = []
    for i in range(min(pages, len(doc))):
        page = doc[i]
        blocks = page.get_text("dict", sort=True)["blocks"]
        out.append({"lines": [[[s["color"], s["text"]] for s in ln["spans"]] for b in blocks if b["type"] == 0 for ln in b["lines"]],
                    "drawings": [d.get("color") if d.get("color") is not None else d.get("fill") for d in page.get_drawings()],
                    "images": sum(b["type"] == 1 for b in blocks)})
    return out


def handle(pymupdf: Any, request: dict[str, Any], blob: bytes) -> dict[str, Any]:
    try:
        doc = pymupdf.open(stream=blob, filetype="pdf")
    except Exception as e:
        return {"error": "unreadable", "detail": type(e).__name__}
    try:
        if doc.needs_pass:
            return {"error": "encrypted"}
        n = len(doc)
        if not 0 < n <= request["max_pages"]:
            return {"error": "pages", "detail": n}
        op, first = request["op"], int(request.get("pages") or 0)
        if op == "pages":
            return {"pages": n}
        if op == "text":
            return {"pages": n, "text": [doc[i].get_text() for i in range(min(first, n))]}
        if op == "spans":
            return {"pages": n, "content": _spans(doc, first)}
        return {"error": "unknown operation"}
    except MemoryError:
        raise
    except Exception as e:
        return {"error": "unreadable", "detail": type(e).__name__}
    finally:
        doc.close()


def main() -> int:
    source = os.fdopen(os.dup(0), "rb")
    answers = os.fdopen(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDWR)                       # messages of the parser never mix with the answers
    os.dup2(null, 0)
    os.dup2(null, 1)
    import pymupdf

    done = confine(int(sys.argv[1]))
    write_frame(answers, json.dumps({"ready": True, "limits": done, "pymupdf": pymupdf.VersionBind}).encode("ascii"))
    while (head := read_frame(source)) is not None and (blob := read_frame(source)) is not None:
        answer = json.dumps(handle(pymupdf, json.loads(head), blob)).encode("ascii")
        if len(answer) > MAX_ANSWER:
            answer = json.dumps({"error": "answer too large"}).encode("ascii")
        write_frame(answers, answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
