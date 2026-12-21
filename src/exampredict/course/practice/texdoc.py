"""Generic LaTeX documents and a sandboxed Tectonic runner for practice material (PYE P2).

A small, generic equivalent of the Math1 renderer (which the course engine must not import): escaping, a
forbidden-control-sequence scan of the document body, Tectonic in ``--untrusted --only-cached`` mode inside a
temporary directory with a reduced environment and a timeout, missing-glyph and overflow rejection from the
log, and never-overwrite output. Document texts come from capability families and course data only.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

_ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}",
        "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}", "<": r"\textless{}", ">": r"\textgreater{}",
        '"': r"\textquotedbl{}"}          # '"' is a babel-ngerman shorthand ("S -> SS)
FORBIDDEN = re.compile(r"\\(input|include|write|openout|openin|immediate|read|catcode|def|edef|gdef|xdef|let|"
                       r"csname|special|directlua|usepackage|RequirePackage|documentclass|newcommand|"
                       r"renewcommand|includegraphics|url|href|jobname|endinput|scantokens|pdfobj|pdfliteral|"
                       r"openin|typeout|message)(?![A-Za-z])")
MAX_OVERFULL_PT = 3.0

PREAMBLE = r"""\documentclass[a4paper,11pt]{article}
\usepackage{fontspec}
\usepackage[ngerman]{babel}
\usepackage{amsmath,amssymb,mathtools}
\usepackage[a4paper,left=2.2cm,right=2.2cm,top=2.3cm,bottom=2.4cm]{geometry}
\usepackage{fancyhdr,lastpage,booktabs,array,tabularx,enumitem,xcolor,needspace}
\usepackage{tikz}
\usetikzlibrary{automata,positioning,arrows.meta,calc,shapes.geometric}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.3pt}
\lhead{\small «HEAD»}
\rhead{\small «RHEAD»}
\cfoot{\small Seite \thepage\ von \pageref{LastPage}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\emergencystretch}{3em}
\setlist{itemsep=2pt,topsep=3pt}
"""


class RenderError(RuntimeError):
    pass


def esc(s: Any) -> str:
    return "".join(_ESC.get(ch, ch) for ch in str(s))


def fill(template: str, **kw: str) -> str:
    for k, v in kw.items():
        template = template.replace(f"«{k}»", v)
    return template


def safety_problems(tex: str) -> list[str]:
    body = tex.split(r"\begin{document}", 1)[-1]
    return [f"forbidden control sequence \\{m.group(1)}" for m in FORBIDDEN.finditer(body)]


def find_tectonic() -> Path | None:
    cands = [os.environ.get("EXAMPREDICT_TECTONIC"),
             str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "tectonic" / "tectonic.exe")
             if os.environ.get("LOCALAPPDATA") else None, shutil.which("tectonic")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tectonic_version(exe: Path) -> str:
    out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30, check=False,
                         stdin=subprocess.DEVNULL)
    return out.stdout.strip()


def compile_pdf(tex: str, exe: Path, timeout: int = 240, source_date_epoch: int | None = None) -> tuple[bytes, dict]:
    probs = safety_problems(tex)
    if probs:
        raise RenderError("unsafe LaTeX rejected: " + "; ".join(sorted(set(probs))))
    env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LOCALAPPDATA",
                                                                  "APPDATA", "USERPROFILE", "HOME", "XDG_CACHE_HOME")}
    env["TECTONIC_UNTRUSTED_MODE"] = "1"
    if source_date_epoch is not None:
        env["SOURCE_DATE_EPOCH"] = str(int(source_date_epoch))
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="pye-tex-") as d:
        src = Path(d) / "main.tex"
        src.write_text(tex, encoding="utf-8")
        cmd = [str(exe), "--untrusted", "--only-cached", "--chatter", "minimal", "--keep-logs", "--outdir", d,
               str(src)]
        try:
            res = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout, check=False,
                                 stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            raise RenderError(f"tectonic timed out after {timeout}s") from e
        pdf = Path(d) / "main.pdf"
        log = Path(d) / "main.log"
        text = log.read_text("utf-8", errors="replace") if log.is_file() else ""
        if res.returncode != 0 or not pdf.is_file():
            tail = (res.stderr or res.stdout or "")[-2000:]
            raise RenderError(f"tectonic failed (exit {res.returncode}): {tail}")
        missing = sorted(set(re.findall(r"Missing character: There is no (.+?) in font", text)))
        if missing:
            raise RenderError(f"missing glyphs {missing}; output rejected")
        overfull = [float(x) for x in re.findall(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide", text)]
        if overfull and max(overfull) > MAX_OVERFULL_PT:
            raise RenderError(f"content overflow: overfull box {max(overfull):.1f}pt")
        overfull_v = re.findall(r"Overfull \\vbox \((\d+(?:\.\d+)?)pt too high", text)
        data = pdf.read_bytes()
    return data, {"engine": "tectonic", "seconds": round(time.monotonic() - t0, 2), "tex_sha256": _sha(tex.encode()),
                  "pdf_sha256": _sha(data), "untrusted": True, "only_cached": True,
                  "overfull_hbox_pt": overfull, "overfull_vbox": [float(x) for x in overfull_v]}


def write_new(path: Path, data: bytes) -> None:
    """Never overwrite: exclusive create."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:
        fh.write(data)


WARM_DOCUMENT = r"""\documentclass[a4paper,11pt]{article}
\usepackage{fontspec}
\usepackage[ngerman]{babel}
\usepackage{amsmath,amssymb,mathtools}
\usepackage[a4paper,left=2cm,right=2cm,top=2cm,bottom=2.2cm]{geometry}
\usepackage{fancyhdr,lastpage,booktabs,array,tabularx,enumitem,xcolor,multirow,needspace}
\usepackage{tikz}
\usetikzlibrary{automata,positioning,arrows.meta,calc,quotes,bending,shapes.geometric}
\begin{document}
Synthetic warm-up: $\delta(z_0,a)=z_1$, $\varepsilon$, $\emptyset$, $\Sigma^\ast$.
\begin{tikzpicture}[shorten >=1pt,node distance=2cm,on grid,auto,>={Stealth[round]}]
\node[state,initial,initial text=] (q0) {$z_0$};
\node[state,accepting,right=of q0] (q1) {$z_1$};
\path[->] (q0) edge node {0} (q1) (q1) edge[loop above] node {1} ();
\end{tikzpicture}
\end{document}
"""
"""Synthetic, content-free document used once (online) to populate Tectonic's cache with TikZ; the only network
step, authorised for P2. It contains no course material."""
