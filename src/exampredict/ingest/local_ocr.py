"""Optional local OCR for printed scans (Windows.Media.Ocr, part of Windows; offline, no download, no API).

Output is a **draft**: it is never used as exam text on its own. Formulas, matrices and point expressions are read
unreliably, so a page needs an assisted or human visual reading before it enters a
corpus. Handwriting is out of scope."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_PAGES = 60
DPI = 220
_SCRIPT = r"""
param([string]$Dir, [string]$Lang)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
  $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Op($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); $t.Result }
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($Lang))
if ($null -eq $engine) { throw "no local OCR language pack for $Lang" }
$out = @()
foreach ($f in Get-ChildItem -LiteralPath $Dir -Filter 'p*.png' | Sort-Object Name) {
  $file = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
  $stream = Wait-Op ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
  $dec = Wait-Op ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $bmp = Wait-Op ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $res = Wait-Op ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
  $out += ,(($res.Lines | ForEach-Object { $_.Text }) -join "`n")
  $stream.Dispose()
}
ConvertTo-Json -InputObject @($out) -Compress
"""


class OcrUnavailable(RuntimeError):
    pass


def ocr_pdf(blob: bytes, language: str = "de-DE", timeout: int = 120) -> list[str]:
    """Draft text per page. Raises ``OcrUnavailable`` instead of returning empty text silently."""
    from exampredict.extract.pdf_text import open_pdf

    exe = shutil.which("powershell")                  # Windows PowerShell 5.1 has the WinRT projection
    if sys.platform != "win32" or exe is None:
        raise OcrUnavailable("the local OCR engine exists only on Windows")
    import pymupdf

    doc = open_pdf(data=blob)
    try:
        if len(doc) > MAX_PAGES:
            raise ValueError(f"{len(doc)} pages exceed the OCR limit of {MAX_PAGES}")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            for i in range(len(doc)):
                r = doc[i].rect
                z = min(DPI / 72, 2500 / max(r.width, r.height, 1))
                doc[i].get_pixmap(matrix=pymupdf.Matrix(z, z)).save(str(d / f"p{i:04d}.png"))
            script = d / "ocr.ps1"
            script.write_text(_SCRIPT, encoding="utf-8-sig")
            res = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                                  str(script), "-Dir", str(d), "-Lang", language],
                                 capture_output=True, timeout=timeout, check=False)
    finally:
        doc.close()
    if res.returncode != 0:
        raise OcrUnavailable(res.stderr.decode("utf-8", "replace").strip()[:300])
    pages = json.loads(res.stdout.decode("utf-8", "replace"))
    return [pages] if isinstance(pages, str) else list(pages)
