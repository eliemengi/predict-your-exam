import hashlib
import zipfile

import pytest

from exampredict.ingest import safe_zip


def _zip(path, entries):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return path


def _zip_raw_name(path, raw_name_bytes: bytes, data: bytes):
    """Write an entry whose name is stored in a legacy code page (no UTF-8 flag).

    zipfile sets the UTF-8 flag for any non-ASCII name, so write an ASCII placeholder of the same
    byte length and patch the name bytes in the local header and the central directory.
    """
    placeholder = b"N" * len(raw_name_bytes)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(zipfile.ZipInfo(placeholder.decode("ascii")), data)
    blob = path.read_bytes()
    assert blob.count(placeholder) == 2
    path.write_bytes(blob.replace(placeholder, raw_name_bytes))
    return path


def test_extract_keeps_structure_and_unicode(tmp_path):
    arc = _zip(tmp_path / "a.zip", [("Mathe/Übung/kap1.pdf", b"%PDF-1.5 x")])
    out = safe_zip.extract_all(arc, tmp_path / "out")
    entry, target, digest = out[0]
    assert target == (tmp_path / "out" / "Mathe" / "Übung" / "kap1.pdf").resolve()
    assert entry.encoding == "utf-8-flag"
    assert digest == hashlib.sha256(b"%PDF-1.5 x").hexdigest()


def test_cp850_names_are_decoded(tmp_path):
    arc = _zip_raw_name(tmp_path / "b.zip", "Übung/Lösung.pdf".encode("cp850"), b"x")
    (entry,) = safe_zip.list_entries(arc)
    assert entry.name == "Übung/Lösung.pdf" and entry.encoding == "cp850"


@pytest.mark.parametrize("bad", ["../evil.pdf", "a/../../evil.pdf", "/abs.pdf", "C:/win.pdf", "a/b:stream"])
def test_unsafe_names_rejected(tmp_path, bad):
    arc = _zip(tmp_path / "c.zip", [(bad, b"x")])
    with pytest.raises(safe_zip.UnsafeArchiveError):
        safe_zip.list_entries(arc)


def test_zip_bomb_ratio_rejected(tmp_path):
    arc = _zip(tmp_path / "d.zip", [("big.bin", b"\0" * 5_000_000)])
    with pytest.raises(safe_zip.UnsafeArchiveError):
        safe_zip.list_entries(arc)


def test_never_overwrites_differing_file(tmp_path):
    arc = _zip(tmp_path / "e.zip", [("x.pdf", b"new")])
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x.pdf").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        safe_zip.extract_all(arc, tmp_path / "out")
    assert (tmp_path / "out" / "x.pdf").read_bytes() == b"old"


def test_identical_existing_file_accepted(tmp_path):
    arc = _zip(tmp_path / "f.zip", [("x.pdf", b"same")])
    safe_zip.extract_all(arc, tmp_path / "out")
    safe_zip.extract_all(arc, tmp_path / "out")  # idempotent
