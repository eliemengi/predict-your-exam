"""Phase 6.1 reproducibility fixes: stable first observation of documents across re-ingests,
content-addressed archive of interim files, provenance-only snapshot differences."""
import datetime as dt
import json

import pandas as pd
import pytest

from exampredict.annotation_store import ArchiveError, archive_interim, interim_archive_dir, resolve
from exampredict.config import Settings
from exampredict.ingest.inventory import ManifestEntry, read_manifest, write_manifest


def entry(tmp_path, sha, name="doc.pdf"):
    f = tmp_path / name
    f.write_bytes(b"%PDF-1.4 synthetic")
    return ManifestEntry(doc_key=f"root:{name}", sha256=sha, size_bytes=18, source_path=name, source_container=None,
                         container_sha256=None, local_path=str(f), name_encoding=None, page_count=1, pdf_metadata={},
                         security_scan={}, doc_type="slides", classification_confidence=1.0,
                         classification_evidence="test", version_label=None, title=None)


def test_first_observation_is_carried_forward_across_reingest(tmp_path):
    path = tmp_path / "manifest.json"
    write_manifest([entry(tmp_path, "a" * 64)], path)
    first = json.loads(path.read_text("utf-8"))["entries"][0]["first_observed_at"]
    assert dt.datetime.fromisoformat(first) <= dt.datetime.now(dt.timezone.utc)
    # simulate an older observation recorded earlier, then re-ingest: it must not move forward
    raw = json.loads(path.read_text("utf-8"))
    raw["entries"][0]["first_observed_at"] = "2026-01-01T00:00:00+00:00"
    path.write_text(json.dumps(raw), "utf-8")
    write_manifest([entry(tmp_path, "a" * 64), entry(tmp_path, "b" * 64, "new.pdf")], path)
    got = {e.sha256[0]: e.first_observed_at for e in read_manifest(path)}
    assert got["a"] == "2026-01-01T00:00:00+00:00"
    assert dt.datetime.fromisoformat(got["b"]) > dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc)


def test_legacy_manifest_generation_time_bounds_first_observation(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"generated_at": "2025-05-05T00:00:00+00:00", "n_entries": 1,
                                "entries": [{"sha256": "a" * 64}]}), "utf-8")
    write_manifest([entry(tmp_path, "a" * 64)], path)
    assert read_manifest(path)[0].first_observed_at == "2025-05-05T00:00:00+00:00"


def test_interim_files_are_archived_and_resolved_by_hash(tmp_path):
    settings = Settings(tmp_path, tmp_path / "data", "h", 1, "x", "x", None)
    seg = settings.interim_dir / "segments.json"
    seg.parent.mkdir(parents=True)
    seg.write_text('{"generated_at": "t1"}', "utf-8")
    sha = archive_interim(settings, seg)
    assert (interim_archive_dir(settings) / f"{sha}.json").exists()
    seg.write_text('{"generated_at": "t2"}', "utf-8")                  # re-ingest overwrites
    old = resolve(settings, seg, sha, interim_archive_dir(settings))
    assert old.read_text("utf-8") == '{"generated_at": "t1"}'
    with pytest.raises(ArchiveError):
        resolve(settings, seg, "f" * 64, interim_archive_dir(settings))


def test_values_identical_except_provenance(tmp_path):
    from exampredict.features.dataset import _canonical_csv
    from exampredict.features.run import _values_identical_except

    rows = pd.DataFrame({"exam_id": ["E1", "E2"], "x": [0.1, float("nan")], "source_snapshot_id": ["s1", "s1"]})
    stored = tmp_path / "rows.csv"
    stored.write_bytes(_canonical_csv(rows))
    assert _values_identical_except(stored, rows.assign(source_snapshot_id="s2"), {"source_snapshot_id"})
    assert not _values_identical_except(stored, rows.assign(x=[0.2, float("nan")]), {"source_snapshot_id"})
