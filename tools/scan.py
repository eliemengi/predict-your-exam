"""Inspect the index without printing matched values. Run after staging."""
import re
import subprocess


allowed = re.compile(
    r"src/exampredict/[\w/]+\.py|tests/(?:unit/[\w/]+|integration/(?:__init__|test_demo|test_db)|conftest|__init__)\.py"
    r"|migrations/(?:[\w/]+\.py|script\.py\.mako)|config/[@\w/]+\.yaml|tools/\w+\.py"
    r"|\.githooks/(?:commit-msg|pre-push)|\.github/workflows/ci\.yml|(?:README|CONTRIBUTING|SECURITY)\.md"
    r"|\.env\.example|\.gitignore|\.gitattributes|docker-compose\.yml|pyproject\.toml|alembic\.ini|LICENSE"
)
rules = {
    "local path": r"(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]|/(?:home|Users)/[\w.-]+/)",
    "credentials": r"(?i)(?<![\w])(?:password|api[_-]?key|access[_-]?token|client[_-]?secret)\s*[:=]\s*(?!self\.|os\.getenv)['" + '"' + r"]?[\w/+.-]{8,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "provider token": r"(?:AKIA[A-Z0-9]{16}|gh[pousr]_[\w]{25,}|github_pat_[\w]{30,}|sk-[\w-]{25,}|xox[baprs]-[\w-]{20,})",
    "credential URL": r"://[^\s/:]+:[^\s/@]+@",
    "email": r"(?i)[\w.+-]+@(?!(?:[0-9a-f]{8}\.yaml|example\.org)\b)[\w.-]+\.[a-z]{2,}",
    "workspace": r"\bcrs_(?!000000000000|0123456789ab)[a-f0-9]{12}\b|(?i:\.claude[/]sessions|\.codex[/]attachments)",
}
bad = set()
entries = subprocess.check_output(["git", "ls-files", "-s", "-z"]).decode().split("\0")[:-1]
for entry in entries:
    meta, path = entry.split("\t", 1)
    mode, sha, stage = meta.split()
    if not allowed.fullmatch(path) or mode not in ("100644", "100755") or stage != "0":
        bad.add((path, "outside release policy"))
    body = subprocess.check_output(["git", "cat-file", "blob", sha]).decode("utf-8")
    if "\0" in body:
        bad.add((path, "binary"))
    for label, pattern in rules.items():
        if re.search(pattern, body):
            bad.add((path, label))
for item in sorted(bad):
    print(*item)
print(f"Checked {len(entries)} staged paths, {len(bad)} findings")
raise SystemExit(int(bool(bad) or not entries))
