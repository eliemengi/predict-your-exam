"""Exercise the actual local hooks without writing commits or contacting a remote."""
import os
import subprocess
import tempfile
from pathlib import Path


def run(ok, *args, data="", **env):
    p = subprocess.run(["git", "hook", "run", *args], input=data, text=True,
                       capture_output=True, env=os.environ | env)
    if (p.returncode == 0) != ok or (not ok and "Release policy rejected" not in p.stderr):
        raise SystemExit("Unexpected hook result. Check Git identity and hook installation.")


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "message"
    for body in ["Co-authored-by: Claude", "Co-authored-by: ChatGPT", "Generated-by: model",
                 "Assisted-by: helper", "Generated with Codex", "Generated with Claude Code",
                 "Signed-off-by: AI Assistant", "Signed-off-by: Codex"]:
        path.write_text("test\n\n" + body, encoding="utf-8")
        run(False, "commit-msg", "--", str(path))
    path.write_text("Document synthetic fixtures", encoding="utf-8")
    run(True, "commit-msg", "--", str(path))
    for role in ["AUTHOR", "COMMITTER"]:
        run(False, "commit-msg", "--", str(path), **{"GIT_" + role + "_NAME": "Claude"})
    run(True, "pre-push")
    run(False, "pre-push", GIT_COMMITTER_NAME="Codex")
print("Local hook checks passed")
