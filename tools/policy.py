"""Check raw identities, commit messages and all outgoing ancestry."""
import re
import subprocess
import sys
import unicodedata
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf-8").rstrip("\n")


def check(ok):
    if not ok:
        raise SystemExit("Release policy rejected identity, message or reference.")


def compact(text):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).casefold())


def message(body):
    check(not re.search(r"coauthoredby|generatedby|assistedby|generatedwith|"
                        r"signedoffby.*(?:bot|claude|gpt|openai|codex|copilot|anthropic|gemini|assistant)",
                        compact(body)))
    check(not re.search(r"(?im)^\s*signed.off.by\s*:.*\bai\b", body))


def identity(name, mail, trusted):
    check(bool(name and mail and "@" in mail))
    check(not re.search(r"claude|codex|chatgpt|openai|anthropic|copilot|gemini|assistant|"
                        r"\bbot\b|\bai\b|noreply.*bot", (name + " " + mail).casefold()))
    if trusted:
        check((name, mail) == trusted)


def history(rev, trusted):
    for sha in git("rev-list", rev).splitlines():
        a, b, c, d, body = git("show", "-s", "--format=%an%x00%ae%x00%cn%x00%ce%x00%B", sha).split("\0", 4)
        identity(a, b, trusted)
        identity(c, d, trusted)
        message(body)


def main(mode):
    if mode == "ci":
        history("--all", None)
        return
    trusted = tuple(git("config", "--local", "--get", "pye." + k) for k in ("name", "email"))
    for role in ("AUTHOR", "COMMITTER"):
        raw = git("var", "GIT_" + role + "_IDENT")
        match = re.fullmatch(r"(.+) <([^<>]+)> \d+ [+-]\d{4}", raw)
        check(match)
        identity(*match.groups(), trusted)
    if mode == "message":
        message(Path(sys.argv[2]).read_text(encoding="utf-8"))
    elif mode == "push":
        for line in sys.stdin:
            _, sha, _, _ = line.split()
            if int(sha, 16):
                check(git("cat-file", "-t", sha) == "commit")
                history(sha, trusted)
    else:
        check(False)


if __name__ == "__main__":
    main(sys.argv[1])
