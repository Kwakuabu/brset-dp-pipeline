#!/usr/bin/env python3
"""Pre-commit / CI guard: aborts if a staged (or, in CI, tracked) file
looks like patient data, a database, a key, or a credential.

Defense-in-depth alongside .gitignore (docs/governance/
data_access_and_ethics.md Sec 6): .gitignore stops untracked files
from being staged in the first place; this catches the case where a
file was explicitly `git add -f`'d despite being ignored, and also
runs standalone in CI against the full tracked file list.
"""
import re
import subprocess
import sys

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"^data/"),
    re.compile(r"^databases/"),
    re.compile(r"^backups/"),
    re.compile(r"\.(db|sqlite|sqlite3)(-wal|-shm)?$", re.IGNORECASE),
    re.compile(r"\.(key|pem|p12|pfx)$", re.IGNORECASE),
]

# High-signal credential/secret patterns -- intentionally conservative
# (few, high-precision patterns) to avoid false positives on this
# codebase's own security/encryption module names.
CONTENT_PATTERNS = [
    re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----"),
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key ID shape
]


def get_target_files(mode: str) -> list[str]:
    if mode == "staged":
        out = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
            capture_output=True,
            text=True,
            check=True,
        )
    else:  # "tracked" -- for standalone CI runs
        out = subprocess.run(
            ["git", "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        )
    return [line for line in out.stdout.splitlines() if line]


def check_path(path: str) -> str | None:
    for pattern in FORBIDDEN_PATH_PATTERNS:
        if pattern.search(path):
            return f"path matches forbidden pattern {pattern.pattern!r}"
    return None


def check_content(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            content = f.read(1_000_000)  # cap read size
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        return None
    try:
        text = content.decode("utf-8", errors="ignore")
    except Exception:
        return None
    for pattern in CONTENT_PATTERNS:
        if pattern.search(text):
            return f"content matches forbidden pattern {pattern.pattern!r}"
    return None


def main() -> int:
    mode = "staged" if len(sys.argv) < 2 else sys.argv[1]
    files = get_target_files(mode)
    violations = []
    for path in files:
        reason = check_path(path)
        if reason is None:
            reason = check_content(path)
        if reason is not None:
            violations.append((path, reason))

    if violations:
        print("BLOCKED: forbidden file(s) detected:", file=sys.stderr)
        for path, reason in violations:
            print(f"  {path}: {reason}", file=sys.stderr)
        return 1

    print(f"OK: checked {len(files)} file(s), no data/secret violations found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
