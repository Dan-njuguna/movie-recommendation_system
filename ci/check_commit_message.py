"""Commit messages are one conventional line and nothing more.

Usage:
  python3 ci/check_commit_message.py FILE          # the commit-msg hook
  python3 ci/check_commit_message.py --range A..B  # every non-merge commit in a range (CI)
"""

import re
import subprocess
import sys

TYPES = "feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert"
PATTERN = re.compile(rf"^(?:{TYPES})(?:\([a-z0-9._/-]+\))?!?: \S.*$")
MAX_LENGTH = 100
FORBIDDEN = re.compile(r"co-authored-by|\bclaude\b|\banthropic\b|generated with", re.IGNORECASE)


def problems(message: str) -> list[str]:
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    while lines and not lines[-1].strip():
        lines.pop()
    found = []
    if len(lines) != 1:
        found.append(f"must be exactly one line (found {len(lines)})")
    subject = lines[0] if lines else ""
    if not PATTERN.match(subject):
        found.append(f"must read 'type(scope)?: summary' with type one of {TYPES.replace('|', ', ')}")
    if len(subject) > MAX_LENGTH:
        found.append(f"must be at most {MAX_LENGTH} characters (found {len(subject)})")
    if FORBIDDEN.search(message):
        found.append("must not carry co-author or tool attribution")
    return found


def main(argv: list[str]) -> int:
    if argv[:1] == ["--range"] and len(argv) == 2:
        shas = subprocess.run(["git", "rev-list", "--no-merges", argv[1]], check=True,
                              capture_output=True, text=True).stdout.split()
        messages = {sha[:7]: subprocess.run(["git", "log", "-1", "--format=%B", sha], check=True,
                                            capture_output=True, text=True).stdout for sha in shas}
    elif len(argv) == 1:
        messages = {"this commit": open(argv[0], encoding="utf-8").read()}
    else:
        print(__doc__)
        return 2

    failed = False
    for name, message in messages.items():
        for problem in problems(message):
            failed = True
            print(f"{name}: commit message {problem}: {message.strip().splitlines()[0] if message.strip() else ''!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
