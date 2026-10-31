"""Fail if tracked files contain any term from private/denylist.txt."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DENYLIST = REPO_ROOT / "private" / "denylist.txt"


def main() -> int:
    if not DENYLIST.is_file():
        print("check_public_safe: private/denylist.txt not found, nothing checked")
        return 0

    terms = [
        line.strip().lower()
        for line in DENYLIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    # Includes untracked files, so this also works before they are staged.
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    failures = 0
    for name in filter(None, listing.stdout.split("\0")):
        path = REPO_ROOT / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for number, line in enumerate(text.splitlines(), start=1):
            if any(term in line for term in terms):
                print(f"{name}:{number}: contains a denylisted term")
                failures += 1
    print(f"check_public_safe: {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
