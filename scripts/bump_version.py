"""Helper CLI to bump semantic version (patch/minor/major), update CHANGELOG.md, commit, and tag."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
VERSION_FILE = BASE_DIR / "VERSION"
CHANGELOG_FILE = BASE_DIR / "CHANGELOG.md"


def parse_semver(text: str) -> tuple[int, int, int]:
    parts = text.strip().lstrip("v").split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid semantic version: '{text}' (expected MAJOR.MINOR.PATCH)")
    return int(parts[0]), int(parts[1]), int(parts[2])


def next_version(current: str, part: str) -> str:
    major, minor, patch = parse_semver(current)
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown bump part: {part}")


def prepend_changelog(version: str, message: str) -> None:
    today = date.today().isoformat()
    entry = f"## [v{version}] - {today}\n### Changed\n- {message.strip()}\n\n"
    if CHANGELOG_FILE.is_file():
        existing = CHANGELOG_FILE.read_text(encoding="utf-8")
        marker = "\n## ["
        idx = existing.find(marker)
        if idx != -1:
            updated = existing[: idx + 1] + entry + existing[idx + 1 :]
        else:
            updated = existing.rstrip() + "\n\n" + entry
    else:
        updated = f"# Changelog\n\n{entry}"
    CHANGELOG_FILE.write_text(updated, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bump project version, update CHANGELOG.md, commit & tag.")
    parser.add_argument("part", choices=["patch", "minor", "major"], help="SemVer segment to bump")
    parser.add_argument("-m", "--message", required=True, help="Short description of this change")
    parser.add_argument("--commit", action="store_true", help="Create git commit and annotated tag vX.Y.Z")
    parser.add_argument("--push", action="store_true", help="Push commit and tags to origin (implies --commit)")
    args = parser.parse_args(argv)

    current = VERSION_FILE.read_text(encoding="utf-8").strip() if VERSION_FILE.is_file() else "0.0.0"
    bumped = next_version(current, args.part)

    VERSION_FILE.write_text(bumped + "\n", encoding="utf-8")
    prepend_changelog(bumped, args.message)
    print(f"Version bumped: v{current} -> v{bumped}")

    if args.commit or args.push:
        subprocess.run(["git", "add", "."], cwd=BASE_DIR, check=True)
        subprocess.run(
            ["git", "commit", "-m", f"v{bumped}: {args.message}"],
            cwd=BASE_DIR,
            check=True,
        )
        subprocess.run(
            ["git", "tag", "-a", f"v{bumped}", "-m", f"Release v{bumped}: {args.message}"],
            cwd=BASE_DIR,
            check=True,
        )
        print(f"Created commit and git tag v{bumped}")
        if args.push:
            subprocess.run(["git", "push", "origin", "main", "--follow-tags"], cwd=BASE_DIR, check=True)
            print(f"Pushed main and tag v{bumped} to origin")

    return 0


if __name__ == "__main__":
    sys.exit(main())
