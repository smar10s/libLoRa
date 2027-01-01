#!/usr/bin/env python3
"""Fail if a decision or PHY-spec reference does not resolve.

Decisions are cited by number (``D7``) and must exist in docs/decisions.md.
The numbering must have no gap or duplicate, so the file stays compact
instead of growing tombstones or holes.

Protocol facts are cited by section (``lora-phy.md#frame-geometry``).  The
anchor must match a heading in docs/lora-phy.md.

Repository paths (``docs/performance.md``, ``python/tools/soak.py``) must
exist.  A docs cleanup moves and deletes files, and a dangling pointer reads
as fact to the next reader.  A path also resolves when:

- git ignores it, because it names a local artifact such as a capture corpus;
- it names a C tool binary whose ``.c`` source exists;
- it is written ``branch:path`` and that file exists on that branch.

Brace and star patterns must match at least one path.

Run from anywhere:  python scripts/check_decision_refs.py
"""

from __future__ import annotations

import glob
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECISIONS = ROOT / "docs" / "decisions.md"
PHY = ROOT / "docs" / "lora-phy.md"
TEXT_EXTS = {".md", ".py", ".c", ".h", ".txt", ".sh", ".cmake"}
TOP_DIRS = "docs|python|scripts|src|include|test|tools|firmware|captures|cmake"
# An optional ``branch:`` prefix, then a path under a top-level directory.
# The lookbehind skips sibling-repo paths such as ``../shesha/firmware/...``.
PATH_REF = re.compile(
    r"(?<![\w/.:-])(?:([\w./-]+):)?((?:" + TOP_DIRS + r")/[\w./{},*-]*[\w}*])"
)
REF = re.compile(r"\bD(\d+)\b")
HEADING = re.compile(r"^## D(\d+):", re.MULTILINE)
PHY_REF = re.compile(r"lora-phy\.md#([A-Za-z0-9_-]+)")
MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def slug(heading: str) -> str:
    """GitHub-style anchor for a Markdown heading."""
    text = re.sub(r"[`*_]", "", heading).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s", "-", text)


def phy_anchors() -> set[str]:
    text = PHY.read_text(encoding="utf-8")
    return {slug(m.group(1)) for m in MD_HEADING.finditer(text)}


def defined_numbers() -> list[int]:
    text = DECISIONS.read_text(encoding="utf-8")
    return [int(m.group(1)) for m in HEADING.finditer(text)]


def tracked_text_files() -> list[Path]:
    # New files count too, so a doc is checked before its first commit.
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, text=True,
    )
    return [
        ROOT / name
        for name in out.splitlines()
        if Path(name).suffix in TEXT_EXTS and (ROOT / name).exists()
    ]


def git_lines(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True
    )
    return out.stdout.splitlines() if out.returncode == 0 else []


def expand_braces(path: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", path)
    if not m:
        return [path]
    head, tail = path[: m.start()], path[m.end():]
    return [p for alt in m.group(1).split(",")
            for p in expand_braces(head + alt + tail)]


class PathResolver:
    def __init__(self) -> None:
        self.branches = set(git_lines("branch", "--format=%(refname:short)"))
        self.branch_files: dict[str, set[str]] = {}

    def on_branch(self, branch: str, path: str) -> bool:
        if branch not in self.branch_files:
            self.branch_files[branch] = set(
                git_lines("ls-tree", "-r", "--name-only", branch)
            )
        return path in self.branch_files[branch]

    def exists(self, path: str) -> bool:
        if "*" in path and glob.glob(str(ROOT / path)):
            return True
        if (ROOT / path).exists() or path in self.branches:
            return True
        if Path(path).parent.name == "tools" and (ROOT / (path + ".c")).exists():
            return True
        for candidate in (path, path + "/"):
            ignored = subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", candidate], cwd=ROOT
            )
            if ignored.returncode == 0:
                return True
        return False

    def problems(self, line: str, file_branches: set[str]) -> list[str]:
        """Unresolved paths on one line.

        A file that cites ``branch:path`` once may name that branch's other
        files bare, as in a repro block run from that branch.
        """
        bad = []
        for m in PATH_REF.finditer(line):
            branch, raw = m.group(1), m.group(2).rstrip(".")
            for path in expand_braces(raw):
                if branch:
                    if branch not in self.branches:
                        bad.append(f"{branch}:{path}")
                    elif not self.on_branch(branch, path):
                        bad.append(f"{branch}:{path}")
                elif not self.exists(path) and not any(
                    self.on_branch(b, path) for b in file_branches
                ):
                    bad.append(path)
        return bad

    def cited_branches(self, text: str) -> set[str]:
        return {m.group(1) for m in PATH_REF.finditer(text)
                if m.group(1) in self.branches}


def main() -> int:
    nums = defined_numbers()
    errors: list[str] = []

    if len(nums) != len(set(nums)):
        errors.append("duplicate decision number in docs/decisions.md")
    if nums and sorted(nums) != list(range(1, len(nums) + 1)):
        errors.append(
            f"decision numbering is not contiguous: {sorted(nums)}"
        )

    defined = set(nums)
    anchors = phy_anchors()
    paths = PathResolver()
    n_paths = 0
    for path in tracked_text_files():
        rel = path.relative_to(ROOT)
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()
        file_branches = paths.cited_branches(text)
        for lineno, line in enumerate(lines, 1):
            if rel == Path("docs/decisions.md") and line.startswith("## D"):
                continue
            for m in REF.finditer(line):
                n = int(m.group(1))
                if n not in defined:
                    errors.append(f"{rel}:{lineno}: D{n} unresolved: {line.strip()}")
            for m in PHY_REF.finditer(line):
                if m.group(1) not in anchors:
                    errors.append(
                        f"{rel}:{lineno}: lora-phy.md#{m.group(1)} unresolved"
                    )
            n_paths += len(PATH_REF.findall(line))
            for bad in paths.problems(line, file_branches):
                errors.append(f"{rel}:{lineno}: path {bad} does not exist")

    if errors:
        for e in errors:
            print(e)
        print(f"\n{len(errors)} problem(s)", file=sys.stderr)
        return 1

    print(f"references OK ({len(defined)} decisions, "
          f"{len(anchors)} lora-phy.md sections, {n_paths} paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
