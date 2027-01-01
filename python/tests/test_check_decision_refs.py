"""The reference gate resolves gitignored local artifacts on a clean checkout."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_decision_refs.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_decision_refs", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ignored_directory_resolves_when_absent():
    resolver = _load().PathResolver()
    assert resolver.exists("captures/os2-bw250")
    assert resolver.exists("captures/sf56-discovery")


def test_ignored_glob_resolves_when_no_files_match():
    resolver = _load().PathResolver()
    assert resolver.exists("captures/os2-bw250/*")
    assert resolver.exists("captures/derivation/*.iq")


def test_unignored_absent_path_does_not_resolve():
    resolver = _load().PathResolver()
    missing = "captures/" + "does-not-exist"
    assert not resolver.exists(missing)


def test_unknown_branch_prefix_is_rejected():
    resolver = _load().PathResolver()
    branch = "no-such-branch-xyz"
    ref = branch + ":" + "docs/performance.md"
    assert resolver.problems("see " + ref, set()) == [ref]
