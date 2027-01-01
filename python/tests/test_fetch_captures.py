"""Tests for the golden-capture release fetch script.

The IQ files are release assets, not repository content.  The fetch script is
the only path from a clean checkout to a runnable vector gate, so its manifest
binding and hash verification are part of the evidence chain.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import subprocess
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "fetch_captures.py"
MANIFEST = REPO / "captures" / "MANIFEST.sha256"
SIDECARS = REPO / "captures" / "passing"


def _load_fetch():
    assert SCRIPT.exists(), f"missing fetch script: {SCRIPT}"
    spec = importlib.util.spec_from_file_location("fetch_captures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fetch():
    return _load_fetch()


class _AssetServer:
    def __init__(self, assets: dict[str, bytes]):
        self.assets = assets
        self.requests: list[str] = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                name = self.path.lstrip("/")
                server.requests.append(name)
                body = server.assets.get(name)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _configure(fetch, tmp_path: Path, entries: list[tuple[str, bytes]],
               base_url: str = "http://127.0.0.1:9"):
    captures = tmp_path / "passing"
    captures.mkdir()
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text(
        "".join(f"{_digest(data)}  {name}\n" for name, data in entries)
    )
    fetch.CAPTURES = str(captures)
    fetch.MANIFEST = str(manifest)
    fetch.BASE_URL = base_url
    return captures, manifest


def test_manifest_matches_tracked_sidecars(fetch):
    entries = fetch.read_manifest(str(MANIFEST))
    names = {name for name, _ in entries}
    sidecars = {p.with_suffix(".iq").name for p in SIDECARS.glob("*.json")}
    assert len(entries) == 204
    assert all(name.endswith(".iq") for name in names)
    assert names == sidecars


def test_verify_only_accepts_matching_capture(fetch, tmp_path, capsys):
    data = b"iq-bytes"
    captures, _ = _configure(fetch, tmp_path, [("sf7_bw125_cr1.iq", data)])
    (captures / "sf7_bw125_cr1.iq").write_bytes(data)

    assert fetch.main(["--verify-only"]) == 0
    assert "verified 1 present, downloaded 0" in capsys.readouterr().out


def test_verify_only_reports_absent_capture(fetch, tmp_path, capsys):
    _configure(fetch, tmp_path, [("sf7_bw125_cr1.iq", b"iq-bytes")])

    assert fetch.main(["--verify-only"]) == 1
    out = capsys.readouterr().out
    assert "absent: 1" in out
    assert "fetch_captures" in out


def test_verify_only_rejects_hash_mismatch(fetch, tmp_path, capsys):
    _configure(fetch, tmp_path, [("sf7_bw125_cr1.iq", b"expected")])
    (tmp_path / "passing" / "sf7_bw125_cr1.iq").write_bytes(b"tampered")

    assert fetch.main(["--verify-only"]) == 1
    out = capsys.readouterr().out
    assert "HASH MISMATCH" in out
    assert "sf7_bw125_cr1.iq" in out


def test_download_fetches_and_verifies_capture(fetch, tmp_path):
    data = b"released-iq-bytes"
    captures, _ = _configure(fetch, tmp_path, [("sf7_bw125_cr1.iq", data)])
    with _AssetServer({"sf7_bw125_cr1.iq": data}) as server:
        fetch.BASE_URL = server.url
        assert fetch.main([]) == 0
        assert server.requests == ["sf7_bw125_cr1.iq"]
    assert (captures / "sf7_bw125_cr1.iq").read_bytes() == data
    assert not (captures / "sf7_bw125_cr1.iq.part").exists()


def test_download_rejects_and_removes_corrupt_capture(fetch, tmp_path, capsys):
    good = b"published-bytes"
    bad = b"corrupt-bytes"
    captures, _ = _configure(fetch, tmp_path, [("sf7_bw125_cr1.iq", good)])
    with _AssetServer({"sf7_bw125_cr1.iq": bad}) as server:
        fetch.BASE_URL = server.url
        assert fetch.main(["--force"]) == 1
    assert not (captures / "sf7_bw125_cr1.iq").exists()
    assert "HASH MISMATCH" in capsys.readouterr().out


def test_valid_present_capture_is_not_redownloaded(fetch, tmp_path):
    data = b"already-here"
    captures, _ = _configure(fetch, tmp_path, [("sf7_bw125_cr1.iq", data)])
    (captures / "sf7_bw125_cr1.iq").write_bytes(data)
    with _AssetServer({"sf7_bw125_cr1.iq": b"new-copy"}) as server:
        fetch.BASE_URL = server.url
        assert fetch.main([]) == 0
        assert server.requests == []


def test_short_skips_len255_captures(fetch, tmp_path):
    short = b"short"
    long = b"long"
    entries = [("sf7_bw125_cr1.iq", short),
               ("sf7_bw125_cr1_len255.iq", long)]
    captures, _ = _configure(fetch, tmp_path, entries)
    (captures / "sf7_bw125_cr1.iq").write_bytes(short)

    assert fetch.main(["--short", "--verify-only"]) == 0
    assert fetch.main(["--verify-only"]) == 1


def test_named_capture_limits_scope(fetch, tmp_path):
    first = b"first"
    second = b"second"
    entries = [("sf7_bw125_cr1.iq", first),
               ("sf8_bw125_cr1.iq", second)]
    captures, _ = _configure(fetch, tmp_path, entries)
    (captures / "sf7_bw125_cr1.iq").write_bytes(first)

    assert fetch.main(["--verify-only", "sf7_bw125_cr1"]) == 0
    with pytest.raises(SystemExit, match="not in manifest"):
        fetch.main(["--verify-only", "sf9_bw125_cr1"])


def test_manifest_rejects_malformed_line(fetch, tmp_path):
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text("not-a-digest-and-name\n")

    with pytest.raises(SystemExit, match="malformed manifest"):
        fetch.read_manifest(str(manifest))


@pytest.mark.parametrize("name, n_iq, n_sidecars", [
    ("derivation", 426, 426),
    ("sf56-discovery", 36, 36),
    ("os2-bw250", 48, 47),
])
def test_extra_manifest_matches_tracked_sidecars(fetch, name, n_iq,
                                                n_sidecars):
    cfg = fetch.SETS[name]
    entries = fetch.read_manifest(cfg["manifest"])
    assert len(entries) == n_iq
    rels = {rel for rel, _ in entries}
    assert all(rel.endswith(".iq") for rel in rels)

    rel_dir = str(Path(cfg["captures"]).relative_to(REPO))
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard",
         rel_dir],
        cwd=REPO, text=True,
    )
    sidecars = {
        str(Path(p).relative_to(rel_dir))
        for p in out.splitlines()
        if p.endswith(".json")
    }
    expected = {rel[:-3] + ".json" for rel in rels}
    assert len(sidecars) == n_sidecars
    assert sidecars <= expected


def test_extra_set_download_uses_flattened_asset_name(fetch, tmp_path,
                                                      monkeypatch):
    data = b"nested-iq"
    captures = tmp_path / "os2"
    (captures / "sf10").mkdir(parents=True)
    manifest = tmp_path / "MANIFEST.sha256"
    manifest.write_text(f"{_digest(data)}  sf10/pkt_00.iq\n")
    cfg = {
        "captures": str(captures),
        "manifest": str(manifest),
        "url": "http://127.0.0.1:9",
        "prefix": "os2-bw250__",
    }
    monkeypatch.setitem(fetch.SETS, "os2-bw250", cfg)
    with _AssetServer({"os2-bw250__sf10__pkt_00.iq": data}) as server:
        cfg["url"] = server.url
        assert fetch.main(["--set", "os2-bw250"]) == 0
        assert server.requests == ["os2-bw250__sf10__pkt_00.iq"]
    assert (captures / "sf10" / "pkt_00.iq").read_bytes() == data


def test_write_manifest_covers_nested_iq(fetch, tmp_path, monkeypatch):
    captures = tmp_path / "set"
    (captures / "a").mkdir(parents=True)
    (captures / "b").mkdir()
    (captures / "a" / "x.iq").write_bytes(b"one")
    (captures / "b" / "y.iq").write_bytes(b"two")
    manifest = tmp_path / "MANIFEST.sha256"
    monkeypatch.setitem(fetch.SETS, "derivation", {
        "captures": str(captures),
        "manifest": str(manifest),
        "url": "http://127.0.0.1:9",
        "prefix": "derivation__",
    })

    assert fetch.main(["--set", "derivation", "--write-manifest"]) == 0
    assert manifest.read_text() == (
        f"{_digest(b'one')}  a/x.iq\n"
        f"{_digest(b'two')}  b/y.iq\n"
    )


def test_download_passes_a_timeout_and_removes_part_on_read_error(
    fetch, tmp_path, monkeypatch
):
    class _BrokenResponse:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, _n):
            raise TimeoutError("stalled")

    seen = {}

    def fake_urlopen(url, timeout=None):
        seen["timeout"] = timeout
        return _BrokenResponse()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "x.iq"
    with pytest.raises(TimeoutError):
        fetch.download("x.iq", "x.iq", "http://example.invalid", str(dest))
    assert seen["timeout"] is not None and seen["timeout"] > 0
    assert not (tmp_path / "x.iq.part").exists()
