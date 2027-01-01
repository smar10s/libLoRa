#!/usr/bin/env python3
"""Download capture IQ files and verify them against their manifests.

The capture IQ is too large to carry in git.  Sidecar JSON files and a
``MANIFEST.sha256`` per capture set stay in the repository, so the evidence is
readable without downloading anything.  The IQ files are published as release
assets and fetched here.

The 204 golden vectors live in the ``captures-v1`` release.  The derivation
corpus, the SF5/6 discovery captures, and the os=2 investigation captures live
in ``captures-v2``.  Each manifest binds its sidecars to specific bytes, so a
hash mismatch is a hard error.

Usage:
    python scripts/fetch_captures.py                      # golden, all 204 (~4 GB)
    python scripts/fetch_captures.py --short              # skip the 255 B set (~1.4 GB)
    python scripts/fetch_captures.py --verify-only        # check what is already here
    python scripts/fetch_captures.py sf7_bw125_cr1_len255
    python scripts/fetch_captures.py --set derivation     # second capture set
    python scripts/fetch_captures.py --set all            # every capture set
    python scripts/fetch_captures.py --set os2-bw250 --verify-only

Assets in the second release are named ``<set>__<path>`` with ``/`` replaced
by ``__`` (for example ``os2-bw250__sf10__pkt_00.iq``).  The golden vectors
keep their bare names.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
CAPTURES = os.path.join(_REPO, "captures", "passing")
MANIFEST = os.path.join(_REPO, "captures", "MANIFEST.sha256")

GOLDEN_URL = "https://github.com/smar10s/libLoRa/releases/download/captures-v1"
EXTRA_URL = "https://github.com/smar10s/libLoRa/releases/download/captures-v2"

# Override when testing against a fork or a local mirror.
BASE_URL = os.environ.get("LIBLORA_CAPTURES_URL", GOLDEN_URL)

CHUNK = 1 << 20
HTTP_TIMEOUT_S = 60.0

SET_ORDER = ["golden", "derivation", "sf56-discovery", "os2-bw250"]

SETS = {
    "golden": {
        "captures": CAPTURES,
        "manifest": MANIFEST,
        "url": GOLDEN_URL,
        "prefix": "",
    },
    "derivation": {
        "captures": os.path.join(_REPO, "captures", "derivation"),
        "manifest": os.path.join(_REPO, "captures", "derivation",
                                 "MANIFEST.sha256"),
        "url": EXTRA_URL,
        "prefix": "derivation__",
    },
    "sf56-discovery": {
        "captures": os.path.join(_REPO, "captures", "sf56-discovery"),
        "manifest": os.path.join(_REPO, "captures", "sf56-discovery",
                                 "MANIFEST.sha256"),
        "url": EXTRA_URL,
        "prefix": "sf56-discovery__",
    },
    "os2-bw250": {
        "captures": os.path.join(_REPO, "captures", "os2-bw250"),
        "manifest": os.path.join(_REPO, "captures", "os2-bw250",
                                 "MANIFEST.sha256"),
        "url": EXTRA_URL,
        "prefix": "os2-bw250__",
    },
}


def read_manifest(path: str | None = None) -> list[tuple[str, str]]:
    """Return (name, sha256) pairs in manifest order."""
    if path is None:
        path = MANIFEST
    if not os.path.exists(path):
        raise SystemExit(f"manifest not found: {path}")
    entries = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, sep, name = line.partition("  ")
            if not sep or not name.strip():
                raise SystemExit(f"malformed manifest line: {line}")
            entries.append((name.strip(), digest))
    return entries


def write_manifest(captures_dir: str, manifest_path: str) -> int:
    """Write a manifest covering every .iq below captures_dir."""
    names = []
    for root, _dirs, files in os.walk(captures_dir):
        for fn in files:
            if fn.endswith(".iq"):
                rel = os.path.relpath(os.path.join(root, fn), captures_dir)
                names.append(rel.replace(os.sep, "/"))
    names.sort()
    lines = [
        f"{sha256_file(os.path.join(captures_dir, *name.split('/')))}  {name}\n"
        for name in names
    ]
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        fh.write("".join(lines))
    return len(names)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def asset_name(prefix: str, relpath: str) -> str:
    return prefix + relpath.replace("/", "__")


def download(relpath: str, asset: str, base_url: str, dest: str) -> None:
    url = f"{base_url}/{asset}"
    tmp = dest + ".part"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    complete = False
    try:
        try:
            with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                with open(tmp, "wb") as out:
                    while chunk := resp.read(CHUNK):
                        out.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = 100.0 * done / total
                            print(f"\r  {relpath}  {pct:5.1f}%", end="",
                                  flush=True)
                print()
        except urllib.error.HTTPError as exc:
            raise SystemExit(f"\n{relpath}: HTTP {exc.code} from {url}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"\n{relpath}: {exc.reason}") from exc
        os.replace(tmp, dest)
        complete = True
    finally:
        if not complete and os.path.exists(tmp):
            os.unlink(tmp)


def _set_config(name: str) -> tuple[str, str, str, str]:
    if name == "golden":
        return CAPTURES, MANIFEST, BASE_URL, SETS["golden"]["prefix"]
    cfg = SETS[name]
    url = os.environ.get("LIBLORA_CAPTURES_URL", cfg["url"])
    return cfg["captures"], cfg["manifest"], url, cfg["prefix"]


def fetch_set(name: str, args: argparse.Namespace) -> int:
    captures, manifest_path, base_url, prefix = _set_config(name)
    if args.write_manifest:
        n = write_manifest(captures, manifest_path)
        print(f"wrote {n} entries to {manifest_path}")
        return 0

    entries = read_manifest(manifest_path)
    if args.short:
        entries = [e for e in entries if "len255" not in e[0]]
    if args.names:
        wanted = {n if n.endswith(".iq") else n + ".iq" for n in args.names}
        entries = [e for e in entries if e[0] in wanted]
        missing = wanted - {e[0] for e in entries}
        if missing:
            raise SystemExit(f"not in manifest: {', '.join(sorted(missing))}")

    os.makedirs(captures, exist_ok=True)
    n_ok = n_got = 0
    bad: list[str] = []
    absent: list[str] = []

    for relpath, want in entries:
        dest = os.path.join(captures, *(relpath.split("/")))
        asset = asset_name(prefix, relpath)
        if os.path.exists(dest) and not args.force:
            if sha256_file(dest) == want:
                n_ok += 1
                continue
            if args.verify_only:
                bad.append(relpath)
                continue
            print(f"  {relpath}: hash mismatch, re-downloading")
        elif args.verify_only:
            absent.append(relpath)
            continue

        download(relpath, asset, base_url, dest)
        if sha256_file(dest) != want:
            bad.append(relpath)
            os.unlink(dest)
        else:
            n_got += 1

    print(f"\nverified {n_ok} present, downloaded {n_got}, "
          f"of {len(entries)} in scope")
    if absent:
        print(f"absent: {len(absent)} "
              f"(run python scripts/fetch_captures.py without --verify-only "
              f"to fetch)")
    if bad:
        print("\nHASH MISMATCH — these files are not the published evidence:")
        for relpath in bad:
            print(f"  {relpath}")
        return 1
    return 0 if not absent else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*",
                    help="capture names in the manifest (without extension)")
    ap.add_argument("--set", dest="sets", action="append",
                    choices=[*SET_ORDER, "all"], default=None,
                    help="capture set to fetch; repeatable; default golden")
    ap.add_argument("--short", action="store_true",
                    help="skip the 255-byte set")
    ap.add_argument("--verify-only", action="store_true",
                    help="verify present files; download nothing")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the hash already matches")
    ap.add_argument("--write-manifest", action="store_true",
                    help="regenerate the set's manifest from local IQ files")
    args = ap.parse_args(argv)

    selected: list[str] = []
    for name in args.sets or ["golden"]:
        for set_name in (SET_ORDER if name == "all" else [name]):
            if set_name not in selected:
                selected.append(set_name)

    rc = 0
    for set_name in selected:
        if len(selected) > 1:
            print(f"== {set_name}")
        rc = fetch_set(set_name, args) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
