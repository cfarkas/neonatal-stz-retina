"""Verify a fixed Zenodo release and install its archives under a new work tree."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent
MANIFEST = json.loads((BASE / "transport_manifest.json").read_text())
FILES = MANIFEST["files"]
RECORD = str(MANIFEST["record"])
PUBLIC = "https://zenodo.org/api/records/" + RECORD
BLOCK = 4 << 20
# The public deposit predates the illustrated protocol and bottom legends.
# These are the only files whose presentation has changed since the deposit.
RENDERERS = {
    "Paper/Fig1/02_make_figure_1.py",
    "Paper/Fig2/02_make_figure_2.py",
    "Paper/FigS1/02_make_figure_s1.py",
}


# Users may already have the two scripts from commit 64af973 in the
# unpacked directory. Only these exact prior copies may be replaced.
PREVIOUS_RENDERERS = {
    "Fig1/02_make_figure_1.py": "a178ddebdb542ccca37799b99ebea7cf217d1a5d2016758d977f1abfab19bda2",
    "FigS1/02_make_figure_s1.py": "ba14161099735fe43272fcc38b7f851e3991356da004ff04805b6347f01534eb",
}


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, item):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
        raise ValueError(f"Missing or incorrect length: {path}")
    if digest(path) != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


class NoRedirect(HTTPRedirectHandler):
    """Use only the public record API and reject unexpected redirects."""

    def redirect_request(self, *args, **kwargs):
        return None


def request(url, offset=0):
    target = urlsplit(url)
    if (
        target.scheme != "https"
        or target.netloc != "zenodo.org"
        or not target.path.startswith("/api/")
    ):
        raise ValueError("Unexpected data URL")
    headers = {"User-Agent": "neonatal-stz-retina/1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return build_opener(NoRedirect()).open(Request(url, headers=headers), timeout=180)


def file_links():
    """Fetch the public record and check its contents before downloading."""
    for attempt in range(4):
        try:
            with request(PUBLIC) as stream:
                meta = json.load(stream)
            break
        except (OSError, URLError) as exc:
            if isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise ValueError(
                    f"Zenodo {RECORD} is unavailable (HTTP {exc.code}). Use "
                    "--from-tables or --offline --archive-dir PATH with a complete release."
                ) from None
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                raise
            time.sleep(2**attempt)
    if str(meta["id"]) != RECORD or meta["doi"] != "10.5281/zenodo." + RECORD:
        raise ValueError("Zenodo returned a different record")
    files = {f["key"]: f["size"] for f in meta["files"]}
    if files != {k: v["bytes"] for k, v in FILES.items()}:
        raise ValueError("The public Zenodo inventory differs from the local manifest")
    return {name: PUBLIC + "/files/" + quote(name) + "/content" for name in files}


def download(dest, item, url):
    part = dest.with_name(dest.name + ".partial")
    if dest.exists() or dest.is_symlink() or part.is_symlink():
        raise ValueError(f"Refusing to replace {dest} or follow links")
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset == item["bytes"]:
            break
        if offset > item["bytes"]:
            raise ValueError(f"Invalid partial download: {part}")
        try:
            with request(url, offset) as r:
                partial = r.status == 206
                if partial and not r.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError("Invalid Content-Range")
                if r.status not in (200, 206):
                    raise ValueError(f"Unexpected HTTP status {r.status}")
                size = offset if partial else 0
                with part.open("ab" if partial else "wb") as f:
                    for block in iter(lambda: r.read(BLOCK), b""):
                        size += len(block)
                        if size > item["bytes"]:
                            raise ValueError("Unexpected download size")
                        f.write(block)
            if size == item["bytes"]:
                break
        except (OSError, URLError) as exc:
            if attempt == 3 or isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                raise
        time.sleep(2**attempt)
    try:
        verify(part, item)
    except ValueError:
        if part.is_file() and part.stat().st_size == item["bytes"]:
            part.unlink()
        raise
    part.replace(dest)


def check_members(z, info):
    listing = z.infolist()
    if (
        len(listing) != info["entries"]
        or sum(m.file_size for m in listing) != info["unpacked_bytes"]
    ):
        raise ValueError("Unexpected archive contents")
    paths = set()
    for m in listing:
        parts = PurePosixPath(m.filename).parts
        if (
            len(parts) < 2
            or parts[0] != "Paper"
            or ".." in parts
            or "\\" in m.filename
            or m.is_dir()
            or parts in paths
            or stat.S_ISLNK(m.external_attr >> 16)
        ):
            raise ValueError(f"Unsafe or duplicate member: {m.filename}")
        paths.add(parts)
    return listing


def unpack(path, info, work):
    with ZipFile(path) as z:
        for m in check_members(z, info):
            dest = work.joinpath(*PurePosixPath(m.filename).parts[1:])
            if dest.is_symlink() or not dest.resolve().is_relative_to(work.resolve()):
                raise ValueError("Unexpected output location")
            if path.name == "retina_analysis.zip" and m.filename in RENDERERS:
                # The entire ZIP is verified before unpacking. Use the same
                # renderer as --from-tables, also on repeat runs. A previous
                # plain extraction is safe to update, but preserve local edits.
                current = (BASE / "analysis" / dest.relative_to(work)).read_bytes()
                if dest.exists():
                    if not dest.is_file():
                        raise ValueError(f"Locally edited figure script: {dest}")
                    existing = dest.read_bytes()
                    if existing == current:
                        continue
                    known = PREVIOUS_RENDERERS.get(dest.relative_to(work).as_posix())
                    if existing != z.read(m) and hashlib.sha256(existing).hexdigest() != known:
                        raise ValueError(f"Locally edited figure script: {dest}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                    tmp.write(current)
                replacement = Path(tmp.name)
                replacement.chmod(0o644)
                replacement.replace(dest)
                continue
            if dest.exists():
                if not dest.is_file() or dest.stat().st_size != m.file_size:
                    raise ValueError(
                        f"Unexpected existing input {dest}. Use an empty work directory."
                    )
                if dest.suffix != ".lif" and dest.read_bytes() != z.read(m):
                    raise ValueError(f"Changed archive member {dest}. Use an empty work directory.")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".partial")
            if tmp.is_symlink():
                raise ValueError(f"Unexpected symlink {tmp}")
            with z.open(m) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, BLOCK)
            if dest.suffix == ".sh":
                tmp.chmod(0o755)
            tmp.replace(dest)


def owned_directory(work):
    marker = work / ".retina-work"
    if work.is_symlink() or (
        work.exists()
        and any(work.iterdir())
        and (not marker.is_file() or marker.read_text() != RECORD)
    ):
        raise ValueError(f"Refusing to modify an unrelated directory: {work}")
    work.mkdir(exist_ok=True)
    marker.write_text(RECORD)


def space_needed(archives, work):
    required = sum(x["bytes"] for n, x in FILES.items() if not (archives / n).is_file())
    expanded = sum(x.get("unpacked_bytes", 0) for x in FILES.values())
    if (work / ".retina-work").exists():
        expanded -= sum(p.stat().st_size for p in (work / "Fig2/raw_data").rglob("*.lif"))
    return required, max(expanded, 0) + 2_000_000_000


def check_space(archives, work):
    required, expanded = space_needed(archives, work)
    existing = archives
    while not existing.exists():
        existing = existing.parent
    if existing.stat().st_dev == work.parent.stat().st_dev:
        expanded += required
    elif shutil.disk_usage(existing).free < required:
        raise ValueError("Too little space for downloads")
    if shutil.disk_usage(work.parent).free < expanded:
        raise ValueError(f"Allow at least {expanded/1e9:.1f} GB free under {work.parent}")
    return required


def prepare_raw(archives, work, offline=False):
    missing = [n for n in FILES if not (archives / n).is_file()]
    if offline and missing:
        raise ValueError(
            f"Missing {len(missing)} archive files in {archives}, including {missing[0]}"
        )
    check_space(archives, work)
    links = file_links() if missing else {}
    owned_directory(work)
    archives.mkdir(parents=True, exist_ok=True)
    for i, (name, info) in enumerate(FILES.items(), 1):
        path = archives / name
        print(f"[{i}/{len(FILES)}] {name}", flush=True)
        if not path.exists():
            download(path, info, links[name])
        else:
            verify(path, info)
        if name.endswith(".zip"):
            unpack(path, info, work)
