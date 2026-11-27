"""Cross-platform utility to pack, download, and restore local MyQuant data archives.

Keeps large binary datasets out of Git while allowing one-command restoration in cloud
workspaces from Google Drive uploads or private GitHub Release assets.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from myquant.core.utils import PROJECT_ROOT

DEFAULT_ARCHIVE_DIR = PROJECT_ROOT / "outputs" / "data_archives"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"

ARCHIVE_TARGETS: dict[str, tuple[str, str]] = {
    "raw": ("raw", "myquant_raw_data.zip"),
    "processed": ("processed", "myquant_processed_data.zip"),
}


def pack_data_subdir(
    data_root: Path,
    subdir: str,
    archive_path: Path,
    *,
    compresslevel: int = 6,
) -> tuple[int, int, int]:
    """Stream files under `data_root / subdir` into a compressed zip preserving relative paths."""
    source_dir = data_root / subdir
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = archive_path.with_suffix(".zip.tmp")

    raw_bytes = 0
    with zipfile.ZipFile(
        tmp_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=compresslevel,
        allowZip64=True,
    ) as zf:
        for file_path in files:
            raw_bytes += file_path.stat().st_size
            arcname = file_path.relative_to(data_root).as_posix()
            zf.write(file_path, arcname=arcname)

    os.replace(tmp_path, archive_path)
    zip_bytes = archive_path.stat().st_size
    return len(files), raw_bytes, zip_bytes


def unpack_data_archive(archive_path: Path, data_root: Path) -> int:
    """Safely extract a zip archive into `data_root` with path-traversal protection."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    resolved_root = data_root.resolve()
    resolved_root.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target_path = (resolved_root / member.filename).resolve()
            if resolved_root not in target_path.parents and target_path != resolved_root:
                raise ValueError(f"Unsafe path in archive: {member.filename}")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, mode="r") as src, target_path.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            extracted += 1

    return extracted


class _StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header on cross-host redirects (e.g., GitHub API -> signed blob URL)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlparse(req.full_url).netloc.lower()
            new_host = urllib.parse.urlparse(newurl).netloc.lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
        return new_req


def download_github_release_assets(
    repo: str,
    tag: str,
    dest_dir: Path,
    *,
    token: str | None = None,
    asset_names: list[str] | None = None,
) -> list[Path]:
    """Download release assets from a public or private GitHub repository."""
    opener = urllib.request.build_opener(_StripAuthOnCrossHostRedirect())
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "myquant-data-sync",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(api_url, headers=headers)
    with opener.open(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    assets = release.get("assets", [])
    wanted = set(asset_names) if asset_names else None
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for asset in assets:
        name = str(asset["name"])
        if wanted is not None and name not in wanted:
            continue
        asset_url = str(asset["url"])
        dl_headers = {
            "Accept": "application/octet-stream",
            "User-Agent": "myquant-data-sync",
        }
        if token:
            dl_headers["Authorization"] = f"Bearer {token}"

        out_path = dest_dir / name
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        print(f"Downloading {name} ({asset['size'] / 1e6:.1f} MB)...", flush=True)
        dl_req = urllib.request.Request(asset_url, headers=dl_headers)
        with opener.open(dl_req, timeout=300) as resp, tmp_path.open("wb") as dst:
            while chunk := resp.read(2 * 1024 * 1024):
                dst.write(chunk)
        os.replace(tmp_path, out_path)
        downloaded.append(out_path)

    return downloaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack, download, and unpack MyQuant data archives for cloud workspace sync."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Compress data/raw and/or data/processed into zip archives.")
    p_pack.add_argument(
        "--targets",
        nargs="+",
        choices=tuple(ARCHIVE_TARGETS.keys()),
        default=["raw", "processed"],
        help="Subdirectories to archive (default: raw processed).",
    )
    p_pack.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Source data directory.")
    p_pack.add_argument("--out-dir", type=Path, default=DEFAULT_ARCHIVE_DIR, help="Destination folder for zips.")
    p_pack.add_argument("--level", type=int, default=6, help="Deflate compression level 1-9 (default: 6).")

    p_unpack = sub.add_parser("unpack", help="Extract one or more data zip archives into data/.")
    p_unpack.add_argument("archives", nargs="+", type=Path, help="Zip archive path(s) to extract.")
    p_unpack.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Destination data directory.")

    p_dl = sub.add_parser("download-release", help="Download assets from a GitHub Release and optionally unpack.")
    p_dl.add_argument("--repo", required=True, help="GitHub repository in owner/name format.")
    p_dl.add_argument("--tag", required=True, help="GitHub Release tag (e.g., data-snapshot-2026-11).")
    p_dl.add_argument("--dest-dir", type=Path, default=DEFAULT_ARCHIVE_DIR, help="Download directory.")
    p_dl.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Unpack target data directory.")
    p_dl.add_argument("--assets", nargs="*", default=None, help="Optional subset of asset filenames.")
    p_dl.add_argument("--no-unpack", action="store_true", help="Download only without extracting.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    if args.command == "pack":
        for key in args.targets:
            subdir, filename = ARCHIVE_TARGETS[key]
            out_path = args.out_dir / filename
            t_start = time.perf_counter()
            n_files, raw_b, zip_b = pack_data_subdir(
                args.data_root, subdir, out_path, compresslevel=args.level
            )
            ratio = (zip_b / raw_b * 100.0) if raw_b > 0 else 0.0
            print(
                f"Packed data/{subdir} -> {out_path} | files={n_files} | "
                f"raw={raw_b / 1e6:.1f} MB -> zip={zip_b / 1e6:.1f} MB ({ratio:.1f}%) "
                f"in {time.perf_counter() - t_start:.1f}s",
                flush=True,
            )
    elif args.command == "unpack":
        for arch in args.archives:
            n_files = unpack_data_archive(arch, args.data_root)
            print(f"Unpacked {arch} -> {args.data_root} ({n_files} files)", flush=True)
    elif args.command == "download-release":
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        files = download_github_release_assets(
            args.repo, args.tag, args.dest_dir, token=token, asset_names=args.assets
        )
        if not args.no_unpack:
            for f in files:
                if f.suffix.lower() == ".zip":
                    n_files = unpack_data_archive(f, args.data_root)
                    print(f"Unpacked {f.name} -> {args.data_root} ({n_files} files)", flush=True)

    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
