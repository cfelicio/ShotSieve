from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn
from uuid import uuid4

from shotsieve.release_targets import runtime_pack_release_targets
from shotsieve.runtime_support import source_checkout_root


APP_DIRNAME = "ShotSieve"
PORTABLE_RUNTIME_DIRNAME = "runtime"
DEFAULT_RELEASE_REPO = "cfelicio/ShotSieve"
DEFAULT_MANIFEST_URL = "https://github.com/cfelicio/ShotSieve/releases/latest/download/bootstrap-manifest.json"
DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 60
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
RUNTIME_MANIFEST_NAME = ".asset-manifest.json"
RUNTIME_MANIFEST_VERSION = 1
APPLE_SILICON_MACHINE_NAMES = frozenset({"arm64", "aarch64"})


def _packaged_macos_architecture_error(machine_name: str) -> str:
    return (
        "Packaged macOS runtime packs currently support Apple Silicon (arm64) only; "
        f"detected architecture '{machine_name}'. Intel macOS must use a source installation."
    )


@dataclass(slots=True, frozen=True)
class RuntimeAssetPart:
    archive_name: str
    url: str
    sha256: str


@dataclass(slots=True, frozen=True)
class RuntimeAsset:
    id: str
    platform: str
    runtime: str
    url: str | None
    archive_name: str
    executable_name: str
    variant_folder_name: str
    sha256: str | None = None
    parts: tuple[RuntimeAssetPart, ...] = ()


def default_runtime_root() -> Path:
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        return (executable_dir / PORTABLE_RUNTIME_DIRNAME).resolve()

    source_root = source_checkout_root(__file__, package_name="shotsieve")
    if source_root is not None:
        return (source_root / "data" / PORTABLE_RUNTIME_DIRNAME).resolve()

    local_app_data = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if local_app_data:
        return Path(local_app_data).expanduser().resolve() / APP_DIRNAME / "runtime"
    return (Path.home() / f".{APP_DIRNAME.casefold()}" / "runtime").resolve()


def detect_nvidia_runtime() -> bool:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False

    return completed.returncode == 0 and bool(completed.stdout.strip())


def select_runtime_target(*, system_name: str, machine_name: str, has_nvidia: bool) -> str:
    system = system_name.casefold()
    machine = machine_name.casefold()

    if system == "windows":
        return "windows-nvidia-cuda" if has_nvidia else "windows-cpu"

    if system == "linux":
        return "linux-nvidia-cuda" if has_nvidia else "linux-cpu"

    if system == "darwin":
        if machine in APPLE_SILICON_MACHINE_NAMES:
            return "macos-apple-mps"
        raise SystemExit(_packaged_macos_architecture_error(machine_name))

    raise SystemExit(f"Unsupported platform '{system_name}' for bootstrap launcher")


def validate_runtime_target_for_host(*, target_id: str, system_name: str, machine_name: str) -> None:
    """Reject explicit packaged macOS targets on unsupported host architectures."""
    if system_name.casefold() != "darwin" or machine_name.casefold() in APPLE_SILICON_MACHINE_NAMES:
        return

    normalized_target = str(target_id).strip().casefold()
    if any(
        target.id == normalized_target and target.platform == "macos"
        for target in runtime_pack_release_targets()
    ):
        raise SystemExit(_packaged_macos_architecture_error(machine_name))


def fetch_manifest(manifest_url: str) -> dict[str, Any]:
    try:
        with open_url(manifest_url) as response:
            payload = response.read().decode("utf-8")
        manifest = json.loads(payload)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        if manifest_url != DEFAULT_MANIFEST_URL:
            raise SystemExit(_manifest_fetch_error_message(manifest_url, exc)) from exc

        if isinstance(exc, urllib.error.HTTPError):
            github_fallback = _try_manifest_from_latest_release_api(manifest_url, status_code=exc.code)
            if github_fallback is not None:
                manifest = github_fallback
            else:
                manifest = _build_default_latest_manifest(DEFAULT_RELEASE_REPO)
        else:
            manifest = _build_default_latest_manifest(DEFAULT_RELEASE_REPO)

    return _validate_manifest_digests(manifest)


def select_manifest_asset(manifest: dict[str, Any], target_id: str) -> dict[str, Any]:
    raw_assets = manifest.get("assets")
    if not isinstance(raw_assets, list):
        raise SystemExit("Bootstrap manifest is missing an 'assets' list")

    requested_id = str(target_id).strip().casefold()
    entries_by_id = {
        str(entry.get("id")).strip().casefold(): entry
        for entry in raw_assets
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    }
    entry = entries_by_id.get(requested_id)
    if entry is not None:
        return entry

    known_ids: list[str] = []
    for entry in raw_assets:
        if not isinstance(entry, dict):
            continue
        asset_id = entry.get("id")
        if isinstance(asset_id, str):
            known_ids.append(asset_id)
    known_ids.sort()
    raise SystemExit(f"Bootstrap manifest does not include target '{target_id}'. Known targets: {', '.join(known_ids)}")


def parse_runtime_asset(entry: dict[str, Any]) -> RuntimeAsset:
    required_keys = (
        "id",
        "platform",
        "runtime",
        "archive_name",
        "executable_name",
        "variant_folder_name",
        "sha256",
    )
    missing = [key for key in required_keys if key not in entry]
    if missing:
        raise SystemExit(f"Bootstrap manifest entry is missing keys: {', '.join(missing)}")

    digest = _validate_sha256(entry["sha256"], target_id=entry.get("id"))
    raw_parts = entry.get("parts")
    parts: list[RuntimeAssetPart] = []
    if raw_parts is not None:
        if not isinstance(raw_parts, list) or not raw_parts:
            raise SystemExit(f"Bootstrap manifest entry for '{entry.get('id')}' has invalid split parts")
        for part in raw_parts:
            if not isinstance(part, dict):
                raise SystemExit(f"Bootstrap manifest entry for '{entry.get('id')}' has an invalid split part")
            part_name = part.get("archive_name")
            part_url = part.get("url")
            if not isinstance(part_name, str) or not part_name.strip() or Path(part_name).name != part_name:
                raise SystemExit(f"Bootstrap manifest entry for '{entry.get('id')}' has an invalid split part name")
            part_url = _require_https_url(
                part_url,
                label=f"Bootstrap manifest entry for '{entry.get('id')}' split part URL",
            )
            parts.append(
                RuntimeAssetPart(
                    archive_name=part_name,
                    url=part_url,
                    sha256=_validate_sha256(part.get("sha256"), target_id=entry.get("id")),
                )
            )

    raw_url = entry.get("url")
    if raw_url is not None:
        raw_url = _require_https_url(
            raw_url,
            label=f"Bootstrap manifest entry for '{entry.get('id')}' URL",
        )
    if raw_url is None and not parts:
        raise SystemExit(f"Bootstrap manifest entry for '{entry.get('id')}' is missing keys: url")

    return RuntimeAsset(
        id=str(entry["id"]),
        platform=str(entry["platform"]),
        runtime=str(entry["runtime"]),
        url=str(raw_url) if raw_url is not None else None,
        archive_name=str(entry["archive_name"]),
        executable_name=str(entry["executable_name"]),
        variant_folder_name=str(entry["variant_folder_name"]),
        sha256=digest,
        parts=tuple(parts),
    )


def _checksum_error(target_id: object = None) -> str:
    target_detail = f" for target '{target_id}'" if isinstance(target_id, str) and target_id else ""
    return (
        "Bootstrap manifest does not contain a valid 64-digit SHA-256 archive digest"
        f"{target_detail}. Refusing to acquire, extract, or launch the runtime. "
        "Use a valid release manifest generated for the same release, or provide a manual package "
        "with its verified digest."
    )


def _validate_sha256(value: object, *, target_id: object = None) -> str:
    if not isinstance(value, str):
        raise SystemExit(_checksum_error(target_id))

    digest = value.strip()
    if SHA256_PATTERN.fullmatch(digest) is None:
        raise SystemExit(_checksum_error(target_id))
    return digest.casefold()


def _validate_manifest_digests(manifest: object) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise SystemExit("Bootstrap manifest must be a JSON object")

    raw_assets = manifest.get("assets")
    if not isinstance(raw_assets, list):
        raise SystemExit("Bootstrap manifest is missing an 'assets' list")

    for entry in raw_assets:
        if not isinstance(entry, dict):
            raise SystemExit("Bootstrap manifest contains a non-object asset entry")
        _validate_sha256(entry.get("sha256"), target_id=entry.get("id"))
        raw_parts = entry.get("parts")
        if raw_parts is not None:
            if not isinstance(raw_parts, list) or not raw_parts:
                raise SystemExit("Bootstrap manifest contains invalid split parts")
            for part in raw_parts:
                if not isinstance(part, dict):
                    raise SystemExit("Bootstrap manifest contains an invalid split part")
                _validate_sha256(part.get("sha256"), target_id=entry.get("id"))

    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _safe_join(base_dir: Path, member_name: str) -> Path:
    candidate = (base_dir / member_name).resolve()
    if base_dir.resolve() not in [candidate, *candidate.parents]:
        raise SystemExit(f"Archive member escapes target directory: {member_name}")
    return candidate


def extract_archive(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path, "r") as archive:
            members = archive.infolist()

            for member in members:
                _safe_join(destination, member.filename)
                mode_bits = (member.external_attr >> 16) & 0o170000
                if mode_bits == 0o120000:
                    raise SystemExit(f"Unsupported archive member type: {member.filename}")

            for member in members:
                target = _safe_join(destination, member.filename)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member, "r") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        return

    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        directory_modes: list[tuple[Path, int]] = []

        for member in members:
            _safe_join(destination, member.name)
            if member.issym() or member.islnk() or member.isdev():
                raise SystemExit(f"Unsupported archive member type: {member.name}")

        for member in members:
            target = _safe_join(destination, member.name)

            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                directory_modes.append((target, member.mode & 0o777))
                continue

            if not member.isfile():
                raise SystemExit(f"Unsupported archive member type: {member.name}")

            extracted = archive.extractfile(member)
            if extracted is None:
                raise SystemExit(f"Unsupported archive member type: {member.name}")

            target.parent.mkdir(parents=True, exist_ok=True)
            with extracted, target.open("wb") as output:
                shutil.copyfileobj(extracted, output)
            target.chmod(member.mode & 0o777)

        for target, mode in sorted(directory_modes, key=lambda entry: len(entry[0].parts), reverse=True):
            target.chmod(mode)


def resolve_manifest_url(cli_manifest_url: str | None) -> str:
    if cli_manifest_url:
        return _normalize_manifest_location(cli_manifest_url)

    env_manifest = os.environ.get("SHOTSIEVE_BOOTSTRAP_MANIFEST_URL")
    if env_manifest:
        return _normalize_manifest_location(env_manifest)

    return DEFAULT_MANIFEST_URL


def _local_search_roots() -> list[Path]:
    roots: list[Path] = []

    if getattr(sys, "frozen", False):
        exe_path = Path(sys.executable).resolve()
        current_root = exe_path.parent
        for _ in range(3):
            roots.append(current_root)
            parent = current_root.parent
            if parent == current_root:
                break
            current_root = parent

    roots.append(Path.cwd().resolve())

    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        unique.append(root)
    return unique


def local_runtime_archive_candidates(archive_name: str) -> list[Path]:
    candidates: list[Path] = []
    for root in _local_search_roots():
        candidates.append(root / archive_name)
        candidates.append(root / "dist" / archive_name)

    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique.append(candidate)
    return unique


def find_local_runtime_archive(archive_name: str) -> Path | None:
    for candidate in local_runtime_archive_candidates(archive_name):
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _require_https_url(raw_url: object, *, label: str) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise SystemExit(f"{label} is invalid")
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme.casefold() != "https" or not parsed.netloc:
        raise SystemExit(f"{label} must use an 'https://' URL")
    return raw_url


def _normalize_manifest_location(raw_location: str) -> str:
    parsed = urllib.parse.urlparse(raw_location)
    scheme = parsed.scheme.casefold()
    if scheme == "http":
        raise SystemExit(
            f"Insecure 'http://' bootstrap manifest URL is not permitted: {raw_location}. "
            "Use 'https://' or a local 'file://' path."
        )
    if scheme == "https":
        if not parsed.netloc:
            raise SystemExit(f"Invalid 'https://' bootstrap manifest URL: {raw_location}.")
        return raw_location
    if scheme == "file":
        return raw_location

    is_windows_drive = (
        len(raw_location) >= 3
        and raw_location[0].isascii()
        and raw_location[0].isalpha()
        and raw_location[1] == ":"
        and raw_location[2] in {"\\", "/"}
    )
    if scheme and not is_windows_drive:
        raise SystemExit(
            f"Unsupported bootstrap manifest URL scheme '{scheme}': {raw_location}. "
            "Use 'https://' or a local 'file://' path."
        )

    path_candidate = Path(raw_location).expanduser().resolve()
    if path_candidate.exists():
        return path_candidate.as_uri()

    return raw_location


def _manifest_fetch_error_message(manifest_url: str, error: Exception) -> str:
    return (
        "Failed to load bootstrap manifest. "
        f"Source: {manifest_url}. "
        f"Error: {error}. "
        "Run with --manifest-url <url-or-file> (or SHOTSIEVE_BOOTSTRAP_MANIFEST_URL). "
        "For private repositories, set SHOTSIEVE_GITHUB_TOKEN or GITHUB_TOKEN with release-read access."
    )


def github_token() -> str | None:
    token = os.environ.get("SHOTSIEVE_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        token = token.strip()
    return token or None


_GITHUB_TOKEN_HOSTS = frozenset({
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
})


def _is_github_token_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.casefold() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = (parsed.hostname or "").casefold()
    if hostname not in _GITHUB_TOKEN_HOSTS:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    return port in {None, 443}


class _SafeGitHubRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed_new = urllib.parse.urlparse(newurl)
        if parsed_new.scheme.casefold() != "https":
            raise urllib.error.HTTPError(
                newurl,
                code,
                f"Refusing redirect to non-HTTPS URL scheme '{parsed_new.scheme}'",
                headers,
                fp,
            )
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if not _is_github_token_url(redirected.full_url):
            redirected.remove_header("Authorization")
        return redirected


def open_url(url: str):
    headers = {
        "User-Agent": "ShotSieve-Bootstrap/0.1",
    }

    token = github_token()
    if token and _is_github_token_url(url):
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_SafeGitHubRedirectHandler())
    return opener.open(request, timeout=DEFAULT_DOWNLOAD_TIMEOUT_SECONDS)


def _try_manifest_from_latest_release_api(manifest_url: str, *, status_code: int) -> dict[str, Any] | None:
    if status_code != 404:
        return None

    match = re.match(
        r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/releases/latest/download/bootstrap-manifest\.json$",
        manifest_url,
    )
    if not match:
        return None

    owner = match.group("owner")
    repo = match.group("repo")
    api_url = f"https://api.github.com/repos/{owner}/{repo}/releases/latest"

    try:
        with open_url(api_url) as response:
            release_payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None

    if not isinstance(release_payload, dict):
        return None

    raw_assets = release_payload.get("assets")
    if not isinstance(raw_assets, list):
        return None

    download_url_by_name: dict[str, str] = {}
    digest_by_name: dict[str, str | None] = {}
    for entry in raw_assets:
        if not isinstance(entry, dict):
            continue
        asset_name = entry.get("name")
        browser_download_url = entry.get("browser_download_url")
        if isinstance(asset_name, str) and isinstance(browser_download_url, str):
            parsed_download = urllib.parse.urlparse(browser_download_url)
            if parsed_download.scheme.casefold() != "https" or not parsed_download.netloc:
                continue
            download_url_by_name[asset_name] = browser_download_url
            digest_by_name[asset_name] = _github_release_asset_sha256(entry)

    release_tag = release_payload.get("tag_name")
    if not isinstance(release_tag, str) or not release_tag.strip():
        return None

    manifest_assets: list[dict[str, Any]] = []
    for target in runtime_pack_release_targets():
        asset_url = download_url_by_name.get(target.archiveName)
        if not asset_url:
            continue
        digest = digest_by_name.get(target.archiveName)
        if digest is None:
            return None
        manifest_assets.append(
            {
                "id": target.id,
                "platform": target.platform,
                "runtime": target.runtime,
                "archive_name": target.archiveName,
                "executable_name": target.executableName,
                "variant_folder_name": target.variantFolderName,
                "url": asset_url,
                "sha256": digest,
            }
        )

    if not manifest_assets:
        return None

    return {
        "version": 1,
        "repo": f"{owner}/{repo}",
        "release_tag": release_tag,
        "assets": manifest_assets,
    }


def _github_release_asset_sha256(entry: dict[str, Any]) -> str | None:
    digest = entry.get("digest")
    if not isinstance(digest, str):
        return None

    algorithm, separator, value = digest.partition(":")
    if separator != ":" or algorithm.casefold() != "sha256":
        return None
    return value


def _build_default_latest_manifest(repo: str) -> NoReturn:
    raise SystemExit(
        f"No checksummed release manifest with a valid 64-digit SHA-256 archive digest is available for '{repo}'. "
        "Refusing to acquire, extract, or launch the runtime. Use a valid release manifest generated "
        "for the same release, or provide a manual package with its verified digest."
    )


def _find_runtime_executable(install_dir: Path, asset: RuntimeAsset) -> Path:
    expected = install_dir / asset.variant_folder_name / asset.executable_name
    if expected.exists():
        return expected

    matches = list(install_dir.rglob(asset.executable_name))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(
            f"Runtime for target '{asset.id}' was extracted but executable '{asset.executable_name}' was not found"
        )
    raise SystemExit(
        f"Runtime for target '{asset.id}' has multiple '{asset.executable_name}' executables; cannot disambiguate"
    )


def _runtime_payload_files(install_dir: Path) -> list[Path]:
    metadata_names = {".asset-sha256", RUNTIME_MANIFEST_NAME}
    files: list[Path] = []
    for path in install_dir.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(install_dir)
        if len(relative.parts) == 1 and relative.name in metadata_names:
            continue
        files.append(path)
    return sorted(files, key=lambda path: path.relative_to(install_dir).as_posix())


def _write_runtime_manifest(install_dir: Path, asset: RuntimeAsset, archive_sha256: str) -> None:
    manifest = {
        "version": RUNTIME_MANIFEST_VERSION,
        "asset_id": asset.id,
        "archive_sha256": archive_sha256,
        "files": [
            {
                "path": path.relative_to(install_dir).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in _runtime_payload_files(install_dir)
        ],
    }
    (install_dir / RUNTIME_MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _valid_runtime_manifest_path(raw_path: object) -> PurePosixPath | None:
    if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path:
        return None
    path = PurePosixPath(raw_path)
    if path.is_absolute() or path == PurePosixPath(".") or ".." in path.parts:
        return None
    if path.as_posix() != raw_path:
        return None
    return path


def _runtime_manifest_is_valid(install_dir: Path, asset: RuntimeAsset, archive_sha256: str) -> bool:
    manifest_path = install_dir / RUNTIME_MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False

    if not isinstance(manifest, dict):
        return False
    if (
        manifest.get("version") != RUNTIME_MANIFEST_VERSION
        or manifest.get("asset_id") != asset.id
        or manifest.get("archive_sha256") != archive_sha256
    ):
        return False

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        return False

    expected_files: dict[PurePosixPath, tuple[int, str]] = {}
    for entry in raw_files:
        if not isinstance(entry, dict):
            return False
        relative = _valid_runtime_manifest_path(entry.get("path"))
        size = entry.get("size")
        digest = entry.get("sha256")
        if (
            relative is None
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or not isinstance(digest, str)
            or SHA256_PATTERN.fullmatch(digest) is None
            or relative in expected_files
        ):
            return False
        expected_files[relative] = (size, digest.casefold())

    try:
        install_root = install_dir.resolve()
        actual_paths = _runtime_payload_files(install_dir)
        if any(path.is_symlink() for path in install_dir.rglob("*")):
            return False
        actual_files = {
            path.relative_to(install_dir).as_posix(): path
            for path in actual_paths
            if install_root in path.resolve().parents
        }
    except (OSError, RuntimeError, ValueError):
        return False

    if set(expected_files) != {PurePosixPath(path) for path in actual_files}:
        return False

    for relative, (expected_size, expected_digest) in expected_files.items():
        path = actual_files[relative.as_posix()]
        try:
            if path.stat().st_size != expected_size or sha256_file(path) != expected_digest:
                return False
        except (OSError, RuntimeError):
            return False
    return True


def _frozen_colocated_runtime_executable(asset: RuntimeAsset) -> Path | None:
    if not getattr(sys, "frozen", False):
        return None

    launcher_dir = Path(sys.executable).resolve().parent
    candidate = launcher_dir / asset.executable_name
    if candidate.exists() and candidate.is_file():
        return candidate
    return None


def _download_archive_with_local_fallback(*, asset: RuntimeAsset, archive_path: Path) -> None:
    try:
        if asset.parts:
            with archive_path.open("wb") as handle:
                for part in asset.parts:
                    part_digest = hashlib.sha256()
                    with open_url(part.url) as response:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            part_digest.update(chunk)
                            handle.write(chunk)
                    if part_digest.hexdigest() != part.sha256:
                        raise SystemExit(
                            f"Downloaded release part hash mismatch for target '{asset.id}' "
                            f"and part '{part.archive_name}'."
                        )
        else:
            if not asset.url:
                raise SystemExit(f"Runtime asset '{asset.id}' has no archive URL or split parts.")
            with open_url(asset.url) as response:
                with archive_path.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
        return
    except SystemExit:
        if asset.parts:
            try:
                archive_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, ssl.SSLError, TimeoutError, OSError):
        try:
            archive_path.unlink(missing_ok=True)
        except OSError:
            pass
        local_archive = find_local_runtime_archive(asset.archive_name)
        if local_archive is not None:
            if local_archive.resolve() != archive_path.resolve():
                shutil.copy2(local_archive, archive_path)
            return

    local_candidates = ", ".join(str(path) for path in local_runtime_archive_candidates(asset.archive_name))
    source_url = asset.url or "multipart release assets"
    raise SystemExit(
        f"Failed to download runtime archive '{asset.archive_name}' for target '{asset.id}'. "
        f"URL: {source_url}. Also could not find a local fallback archive. "
        f"Local search paths: {local_candidates}. "
        "If this repository is private, set SHOTSIEVE_GITHUB_TOKEN or GITHUB_TOKEN with release-read access."
    )


def _runtime_backup_paths(installs_dir: Path, asset_id: str) -> list[Path]:
    return list(installs_dir.glob(f".{asset_id}.backup-*"))


def _recover_runtime_backup(install_dir: Path) -> None:
    backups = _runtime_backup_paths(install_dir.parent, install_dir.name)
    if not backups:
        return
    if install_dir.exists():
        for backup in backups:
            shutil.rmtree(backup, ignore_errors=True)
        return

    backup = max(backups, key=lambda path: path.stat().st_mtime)
    shutil.move(str(backup), str(install_dir))
    for stale_backup in backups:
        if stale_backup != backup:
            shutil.rmtree(stale_backup, ignore_errors=True)


def _publish_runtime_install(staged_dir: Path, install_dir: Path) -> None:
    backup_dir = install_dir.parent / f".{install_dir.name}.backup-{uuid4().hex}"
    if install_dir.exists():
        shutil.move(str(install_dir), str(backup_dir))
    try:
        shutil.move(str(staged_dir), str(install_dir))
    except BaseException:
        if install_dir.exists():
            shutil.rmtree(install_dir, ignore_errors=True)
        if backup_dir.exists():
            shutil.move(str(backup_dir), str(install_dir))
        raise
    if backup_dir.exists():
        # A cleanup failure leaves a recoverable backup beside the validated
        # install; it must not turn a successful publication into a failed one.
        shutil.rmtree(backup_dir, ignore_errors=True)


def ensure_runtime_asset(asset: RuntimeAsset, *, runtime_root: Path, force_refresh: bool = False) -> Path:
    if not force_refresh:
        colocated = _frozen_colocated_runtime_executable(asset)
        if colocated is not None:
            return colocated

    expected_sha256 = _validate_sha256(asset.sha256, target_id=asset.id)

    downloads_dir = runtime_root / "downloads"
    installs_dir = runtime_root / "installs"
    install_dir = installs_dir / asset.id
    _recover_runtime_backup(install_dir)
    marker_path = install_dir / ".asset-sha256"

    if not force_refresh and install_dir.exists() and marker_path.exists() and not marker_path.is_symlink():
        try:
            existing_hash = marker_path.read_text(encoding="utf-8").strip().casefold()
        except (OSError, UnicodeError):
            existing_hash = ""
        if existing_hash == expected_sha256 and _runtime_manifest_is_valid(install_dir, asset, expected_sha256):
            try:
                return _find_runtime_executable(install_dir, asset)
            except SystemExit:
                pass

    downloads_dir.mkdir(parents=True, exist_ok=True)
    installs_dir.mkdir(parents=True, exist_ok=True)

    archive_path = downloads_dir / asset.archive_name
    if force_refresh and archive_path.exists():
        archive_path.unlink()

    if not archive_path.exists():
        _download_archive_with_local_fallback(asset=asset, archive_path=archive_path)

    downloaded_hash = sha256_file(archive_path).strip().casefold()
    if downloaded_hash != expected_sha256:
        try:
            archive_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise SystemExit(
            f"Downloaded archive hash mismatch for target '{asset.id}'. Expected {expected_sha256}, got {downloaded_hash}."
        )

    with tempfile.TemporaryDirectory(prefix=f"shotsieve-bootstrap-{asset.id}-", dir=installs_dir) as temp_dir:
        temp_path = Path(temp_dir)
        extract_archive(archive_path, temp_path)
        _find_runtime_executable(temp_path, asset)
        _write_runtime_manifest(temp_path, asset, expected_sha256)
        (temp_path / ".asset-sha256").write_text(expected_sha256, encoding="utf-8")

        _publish_runtime_install(temp_path, install_dir)

    try:
        archive_path.unlink(missing_ok=True)
    except OSError:
        pass

    return _find_runtime_executable(install_dir, asset)
