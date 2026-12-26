from __future__ import annotations

from email.message import Message
import hashlib
import io
import json
import sys
import types
from pathlib import Path, PureWindowsPath
import tarfile
import urllib.error
from types import SimpleNamespace
from typing import Any
import warnings
import zipfile

import pytest

from shotsieve import bootstrap_assets as bootstrap_module
from shotsieve import bootstrap_sidecar as sidecar_module


@pytest.fixture(autouse=True)
def _allow_runtime_path_for_installer_unit_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    # These tests isolate pip/staging behavior in pytest's long temporary paths.
    # Real preflight and installer rejection are covered in test_runtime_path_preflight.
    monkeypatch.setattr(sidecar_module, "runtime_path_preflight", lambda *args, **kwargs: True)


def _new_module(name: str) -> Any:
    return types.ModuleType(name)


def _not_found_http_error(url: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url=url, code=404, msg="Not Found", hdrs=Message(), fp=None)


def test_ensure_runtime_asset_falls_back_to_local_archive_when_download_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_root = tmp_path / "local-build"
    build_root.mkdir(parents=True)
    archive_name = "ShotSieve-windows-nvidia-cuda-x64.zip"
    executable_name = "ShotSieve-NVIDIA-CUDA.exe"
    variant_folder = "ShotSieve-windows-nvidia-cuda"

    local_archive = build_root / archive_name
    with zipfile.ZipFile(local_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{variant_folder}/{executable_name}", "fake-binary")
    archive_sha256 = bootstrap_module.sha256_file(local_archive)

    monkeypatch.chdir(build_root)

    attempted_urls: list[str] = []

    def fake_open_url(url: str):
        attempted_urls.append(url)
        raise _not_found_http_error(url)

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)

    asset = bootstrap_module.RuntimeAsset(
        id="windows-nvidia-cuda",
        platform="windows",
        runtime="cuda",
        url="https://github.com/cfelicio/ShotSieve/releases/latest/download/ShotSieve-windows-nvidia-cuda-x64.zip",
        archive_name=archive_name,
        executable_name=executable_name,
        variant_folder_name=variant_folder,
        sha256=archive_sha256,
    )

    executable = bootstrap_module.ensure_runtime_asset(asset, runtime_root=tmp_path / "runtime")

    assert attempted_urls == [asset.url]
    assert executable.exists()
    assert executable.name == executable_name
    assert not (tmp_path / "runtime" / "downloads" / archive_name).exists()


def test_ensure_runtime_asset_validates_and_repairs_cached_runtime_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_root = tmp_path / "local-build"
    build_root.mkdir(parents=True)
    archive_name = "ShotSieve-windows-cpu-x64.zip"
    executable_name = "ShotSieve-CPU.exe"
    variant_folder = "ShotSieve-windows-cpu"
    support_path = f"{variant_folder}/runtime-support.bin"
    support_bytes = b"payload-123456"

    local_archive = build_root / archive_name
    with zipfile.ZipFile(local_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{variant_folder}/{executable_name}", "fake-binary")
        archive.writestr(support_path, support_bytes)
    archive_sha256 = bootstrap_module.sha256_file(local_archive)

    monkeypatch.chdir(build_root)
    attempted_urls: list[str] = []

    def fake_open_url(url: str):
        attempted_urls.append(url)
        raise _not_found_http_error(url)

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)

    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://example.invalid/ShotSieve-windows-cpu-x64.zip",
        archive_name=archive_name,
        executable_name=executable_name,
        variant_folder_name=variant_folder,
        sha256=archive_sha256,
    )
    runtime_root = tmp_path / "runtime"
    install_dir = runtime_root / "installs" / asset.id

    bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)
    manifest = json.loads((install_dir / bootstrap_module.RUNTIME_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["asset_id"] == asset.id
    assert {entry["path"] for entry in manifest["files"]} == {
        f"{variant_folder}/{executable_name}",
        support_path,
    }

    attempted_urls.clear()
    bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)
    assert attempted_urls == []

    (install_dir / support_path).write_bytes(b"payload-654321")
    bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)
    assert (install_dir / support_path).read_bytes() == support_bytes

    (install_dir / support_path).unlink()
    bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)
    assert (install_dir / support_path).read_bytes() == support_bytes

    unexpected_path = install_dir / "unexpected-runtime-file"
    unexpected_path.write_bytes(b"unexpected")
    bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)
    assert not unexpected_path.exists()
    assert len(attempted_urls) == 3


def test_download_archive_reassembles_verified_split_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    part_bytes = (b"first-part-", b"second-part")
    asset = bootstrap_module.RuntimeAsset(
        id="linux-amd-rocm",
        platform="linux",
        runtime="rocm",
        url=None,
        archive_name="ShotSieve-linux-amd-rocm-x64.tar.gz",
        executable_name="ShotSieve-AMD-ROCm",
        variant_folder_name="ShotSieve-linux-amd-rocm",
        sha256=hashlib.sha256(b"".join(part_bytes)).hexdigest(),
        parts=tuple(
            bootstrap_module.RuntimeAssetPart(
                archive_name=f"archive.part-{index:03d}",
                url=f"https://example.invalid/part-{index}",
                sha256=hashlib.sha256(part).hexdigest(),
            )
            for index, part in enumerate(part_bytes)
        ),
    )

    def fake_open_url(url: str):
        index = int(url.rsplit("-", 1)[-1])
        return io.BytesIO(part_bytes[index])

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)
    archive_path = tmp_path / "downloads" / asset.archive_name
    archive_path.parent.mkdir()

    bootstrap_module._download_archive_with_local_fallback(asset=asset, archive_path=archive_path)

    assert archive_path.read_bytes() == b"".join(part_bytes)


def test_ensure_runtime_asset_raises_when_download_fails_and_no_local_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://github.com/cfelicio/ShotSieve/releases/download/v0.1.0/ShotSieve-windows-cpu-x64.zip",
        archive_name="ShotSieve-windows-cpu-x64.zip",
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-windows-cpu",
        sha256="a" * 64,
    )

    def fake_open_url(url: str):
        raise _not_found_http_error(url)

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)

    with pytest.raises(SystemExit, match="Failed to download runtime archive"):
        bootstrap_module.ensure_runtime_asset(asset, runtime_root=tmp_path)


def test_ensure_runtime_asset_does_not_reuse_old_empty_marker_without_verified_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "runtime"
    install_dir = runtime_root / "installs" / "windows-nvidia-cuda"
    executable = install_dir / "ShotSieve-windows-nvidia-cuda" / "ShotSieve-NVIDIA-CUDA.exe"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_bytes(b"fake-runtime")
    (install_dir / ".asset-sha256").write_text("", encoding="utf-8")

    called_urls: list[str] = []

    def fake_open_url(url: str):
        called_urls.append(url)
        raise _not_found_http_error(url)

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)
    monkeypatch.setattr(bootstrap_module, "find_local_runtime_archive", lambda archive_name: None)

    asset = bootstrap_module.RuntimeAsset(
        id="windows-nvidia-cuda",
        platform="windows",
        runtime="cuda",
        url="https://example.invalid/ShotSieve-windows-nvidia-cuda-x64.zip",
        archive_name="ShotSieve-windows-nvidia-cuda-x64.zip",
        executable_name="ShotSieve-NVIDIA-CUDA.exe",
        variant_folder_name="ShotSieve-windows-nvidia-cuda",
        sha256="a" * 64,
    )

    with pytest.raises(SystemExit, match="Failed to download runtime archive"):
        bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)

    assert called_urls == [asset.url]


def test_ensure_runtime_asset_rejects_malformed_digest_before_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://example.invalid/runtime.zip",
        archive_name="runtime.zip",
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-windows-cpu",
        sha256="not-a-sha256",
    )
    monkeypatch.setattr(bootstrap_module, "open_url", lambda url: pytest.fail(f"downloaded {url}"))

    with pytest.raises(SystemExit, match="valid 64-digit SHA-256"):
        bootstrap_module.ensure_runtime_asset(asset, runtime_root=tmp_path)


def test_ensure_runtime_asset_rejects_mismatched_archive_before_extraction(
    tmp_path: Path,
) -> None:
    archive_name = "ShotSieve-windows-cpu-x64.zip"
    archive_path = tmp_path / "downloads" / archive_name
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ShotSieve-windows-cpu/ShotSieve-CPU.exe", "fake-binary")

    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://example.invalid/runtime.zip",
        archive_name=archive_name,
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-windows-cpu",
        sha256="b" * 64,
    )

    with pytest.raises(SystemExit, match="Downloaded archive hash mismatch"):
        bootstrap_module.ensure_runtime_asset(asset, runtime_root=tmp_path)

    assert not (tmp_path / "installs" / asset.id).exists()


def test_ensure_runtime_asset_does_not_publish_valid_archive_with_missing_executable(
    tmp_path: Path,
) -> None:
    archive_name = "ShotSieve-windows-cpu-x64.zip"
    archive_path = tmp_path / "downloads" / archive_name
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ShotSieve-windows-cpu/readme.txt", "not a launcher")

    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://example.invalid/runtime.zip",
        archive_name=archive_name,
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-windows-cpu",
        sha256=bootstrap_module.sha256_file(archive_path),
    )

    with pytest.raises(SystemExit, match="executable 'ShotSieve-CPU.exe' was not found"):
        bootstrap_module.ensure_runtime_asset(asset, runtime_root=tmp_path)

    assert not (tmp_path / "installs" / asset.id).exists()


def test_ensure_runtime_asset_prefers_colocated_frozen_runtime_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher_dir = tmp_path / "bootstrap-launcher-nvidia" / "ShotSieve"
    launcher_dir.mkdir(parents=True)
    launcher_exe = launcher_dir / "ShotSieve.exe"
    launcher_exe.write_bytes(b"bootstrap")

    runtime_exe = launcher_dir / "ShotSieve-NVIDIA-CUDA.exe"
    runtime_exe.write_bytes(b"runtime")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher_exe), raising=False)

    called_urls: list[str] = []

    def fake_open_url(url: str):
        called_urls.append(url)
        raise _not_found_http_error(url)

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)

    asset = bootstrap_module.RuntimeAsset(
        id="windows-nvidia-cuda",
        platform="windows",
        runtime="cuda",
        url="https://example.invalid/ShotSieve-windows-nvidia-cuda-x64.zip",
        archive_name="ShotSieve-windows-nvidia-cuda-x64.zip",
        executable_name="ShotSieve-NVIDIA-CUDA.exe",
        variant_folder_name="ShotSieve-windows-nvidia-cuda",
        sha256=None,
    )

    resolved = bootstrap_module.ensure_runtime_asset(asset, runtime_root=tmp_path / "runtime")

    assert resolved.resolve() == runtime_exe.resolve()
    assert called_urls == []


def test_extract_archive_rejects_tar_symlink_members(tmp_path: Path) -> None:
    archive_path = tmp_path / "malicious.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        link_info = tarfile.TarInfo("runtime/link")
        link_info.type = tarfile.SYMTYPE
        link_info.linkname = "../escape"
        archive.addfile(link_info)

    with pytest.raises(SystemExit, match="Unsupported archive member type"):
        bootstrap_module.extract_archive(archive_path, tmp_path / "out")


def test_extract_archive_accepts_regular_tar_files(tmp_path: Path) -> None:
    archive_path = tmp_path / "runtime.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        data = b"runtime-binary"
        file_info = tarfile.TarInfo("runtime/bin/shotsieve")
        file_info.size = len(data)
        archive.addfile(file_info, io.BytesIO(data))

    destination = tmp_path / "out"
    bootstrap_module.extract_archive(archive_path, destination)

    extracted = destination / "runtime" / "bin" / "shotsieve"
    assert extracted.exists()
    assert extracted.read_bytes() == b"runtime-binary"


def test_extract_archive_restores_safe_tar_permissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive_path = tmp_path / "runtime.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        directory = tarfile.TarInfo("runtime/bin")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o555
        archive.addfile(directory)

        executable = tarfile.TarInfo("runtime/bin/launcher")
        executable.mode = 0o755
        executable_data = b"launcher"
        executable.size = len(executable_data)
        archive.addfile(executable, io.BytesIO(executable_data))

        data_file = tarfile.TarInfo("runtime/config.ini")
        data_file.mode = 0o644
        data = b"config"
        data_file.size = len(data)
        archive.addfile(data_file, io.BytesIO(data))

    chmod_calls: dict[Path, int] = {}
    real_chmod = bootstrap_module.os.chmod

    def record_chmod(path, mode, *, dir_fd=None, follow_symlinks=True):
        chmod_calls[Path(path).resolve()] = mode
        return real_chmod(path, mode, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(bootstrap_module.os, "chmod", record_chmod)
    destination = tmp_path / "out"
    bootstrap_module.extract_archive(archive_path, destination)

    assert chmod_calls[(destination / "runtime" / "bin").resolve()] == 0o555
    assert chmod_calls[(destination / "runtime" / "bin" / "launcher").resolve()] == 0o755
    assert chmod_calls[(destination / "runtime" / "config.ini").resolve()] == 0o644


def test_runtime_publish_failure_restores_previous_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_root = tmp_path / "runtime"
    install_dir = runtime_root / "installs" / "windows-cpu"
    old_executable = install_dir / "ShotSieve-windows-cpu" / "ShotSieve-CPU.exe"
    old_executable.parent.mkdir(parents=True, exist_ok=True)
    old_executable.write_bytes(b"old-runtime")
    (install_dir / ".asset-sha256").write_text("b" * 64, encoding="utf-8")

    archive_name = "ShotSieve-windows-cpu-x64.zip"
    archive_path = runtime_root / "downloads" / archive_name
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ShotSieve-windows-cpu/ShotSieve-CPU.exe", "new-runtime")
    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://example.invalid/runtime.zip",
        archive_name=archive_name,
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-windows-cpu",
        sha256=bootstrap_module.sha256_file(archive_path),
    )

    real_move = bootstrap_module.shutil.move

    def fail_new_publish(source, destination):
        if Path(destination).resolve() == install_dir.resolve() and Path(source).name.startswith("shotsieve-bootstrap-"):
            raise OSError("simulated runtime publication failure")
        return real_move(source, destination)

    monkeypatch.setattr(bootstrap_module.shutil, "move", fail_new_publish)
    with pytest.raises(OSError, match="simulated runtime publication failure"):
        bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)

    assert old_executable.read_bytes() == b"old-runtime"
    assert (install_dir / ".asset-sha256").read_text(encoding="utf-8") == "b" * 64
    assert not list((runtime_root / "installs").glob(".windows-cpu.backup-*"))


def test_runtime_publish_recovery_restores_orphaned_backup(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    backup_dir = runtime_root / "installs" / ".windows-cpu.backup-crash"
    executable = backup_dir / "ShotSieve-windows-cpu" / "ShotSieve-CPU.exe"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_bytes(b"recovered-runtime")
    (backup_dir / ".asset-sha256").write_text("a" * 64, encoding="utf-8")
    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        url="https://example.invalid/runtime.zip",
        archive_name="ShotSieve-windows-cpu-x64.zip",
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-windows-cpu",
        sha256="a" * 64,
    )
    bootstrap_module._write_runtime_manifest(backup_dir, asset, "a" * 64)

    resolved = bootstrap_module.ensure_runtime_asset(asset, runtime_root=runtime_root)

    assert resolved.read_bytes() == b"recovered-runtime"
    assert not backup_dir.exists()


def test_install_torch_sidecar_uses_helper_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    installer_calls: list[tuple[str, Path, bool]] = []

    def fake_subprocess_install(*, operation: str, runtime: str, site_packages: Path, force_reinstall: bool, output_func=print):
        installer_calls.append((operation, site_packages, force_reinstall))
        return True

    monkeypatch.setattr(sidecar_module, "_run_sidecar_install_subprocess", fake_subprocess_install)

    installed = sidecar_module.install_torch_sidecar(runtime="cuda", site_packages=site_packages)

    assert installed is True
    assert installer_calls == [("torch", site_packages, False)]


def test_install_learned_iqa_sidecar_uses_helper_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    installer_calls: list[tuple[str, str, Path, bool]] = []

    def fake_subprocess_install(*, operation: str, runtime: str, site_packages: Path, force_reinstall: bool, output_func=print):
        installer_calls.append((operation, runtime, site_packages, force_reinstall))
        return True

    monkeypatch.setattr(sidecar_module, "_run_sidecar_install_subprocess", fake_subprocess_install)

    installed = sidecar_module.install_learned_iqa_sidecar(runtime="cuda", site_packages=site_packages)

    assert installed is True
    assert len(installer_calls) == 1
    assert installer_calls[0][0] == "learned-iqa"
    assert installer_calls[0][1] == "cuda"
    assert installer_calls[0][2] != site_packages
    assert len(installer_calls[0][2].name) < len(site_packages.name)
    assert installer_calls[0][3] is False


def test_install_learned_iqa_sidecar_replaces_old_tree_after_clean_staged_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir(parents=True)
    (site_packages / "torch").mkdir()
    (site_packages / "torch" / "__init__.py").write_text("torch", encoding="utf-8")
    (site_packages / "torchvision").mkdir()
    (site_packages / "torchvision" / "__init__.py").write_text("torchvision", encoding="utf-8")
    (site_packages / "transformers").mkdir()
    (site_packages / "transformers" / "stale-module.py").write_text("stale", encoding="utf-8")

    def fake_subprocess_install(*, operation: str, runtime: str, site_packages: Path, force_reinstall: bool, output_func=print):
        assert operation == "learned-iqa"
        assert runtime == "cuda"
        assert force_reinstall is True
        assert (site_packages / "torch" / "__init__.py").read_text(encoding="utf-8") == "torch"
        assert (site_packages / "torchvision" / "__init__.py").read_text(encoding="utf-8") == "torchvision"
        assert not (site_packages / "transformers" / "stale-module.py").exists()
        (site_packages / "pyiqa").mkdir(parents=True)
        (site_packages / "pyiqa" / "__init__.py").write_text("", encoding="utf-8")
        (site_packages / "transformers").mkdir()
        (site_packages / "transformers" / "fresh-module.py").write_text("fresh", encoding="utf-8")
        return True

    monkeypatch.setattr(sidecar_module, "_run_sidecar_install_subprocess", fake_subprocess_install)
    monkeypatch.setattr(
        sidecar_module,
        "_commit_staged_sidecar",
        lambda *_args, **_kwargs: pytest.fail("learned-IQA repair must not rename the live sidecar"),
    )

    installed = sidecar_module.install_learned_iqa_sidecar(
        runtime="cuda",
        site_packages=site_packages,
        force_reinstall=True,
    )

    assert installed is True
    assert not (site_packages / "transformers" / "stale-module.py").exists()
    assert (site_packages / "transformers" / "fresh-module.py").read_text(encoding="utf-8") == "fresh"
    state = json.loads((site_packages / ".shotsieve-runtime.json").read_text(encoding="utf-8"))
    assert state["plan"]["target_id"] == site_packages.name
    assert state["learned_iqa_complete"] is True


def test_learned_iqa_merge_preserves_loaded_runtime_entries(tmp_path: Path) -> None:
    site_packages = tmp_path / "windows-intel-xpu"
    staging_dir = tmp_path / ".staging"
    (site_packages / "torch" / "lib").mkdir(parents=True)
    (site_packages / "torch" / "lib" / "c10_xpu.dll").write_bytes(b"loaded-native-runtime")
    (site_packages / "Library" / "bin").mkdir(parents=True)
    (site_packages / "Library" / "bin" / "sycl9.dll").write_bytes(b"loaded-sycl-runtime")
    (site_packages / "_rocm_sdk_libraries" / "bin").mkdir(parents=True)
    (site_packages / "_rocm_sdk_libraries" / "bin" / "hipblas.dll").write_bytes(b"loaded-rocm-runtime")
    (site_packages / "nvidia" / "cuda_runtime" / "lib").mkdir(parents=True)
    (site_packages / "nvidia" / "cuda_runtime" / "lib" / "cudart64.dll").write_bytes(b"loaded-cuda-runtime")
    (site_packages / "transformers").mkdir()
    (site_packages / "transformers" / "stale.py").write_text("stale", encoding="utf-8")

    (staging_dir / "torch" / "lib").mkdir(parents=True)
    (staging_dir / "torch" / "lib" / "c10_xpu.dll").write_bytes(b"new-staged-runtime")
    (staging_dir / "Library" / "bin").mkdir(parents=True)
    (staging_dir / "Library" / "bin" / "sycl9.dll").write_bytes(b"new-staged-sycl-runtime")
    (staging_dir / "_rocm_sdk_libraries" / "bin").mkdir(parents=True)
    (staging_dir / "_rocm_sdk_libraries" / "bin" / "hipblas.dll").write_bytes(b"new-staged-rocm-runtime")
    (staging_dir / "nvidia" / "cuda_runtime" / "lib").mkdir(parents=True)
    (staging_dir / "nvidia" / "cuda_runtime" / "lib" / "cudart64.dll").write_bytes(b"new-staged-cuda-runtime")
    (staging_dir / "pyiqa").mkdir()
    (staging_dir / "pyiqa" / "__init__.py").write_text("", encoding="utf-8")
    (staging_dir / "transformers").mkdir()
    (staging_dir / "transformers" / "fresh.py").write_text("fresh", encoding="utf-8")

    sidecar_module._merge_staged_learned_iqa_sidecar(
        staging_dir=staging_dir,
        site_packages=site_packages,
        runtime="xpu",
    )

    assert (site_packages / "torch" / "lib" / "c10_xpu.dll").read_bytes() == b"loaded-native-runtime"
    assert (site_packages / "Library" / "bin" / "sycl9.dll").read_bytes() == b"loaded-sycl-runtime"
    assert (site_packages / "_rocm_sdk_libraries" / "bin" / "hipblas.dll").read_bytes() == b"loaded-rocm-runtime"
    assert (site_packages / "nvidia" / "cuda_runtime" / "lib" / "cudart64.dll").read_bytes() == b"loaded-cuda-runtime"
    assert not (site_packages / "transformers" / "stale.py").exists()
    assert (site_packages / "transformers" / "fresh.py").read_text(encoding="utf-8") == "fresh"
    assert (site_packages / "pyiqa" / "__init__.py").exists()


def test_learned_iqa_merge_rolls_back_after_live_package_purge_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "windows-intel-xpu"
    staging_dir = tmp_path / ".staging"
    (site_packages / "torch" / "lib").mkdir(parents=True)
    (site_packages / "torch" / "lib" / "c10_xpu.dll").write_bytes(b"loaded-native-runtime")
    (site_packages / "pyiqa").mkdir()
    (site_packages / "pyiqa" / "old.py").write_text("old-pyiqa", encoding="utf-8")
    (site_packages / "transformers").mkdir()
    (site_packages / "transformers" / "old.py").write_text("old-transformers", encoding="utf-8")
    (staging_dir / "pyiqa").mkdir(parents=True)
    (staging_dir / "pyiqa" / "fresh.py").write_text("fresh-pyiqa", encoding="utf-8")
    (staging_dir / "transformers").mkdir()
    (staging_dir / "transformers" / "fresh.py").write_text("fresh-transformers", encoding="utf-8")

    real_copytree = sidecar_module.shutil.copytree

    def fail_fresh_copy(source, destination, *args, **kwargs):
        if Path(source).resolve() == (staging_dir / "transformers").resolve():
            raise OSError("simulated learned package copy failure")
        return real_copytree(source, destination, *args, **kwargs)

    monkeypatch.setattr(sidecar_module.shutil, "copytree", fail_fresh_copy)
    with pytest.raises(OSError, match="simulated learned package copy failure"):
        sidecar_module._merge_staged_learned_iqa_sidecar(
            staging_dir=staging_dir,
            site_packages=site_packages,
            runtime="xpu",
        )

    assert (site_packages / "torch" / "lib" / "c10_xpu.dll").read_bytes() == b"loaded-native-runtime"
    assert (site_packages / "pyiqa" / "old.py").read_text(encoding="utf-8") == "old-pyiqa"
    assert (site_packages / "transformers" / "old.py").read_text(encoding="utf-8") == "old-transformers"
    assert not (site_packages / "pyiqa" / "fresh.py").exists()
    assert not list(tmp_path.glob(".windows-intel-xpu.learned-backup-*"))


def test_learned_iqa_merge_retains_backup_when_rollback_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "windows-intel-xpu"
    staging_dir = tmp_path / ".staging"
    (site_packages / "torch" / "lib").mkdir(parents=True)
    (site_packages / "torch" / "lib" / "c10_xpu.dll").write_bytes(b"loaded-native-runtime")
    (site_packages / "pyiqa").mkdir()
    (site_packages / "pyiqa" / "old.py").write_text("old-pyiqa", encoding="utf-8")
    (site_packages / "transformers").mkdir()
    (site_packages / "transformers" / "old.py").write_text("old-transformers", encoding="utf-8")
    (staging_dir / "pyiqa").mkdir(parents=True)
    (staging_dir / "pyiqa" / "fresh.py").write_text("fresh-pyiqa", encoding="utf-8")
    (staging_dir / "transformers").mkdir(parents=True)
    (staging_dir / "transformers" / "fresh.py").write_text("fresh-transformers", encoding="utf-8")

    real_copytree = sidecar_module.shutil.copytree

    def fail_forward_and_restore(source, destination, *args, **kwargs):
        source_path = Path(source).resolve()
        if source_path == (staging_dir / "transformers").resolve():
            raise OSError("simulated learned package copy failure")
        if source_path.name == "transformers" and source_path.parent.name.startswith(
            ".windows-intel-xpu.learned-backup-"
        ):
            raise OSError("simulated rollback copy failure")
        return real_copytree(source, destination, *args, **kwargs)

    monkeypatch.setattr(sidecar_module.shutil, "copytree", fail_forward_and_restore)
    with pytest.raises(RuntimeError, match="rollback failed") as exc_info:
        sidecar_module._merge_staged_learned_iqa_sidecar(
            staging_dir=staging_dir,
            site_packages=site_packages,
            runtime="xpu",
        )

    backups = list(tmp_path.glob(".windows-intel-xpu.learned-backup-*"))
    assert len(backups) == 1
    backup_dir = backups[0]
    assert (backup_dir / "pyiqa" / "old.py").read_text(encoding="utf-8") == "old-pyiqa"
    assert (backup_dir / "transformers" / "old.py").read_text(encoding="utf-8") == "old-transformers"
    assert str(backup_dir) in str(exc_info.value)
    assert "simulated learned package copy failure" in str(exc_info.value)
    assert "simulated rollback copy failure" in str(exc_info.value)
    assert (site_packages / "torch" / "lib" / "c10_xpu.dll").read_bytes() == b"loaded-native-runtime"


def test_prepare_learned_iqa_staging_skips_python_bytecode_caches(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    staging_dir = tmp_path / "staging"
    regular_package = source_dir / "networkx" / "algorithms" / "centrality" / "tests"
    regular_package.mkdir(parents=True)
    (regular_package / "test_centrality.py").write_text("source", encoding="utf-8")
    cache_dir = regular_package / "__pycache__"
    cache_dir.mkdir()
    (cache_dir / "test_centrality.cpython-314.pyc").write_bytes(b"bytecode")
    (source_dir / "stale-module.pyc").write_bytes(b"bytecode")

    sidecar_module._prepare_learned_iqa_staging(
        source_dir=source_dir,
        staging_dir=staging_dir,
        runtime="cuda",
    )

    assert (staging_dir / "networkx" / "algorithms" / "centrality" / "tests" / "test_centrality.py").read_text(encoding="utf-8") == "source"
    assert not (staging_dir / "networkx" / "algorithms" / "centrality" / "tests" / "__pycache__").exists()
    assert not (staging_dir / "stale-module.pyc").exists()


def test_sidecar_staging_directory_is_shorter_than_every_release_target(tmp_path: Path) -> None:
    target_ids = (
        "windows-cpu",
        "windows-nvidia-cuda",
        "windows-intel-xpu",
        "windows-amd-rocm",
        "linux-cpu",
        "linux-nvidia-cuda",
        "linux-intel-xpu",
        "linux-amd-rocm",
        "macos-cpu",
        "macos-apple-mps",
    )

    staging_dir = sidecar_module._create_sidecar_staging_dir(tmp_path)
    sidecar_root = (
        PureWindowsPath(r"C:\Users\tester\Downloads\windows-intel-xpu-preview-build")
        / "ShotSieve-windows-intel-xpu-x64"
        / "data"
        / "runtime"
        / "site-packages"
    )
    torch_header = (
        PureWindowsPath("torch")
        / "include"
        / "ATen"
        / "native"
        / "transformers"
        / "cuda"
        / "mem_eff_attention"
        / "epilogue"
        / "epilogue_thread_apply_logsumexp.h"
    )

    try:
        assert staging_dir.parent == tmp_path
        assert len(staging_dir.name) == 8
        assert all(len(staging_dir.name) < len(target_id) for target_id in target_ids)
        final_header_path = sidecar_root / "windows-intel-xpu" / torch_header
        short_staged_header_path = sidecar_root / staging_dir.name / torch_header
        long_staged_header_path = (
            sidecar_root
            / ".windows-intel-xpu.learned-install-7nf22g_2"
            / torch_header
        )
        assert len(str(short_staged_header_path)) < len(str(final_header_path)) < 260
        assert len(str(long_staged_header_path)) > 260
    finally:
        staging_dir.rmdir()


def test_run_sidecar_install_subprocess_uses_frozen_helper_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site packages"
    calls: list[dict[str, Any]] = []
    messages: list[str] = []

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return type("Completed", (), {"returncode": 0, "stdout": "installed\n", "stderr": ""})()

    monkeypatch.setattr(sidecar_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module.subprocess, "run", fake_run)

    installed = sidecar_module._run_sidecar_install_subprocess(
        operation="torch",
        runtime="xpu",
        site_packages=site_packages,
        force_reinstall=True,
        output_func=messages.append,
    )

    assert installed is True
    assert calls[0]["command"][0] == sys.executable
    assert calls[0]["command"][1:] == [
        sidecar_module.SIDECAR_INSTALL_COMMAND,
        "torch",
        "xpu",
        str(site_packages),
        "1",
    ]
    assert calls[0]["env"] is None
    assert calls[0]["capture_output"] is True
    assert messages == ["installed"]


def test_run_sidecar_install_subprocess_uses_source_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs})
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(sidecar_module.sys, "frozen", False, raising=False)
    monkeypatch.setattr(sidecar_module.subprocess, "run", fake_run)

    installed = sidecar_module._run_sidecar_install_subprocess(
        operation="learned-iqa",
        runtime="cpu",
        site_packages=tmp_path / "staging",
        force_reinstall=False,
    )

    assert installed is True
    assert calls[0]["command"][:3] == [
        sys.executable,
        "-m",
        "shotsieve.bootstrap_sidecar",
    ]
    assert calls[0]["command"][3] == sidecar_module.SIDECAR_INSTALL_COMMAND
    assert str(Path(sidecar_module.__file__).resolve().parent.parent) in calls[0]["env"]["PYTHONPATH"]


def test_dispatch_sidecar_install_command_runs_requested_installer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "staging"
    calls: list[tuple[str, str, Path, bool]] = []

    def fake_torch_install(*, runtime: str, site_packages: Path, force_reinstall: bool = False):
        calls.append(("torch", runtime, site_packages, force_reinstall))
        return True

    monkeypatch.setattr(sidecar_module, "_install_torch_sidecar_with_embedded_pip", fake_torch_install)
    command_args = [
        sidecar_module.SIDECAR_INSTALL_COMMAND,
        "torch",
        "xpu",
        str(site_packages),
        "1",
    ]

    exit_code = sidecar_module.dispatch_sidecar_install_command(command_args)

    assert exit_code == 0
    assert calls == [("torch", "xpu", site_packages, True)]


def test_embedded_install_learned_iqa_sidecar_installs_expected_packages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda path: True, raising=False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    assert captured_args
    flattened = " ".join(" ".join(args) for args in captured_args)
    assert "pyiqa" in flattened
    assert "icecream" in flattened
    assert "--index-url" not in flattened
    assert "download.pytorch.org" not in flattened


def test_embedded_install_learned_iqa_sidecar_installs_pyiqa_without_deps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda path: True, raising=False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    pyiqa_args = next(args for args in captured_args if any(arg.startswith("pyiqa==") for arg in args))
    assert "--no-deps" in pyiqa_args


def test_embedded_install_learned_iqa_sidecar_does_not_replace_loaded_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda path: True, raising=False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    requirements = {"timm==1.0.30", "openai-clip==1.0.1", "accelerate==1.15.0", "facexlib==0.3.0"}
    args_by_requirement = {
        requirement: args
        for args in captured_args
        for requirement in requirements
        if requirement in args
    }
    for requirement in ("timm==1.0.30", "openai-clip==1.0.1", "accelerate==1.15.0", "facexlib==0.3.0"):
        assert "--no-deps" in args_by_requirement[requirement]
    assert "--no-build-isolation" in args_by_requirement["openai-clip==1.0.1"]


def test_openai_clip_source_archive_installs_pure_python_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shotsieve import bootstrap_sidecar as sidecar_module

    archive_buffer = io.BytesIO()
    with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
        files = {
            "clip/__init__.py": b"from .clip import load\n",
            "clip/clip.py": b"def load(*args, **kwargs):\n    return None\n",
            "clip/bpe_simple_vocab_16e6.txt.gz": b"tokenizer-data",
        }
        for relative_name, content in files.items():
            member = tarfile.TarInfo(f"openai-clip-1.0.1/{relative_name}")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    archive_bytes = archive_buffer.getvalue()

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return archive_bytes

    monkeypatch.setattr(sidecar_module, "_OPENAI_CLIP_SOURCE_SHA256", hashlib.sha256(archive_bytes).hexdigest())
    monkeypatch.setattr(sidecar_module.urllib.request, "urlopen", lambda *_args, **_kwargs: _Response())

    sidecar_module._install_openai_clip_source(tmp_path)

    assert (tmp_path / "clip" / "__init__.py").read_bytes() == files["clip/__init__.py"]
    assert (tmp_path / "clip" / "bpe_simple_vocab_16e6.txt.gz").read_bytes() == files["clip/bpe_simple_vocab_16e6.txt.gz"]
    assert (tmp_path / "openai_clip-1.0.1.dist-info" / "METADATA").read_text(encoding="utf-8").startswith(
        "Metadata-Version: 2.1\nName: openai-clip\nVersion: 1.0.1\n"
    )


def test_frozen_amd_install_uses_bundled_selector_wheel_and_stable_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_args: list[list[str]] = []

    def fake_pip_main(args):
        captured_args.append(list(args))
        return 0

    monkeypatch.setattr(sidecar_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module, "_load_embedded_pip_main", lambda: fake_pip_main)
    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: None)
    monkeypatch.setattr(sidecar_module, "_patch_pip_scriptmaker_for_embedded_install", lambda: None)
    monkeypatch.setattr(sidecar_module, "path_has_torch", lambda _path: True)

    target_id = "windows-amd-rocm"
    runtime_root = tmp_path / "portable" / "data" / "runtime"
    site_packages = runtime_root / "site-packages" / target_id
    selector_wheel_dir = runtime_root / "wheels"
    selector_wheel_dir.mkdir(parents=True)
    selector_wheel = selector_wheel_dir / "rocm-10.0.0-py3-none-any.whl"
    selector_wheel.write_bytes(b"built-selector-wheel")

    installed = sidecar_module._install_torch_sidecar_with_embedded_pip(
        runtime="rocm",
        site_packages=site_packages,
    )

    assert installed is True
    assert len(captured_args) == 1
    args_text = " ".join(captured_args[0])
    assert str(selector_wheel) in args_text
    assert "torch[device-gfx1103]==2.13.0+rocm10.0.0" in args_text
    assert "torchvision[device-gfx1103]==0.28.0+rocm10.0.0" in args_text
    assert "https://stable.repo.amd.com/rocm/whl-next/" in args_text
    assert "--only-binary=rocm" in args_text
    assert str(selector_wheel_dir) in args_text


def test_frozen_amd_install_uses_packaged_selector_with_custom_data_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_args: list[list[str]] = []

    def fake_pip_main(args):
        captured_args.append(list(args))
        return 0

    executable = tmp_path / "ShotSieve-AMD-ROCm"
    executable.write_bytes(b"launcher")
    packaged_wheel_dir = tmp_path / "data" / "runtime" / "wheels"
    packaged_wheel_dir.mkdir(parents=True)
    packaged_wheel = packaged_wheel_dir / "rocm-10.0.0-py3-none-any.whl"
    packaged_wheel.write_bytes(b"packaged-selector-wheel")

    monkeypatch.setattr(sidecar_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module.sys, "executable", str(executable), raising=False)
    monkeypatch.setattr(sidecar_module, "_load_embedded_pip_main", lambda: fake_pip_main)
    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: None)
    monkeypatch.setattr(sidecar_module, "_patch_pip_scriptmaker_for_embedded_install", lambda: None)
    monkeypatch.setattr(sidecar_module, "path_has_torch", lambda _path: True)

    smoke_site_packages = tmp_path / "runtime-smoke-data" / "runtime" / "site-packages" / "windows-amd-rocm"
    installed = sidecar_module._install_torch_sidecar_with_embedded_pip(
        runtime="rocm",
        site_packages=smoke_site_packages,
    )

    assert installed is True
    assert len(captured_args) == 1
    assert str(packaged_wheel) in " ".join(captured_args[0])


def test_frozen_amd_install_fails_cleanly_without_selector_wheel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pip_called = False

    def fail_if_pip_is_called(_args):
        nonlocal pip_called
        pip_called = True
        raise AssertionError("ROCm 10 install requires its bundled selector wheel")

    messages: list[str] = []
    monkeypatch.setattr(sidecar_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module, "_load_embedded_pip_main", lambda: fail_if_pip_is_called)
    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: None)
    monkeypatch.setattr(sidecar_module, "_patch_pip_scriptmaker_for_embedded_install", lambda: None)

    site_packages = (
        tmp_path / "portable" / "data" / "runtime" / "site-packages"
        / "windows-amd-rocm"
    )
    installed = sidecar_module._install_torch_sidecar_with_embedded_pip(
        runtime="rocm",
        site_packages=site_packages,
        output_func=messages.append,
    )

    assert installed is False
    assert pip_called is False
    assert any("selector wheel is missing or ambiguous" in message for message in messages)


def test_frozen_learned_iqa_install_uses_openai_clip_source_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shotsieve import bootstrap_sidecar as sidecar_module

    calls: list[Path] = []

    def fake_source_install(site_packages: Path) -> None:
        calls.append(site_packages)

    def fail_if_pip_is_called(_args):
        raise AssertionError("frozen openai-clip install should not invoke pip")

    monkeypatch.setattr(sidecar_module.sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module, "_install_openai_clip_source", fake_source_install)
    monkeypatch.setattr(sidecar_module, "_load_embedded_pip_main", lambda: fail_if_pip_is_called)
    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: None)
    monkeypatch.setattr(sidecar_module, "_patch_pip_scriptmaker_for_embedded_install", lambda: None)
    monkeypatch.setattr(sidecar_module, "_learned_iqa_packages_for_runtime", lambda _runtime: ["openai-clip==1.0.1"])
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda _path: True)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=tmp_path,
    )

    assert installed is True
    assert calls == [tmp_path]


def test_learned_iqa_packages_keep_huggingface_hub_pinned() -> None:
    packages = sidecar_module._learned_iqa_packages_for_runtime("cpu")
    hub_requirements = [
        package
        for package in packages
        if package.split("==", 1)[0].casefold() == "huggingface-hub"
    ]

    assert hub_requirements == ["huggingface-hub==1.33.0"]


def test_embedded_install_learned_iqa_sidecar_installs_opencv_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda path: True, raising=False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    flattened = " ".join(" ".join(args) for args in captured_args)
    assert "opencv-python-headless" in flattened


def test_embedded_install_learned_iqa_sidecar_installs_pyyaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda path: True, raising=False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    flattened = " ".join(" ".join(args) for args in captured_args)
    assert "pyyaml" in flattened


def test_embedded_install_learned_iqa_sidecar_installs_sympy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda path: True, raising=False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    flattened = " ".join(" ".join(args) for args in captured_args)
    assert "sympy" in flattened


def test_embedded_install_learned_iqa_sidecar_reports_actual_pyiqa_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    messages: list[str] = []

    def fake_pip_main(args):
        if any(str(arg).startswith("pyiqa==") for arg in args):
            return 2
        return 0

    monkeypatch.setattr(sidecar_module, "_load_embedded_pip_main", lambda: fake_pip_main)
    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: None)
    monkeypatch.setattr(sidecar_module, "_patch_pip_scriptmaker_for_embedded_install", lambda: None)
    monkeypatch.setattr(sidecar_module, "_learned_iqa_packages_for_runtime", lambda _runtime: ["pyiqa==0.1.16"])
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda _path: False)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cpu",
        site_packages=site_packages,
        output_func=messages.append,
    )

    assert installed is False
    assert any("step 'pyiqa' failed with exit code 2" in message for message in messages)


def test_embedded_install_learned_iqa_sidecar_skips_pyiqa_in_secondary_dependency_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    messages: list[str] = []

    def fake_pip_main(args):
        if any(str(arg).startswith("pyiqa==") for arg in args):
            return 2
        if any(str(arg).startswith("timm==") for arg in args):
            return 3
        return 0

    monkeypatch.setattr(sidecar_module, "_load_embedded_pip_main", lambda: fake_pip_main)
    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: None)
    monkeypatch.setattr(sidecar_module, "_patch_pip_scriptmaker_for_embedded_install", lambda: None)
    monkeypatch.setattr(
        sidecar_module,
        "_learned_iqa_packages_for_runtime",
        lambda _runtime: ["pyiqa==0.1.16", "timm==1.0.30"],
    )
    monkeypatch.setattr(sidecar_module, "path_has_pyiqa", lambda _path: True)

    installed = sidecar_module._install_learned_iqa_sidecar_with_embedded_pip(
        runtime="cpu",
        site_packages=site_packages,
        output_func=messages.append,
    )

    assert installed is True
    assert not any("Dependency 'pyiqa" in message for message in messages)
    assert any("Dependency 'timm==1.0.30' installation failed with exit code 3" in message for message in messages)


def test_patch_distlib_finder_for_frozen_registers_loader_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_resources_module = _new_module("pip._vendor.distlib.resources")
    fake_resources_module._finder_registry = {}

    class FakeResourceFinder:
        pass

    fake_resources_module.ResourceFinder = FakeResourceFinder
    register_calls: list[tuple[type, object]] = []

    def fake_register_finder(loader_type: type, finder: object) -> None:
        register_calls.append((loader_type, finder))

    fake_resources_module.register_finder = fake_register_finder

    class FakeLoader:
        pass

    fake_distlib_module = _new_module("pip._vendor.distlib")
    fake_distlib_module.__loader__ = FakeLoader()

    def fake_import_module(name: str):
        if name == "pip._vendor.distlib.resources":
            return fake_resources_module
        if name == "pip._vendor.distlib":
            return fake_distlib_module
        raise ImportError(name)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module.importlib, "import_module", fake_import_module)

    sidecar_module._patch_distlib_finder_for_frozen()

    assert register_calls
    registered_types = {loader_type for loader_type, _ in register_calls}
    assert FakeLoader in registered_types
    assert all(finder is FakeResourceFinder for _loader_type, finder in register_calls)


def test_patch_distlib_finder_for_frozen_suppresses_distutils_warning_during_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_resources_module = _new_module("pip._vendor.distlib.resources")
    fake_resources_module._finder_registry = {}

    class FakeResourceFinder:
        pass

    fake_resources_module.ResourceFinder = FakeResourceFinder
    fake_resources_module.register_finder = lambda *_args, **_kwargs: None

    class FakeLoader:
        pass

    fake_distlib_module = _new_module("pip._vendor.distlib")
    fake_distlib_module.__loader__ = FakeLoader()

    def fake_import_module(name: str):
        if name in {"pip._vendor.distlib.resources", "pip._vendor.distlib"}:
            warnings.warn(
                "Setuptools is replacing distutils. Support for replacing an already imported distutils is deprecated.",
                UserWarning,
                stacklevel=1,
            )
            return fake_resources_module if name.endswith("resources") else fake_distlib_module
        raise ImportError(name)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module.importlib, "import_module", fake_import_module)
    monkeypatch.setattr(sidecar_module.importlib.util, "find_spec", lambda name: None)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        sidecar_module._patch_distlib_finder_for_frozen()

    assert recorded == []


def test_patch_distlib_finder_for_frozen_registers_spec_loader_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_resources_module = _new_module("pip._vendor.distlib.resources")
    fake_resources_module._finder_registry = {}

    class FakeResourceFinder:
        pass

    fake_resources_module.ResourceFinder = FakeResourceFinder
    register_calls: list[tuple[type, object]] = []

    def fake_register_finder(loader_type: type, finder: object) -> None:
        register_calls.append((loader_type, finder))

    fake_resources_module.register_finder = fake_register_finder

    class DistlibLoader:
        pass

    class SpecLoader:
        pass

    fake_distlib_module = _new_module("pip._vendor.distlib")
    fake_distlib_module.__loader__ = DistlibLoader()

    def fake_import_module(name: str):
        if name == "pip._vendor.distlib.resources":
            return fake_resources_module
        if name == "pip._vendor.distlib":
            return fake_distlib_module
        raise ImportError(name)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module.importlib, "import_module", fake_import_module)
    monkeypatch.setattr(
        sidecar_module.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(loader=SpecLoader()),
    )

    sidecar_module._patch_distlib_finder_for_frozen()

    registered_types = {loader_type for loader_type, _ in register_calls}
    assert DistlibLoader in registered_types
    assert SpecLoader in registered_types


def test_patch_distlib_finder_for_frozen_wraps_finder_with_resource_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_resources_module = _new_module("pip._vendor.distlib.resources")
    fake_resources_module._finder_registry = {}

    class FakeDistlibException(Exception):
        pass

    class FakeResourceFinder:
        def __init__(self, package: str):
            self.package = package

    def fake_finder(_package: str):
        raise FakeDistlibException("missing finder")

    fake_resources_module.DistlibException = FakeDistlibException
    fake_resources_module.ResourceFinder = FakeResourceFinder
    fake_resources_module.finder = fake_finder
    fake_resources_module.register_finder = lambda *_args, **_kwargs: None

    class DistlibLoader:
        pass

    fake_distlib_module = _new_module("pip._vendor.distlib")
    fake_distlib_module.__loader__ = DistlibLoader()

    def fake_import_module(name: str):
        if name == "pip._vendor.distlib.resources":
            return fake_resources_module
        if name == "pip._vendor.distlib":
            return fake_distlib_module
        raise ImportError(name)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sidecar_module.importlib, "import_module", fake_import_module)
    monkeypatch.setattr(
        sidecar_module.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(loader=DistlibLoader()),
    )

    sidecar_module._patch_distlib_finder_for_frozen()

    resolved = fake_resources_module.finder("pip._vendor.distlib")
    assert isinstance(resolved, FakeResourceFinder)
    assert resolved.package == "pip._vendor.distlib"


def test_embedded_install_torch_sidecar_calls_distlib_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    patch_calls: list[bool] = []

    monkeypatch.setattr(sidecar_module, "_patch_distlib_finder_for_frozen", lambda: patch_calls.append(True))

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_torch", lambda path: True)

    installed = sidecar_module._install_torch_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    assert patch_calls == [True]


def test_embedded_install_torch_sidecar_allows_xpu_native_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    captured_args: list[list[str]] = []

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        captured_args.append(list(args))
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_torch", lambda path: True)

    installed = sidecar_module._install_torch_sidecar_with_embedded_pip(
        runtime="xpu",
        site_packages=site_packages,
    )

    assert installed is True
    assert captured_args
    xpu_args = captured_args[0]
    assert "--no-deps" not in xpu_args
    assert "torch==2.14.0+xpu" in xpu_args
    assert "torchvision==0.29.0+xpu" in xpu_args
    assert "https://download.pytorch.org/whl/xpu" in xpu_args


def test_patch_pip_scriptmaker_for_embedded_install_disables_launchers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_wheel_module = _new_module("pip._internal.operations.install.wheel")
    original_import_module = sidecar_module.importlib.import_module

    class FakePipScriptMaker:
        def __init__(self, *args, **kwargs):
            self.add_launchers = True

    fake_wheel_module.PipScriptMaker = FakePipScriptMaker

    def fake_import_module(name: str):
        if name == "pip._internal.operations.install.wheel":
            return fake_wheel_module
        return original_import_module(name)

    monkeypatch.setattr(sidecar_module.importlib, "import_module", fake_import_module)

    sidecar_module._patch_pip_scriptmaker_for_embedded_install()

    maker = FakePipScriptMaker()
    assert maker.add_launchers is False


def test_patch_pip_scriptmaker_for_embedded_install_suppresses_distutils_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_wheel_module = _new_module("pip._internal.operations.install.wheel")

    class FakePipScriptMaker:
        def __init__(self, *args, **kwargs):
            self.add_launchers = True

    fake_wheel_module.PipScriptMaker = FakePipScriptMaker

    def fake_import_module(name: str):
        if name != "pip._internal.operations.install.wheel":
            raise ImportError(name)
        warnings.warn(
            "Setuptools is replacing distutils. Support for replacing an already imported distutils is deprecated.",
            UserWarning,
            stacklevel=1,
        )
        return fake_wheel_module

    monkeypatch.setattr(sidecar_module.importlib, "import_module", fake_import_module)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        sidecar_module._patch_pip_scriptmaker_for_embedded_install()

    assert recorded == []


def test_embedded_install_torch_sidecar_calls_scriptmaker_patch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    site_packages = tmp_path / "site-packages"
    patch_calls: list[bool] = []

    monkeypatch.setattr(
        sidecar_module,
        "_patch_pip_scriptmaker_for_embedded_install",
        lambda: patch_calls.append(True),
    )

    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        return 0

    fake_pip_main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "pip._internal.cli.main", fake_pip_main_module)
    monkeypatch.setattr(sidecar_module, "path_has_torch", lambda path: True)

    installed = sidecar_module._install_torch_sidecar_with_embedded_pip(
        runtime="cuda",
        site_packages=site_packages,
    )

    assert installed is True
    assert patch_calls == [True]
