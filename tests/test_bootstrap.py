from __future__ import annotations

from email.message import Message
import io
import json
import os
import sys
import types
from pathlib import Path
import urllib.error
from typing import Any
import warnings

import pytest

from shotsieve import bootstrap as bootstrap_launcher
from shotsieve import bootstrap_assets as bootstrap_module
from shotsieve import bootstrap_sidecar
from shotsieve import runtime_support


def _new_module(name: str) -> Any:
    return types.ModuleType(name)


def _not_found_http_error(url: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url=url, code=404, msg="Not Found", hdrs=Message(), fp=None)


def test_coerce_pip_main_return_code_handles_none_int_and_unexpected_values() -> None:
    assert bootstrap_sidecar._coerce_pip_main_return_code(None) == 0
    assert bootstrap_sidecar._coerce_pip_main_return_code(3) == 3
    assert bootstrap_sidecar._coerce_pip_main_return_code(object()) == 1


def test_runtime_sidecar_dll_paths_include_target_library_bin_and_torch_lib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = tmp_path / "windows-intel-xpu"
    library_bin = sidecar / "Library" / "bin"
    torch_lib = sidecar / "torch" / "lib"
    rocm_core_bin = sidecar / "_rocm_sdk_core" / "bin"
    rocm_libraries_bin = sidecar / "_rocm_sdk_libraries" / "bin"
    library_bin.mkdir(parents=True)
    torch_lib.mkdir(parents=True)
    rocm_core_bin.mkdir(parents=True)
    rocm_libraries_bin.mkdir(parents=True)
    monkeypatch.setattr(runtime_support.sys, "platform", "win32")

    existing = os.pathsep.join(["existing-a", str(torch_lib), "existing-b"])
    composed = runtime_support.compose_runtime_dll_path(existing=existing, sidecar_path=sidecar)

    parts = composed.split(os.pathsep)
    assert parts[:3] == [str(sidecar.resolve()), str(library_bin.resolve()), str(torch_lib.resolve())]
    assert parts.count(str(torch_lib)) == 1
    assert str(rocm_core_bin.resolve()) in parts
    assert str(rocm_libraries_bin.resolve()) in parts
    assert parts[-2:] == ["existing-a", "existing-b"]


def test_linux_runtime_sidecar_paths_include_cuda_vendor_libraries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = tmp_path / "linux-nvidia-cuda"
    torch_lib = sidecar / "torch" / "lib"
    cuda_lib = sidecar / "nvidia" / "cublas" / "lib"
    torch_lib.mkdir(parents=True)
    cuda_lib.mkdir(parents=True)
    monkeypatch.setattr(runtime_support.sys, "platform", "linux")

    existing = os.pathsep.join(["existing-a", str(cuda_lib), "existing-b"])
    composed = runtime_support.compose_runtime_library_path(
        existing=existing, sidecar_path=sidecar,
    )

    parts = composed.split(os.pathsep)
    assert parts[:3] == [str(sidecar.resolve()), str(torch_lib.resolve()), str(cuda_lib.resolve())]
    assert parts.count(str(cuda_lib)) == 1
    assert parts[-2:] == ["existing-a", "existing-b"]


@pytest.mark.parametrize("supports_dll_directory", [False, True])
def test_direct_sidecar_activation_updates_path_for_native_loadlibrary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supports_dll_directory: bool,
) -> None:
    sidecar = tmp_path / "windows-intel-xpu"
    native = sidecar / "Library" / "bin"
    native.mkdir(parents=True)
    (sidecar / "torch" / "lib").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(runtime_support.sys, "platform", "win32")
    monkeypatch.setattr(runtime_support, "_WINDOWS_DLL_DIRECTORY_HANDLES", {})
    monkeypatch.setenv("PATH", "original-search-path")
    monkeypatch.setattr(
        runtime_support.os, "add_dll_directory",
        (lambda path: calls.append(path) or object()) if supports_dll_directory else None,
        raising=False,
    )

    runtime_support.prepare_runtime_dll_search_path(sidecar)
    runtime_support.prepare_runtime_dll_search_path(sidecar)

    parts = os.environ["PATH"].split(os.pathsep)
    assert parts.count(str(native.resolve())) == 1
    assert parts[-1] == "original-search-path"
    assert calls.count(str(native.resolve())) == int(supports_dll_directory)


def test_direct_linux_sidecar_activation_updates_ld_library_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = tmp_path / "linux-nvidia-cuda"
    native = sidecar / "nvidia" / "cuda_runtime" / "lib"
    native.mkdir(parents=True)
    (sidecar / "torch" / "lib").mkdir(parents=True)
    monkeypatch.setattr(runtime_support.sys, "platform", "linux")
    monkeypatch.setenv("LD_LIBRARY_PATH", "original-search-path")

    runtime_support.prepare_runtime_dll_search_path(sidecar)
    runtime_support.prepare_runtime_dll_search_path(sidecar)

    parts = os.environ["LD_LIBRARY_PATH"].split(os.pathsep)
    assert parts.count(str(native.resolve())) == 1
    assert parts[-1] == "original-search-path"


def test_select_runtime_target_prefers_nvidia_cuda_on_windows_and_linux() -> None:
    assert bootstrap_module.select_runtime_target(system_name="Windows", machine_name="AMD64", has_nvidia=True) == "windows-nvidia-cuda"
    assert bootstrap_module.select_runtime_target(system_name="Linux", machine_name="x86_64", has_nvidia=True) == "linux-nvidia-cuda"


def test_select_runtime_target_prefers_mps_on_apple_silicon() -> None:
    assert bootstrap_module.select_runtime_target(system_name="Darwin", machine_name="arm64", has_nvidia=False) == "macos-apple-mps"


def test_select_runtime_target_falls_back_to_cpu_when_no_accelerator() -> None:
    assert bootstrap_module.select_runtime_target(system_name="Windows", machine_name="AMD64", has_nvidia=False) == "windows-cpu"
    assert bootstrap_module.select_runtime_target(system_name="Linux", machine_name="x86_64", has_nvidia=False) == "linux-cpu"


def test_select_runtime_target_rejects_intel_macos_packaged_runtime() -> None:
    with pytest.raises(SystemExit, match="Apple Silicon.*Intel macOS"):
        bootstrap_module.select_runtime_target(system_name="Darwin", machine_name="x86_64", has_nvidia=False)


def test_validate_runtime_target_rejects_explicit_macos_target_on_intel() -> None:
    with pytest.raises(SystemExit, match="Apple Silicon.*Intel macOS"):
        bootstrap_module.validate_runtime_target_for_host(
            target_id="macos-cpu",
            system_name="Darwin",
            machine_name="x86_64",
        )


def test_validate_runtime_target_allows_arm64_macos_targets_on_apple_silicon() -> None:
    bootstrap_module.validate_runtime_target_for_host(
        target_id="macos-cpu",
        system_name="Darwin",
        machine_name="arm64",
    )


def test_build_plan_rejects_explicit_macos_target_before_manifest_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bootstrap_launcher.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bootstrap_launcher.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(bootstrap_launcher, "fetch_manifest", lambda _url: pytest.fail("manifest fetch should not run"))

    args = bootstrap_launcher.build_parser().parse_args(["--target", "macos-cpu"])
    with pytest.raises(SystemExit, match="Apple Silicon.*Intel macOS"):
        bootstrap_launcher.build_plan(args)


def test_select_manifest_asset_returns_target_entry() -> None:
    manifest = {
        "assets": [
            {"id": "windows-cpu", "archive_name": "ShotSieve-windows-cpu-x64.zip"},
            {"id": "linux-nvidia-cuda", "archive_name": "ShotSieve-linux-nvidia-cuda-x64.tar.gz"},
        ]
    }

    asset = bootstrap_module.select_manifest_asset(manifest, "linux-nvidia-cuda")

    assert asset["id"] == "linux-nvidia-cuda"
    assert asset["archive_name"] == "ShotSieve-linux-nvidia-cuda-x64.tar.gz"


def test_select_manifest_asset_rejects_a_legacy_target_manifest() -> None:
    manifest = {
        "assets": [
            {"id": "linux-nvidia", "archive_name": "ShotSieve-linux-nvidia-x64.tar.gz"},
        ]
    }

    with pytest.raises(SystemExit, match="does not include target"):
        bootstrap_module.select_manifest_asset(manifest, "linux-nvidia-cuda")


def test_parse_runtime_asset_accepts_verified_split_parts() -> None:
    entry = {
        "id": "linux-amd-rocm",
        "platform": "linux",
        "runtime": "rocm",
        "archive_name": "ShotSieve-linux-amd-rocm-x64.tar.gz",
        "executable_name": "ShotSieve-AMD-ROCm",
        "variant_folder_name": "ShotSieve-linux-amd-rocm",
        "sha256": "a" * 64,
        "parts": [
            {
                "archive_name": "ShotSieve-linux-amd-rocm-x64.tar.gz.part-000",
                "url": "https://example.invalid/part-000",
                "sha256": "b" * 64,
            }
        ],
    }

    asset = bootstrap_module.parse_runtime_asset(entry)

    assert asset.url is None
    assert len(asset.parts) == 1
    assert asset.parts[0].archive_name.endswith("part-000")


def test_default_manifest_url_targets_latest_release_asset() -> None:
    assert bootstrap_module.DEFAULT_MANIFEST_URL.endswith("/releases/latest/download/bootstrap-manifest.json")


def test_default_runtime_root_uses_internal_folder_for_frozen_launcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    appdata_runtime = tmp_path / "appdata" / "ShotSieve" / "runtime"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))

    launcher_dir = tmp_path / "bootstrap-launcher-nvidia" / "ShotSieve"
    launcher_dir.mkdir(parents=True)
    launcher_exe = launcher_dir / "ShotSieve.exe"
    launcher_exe.write_bytes(b"launcher")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(launcher_exe), raising=False)

    runtime_root = bootstrap_module.default_runtime_root()

    assert runtime_root == (launcher_dir / "runtime").resolve()
    assert runtime_root != appdata_runtime.resolve()


def test_default_runtime_root_prefers_repo_local_data_runtime_for_source_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    appdata_runtime = tmp_path / "appdata" / "ShotSieve" / "runtime"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))

    project_root = tmp_path / "shotsieve-src"
    module_path = project_root / "src" / "shotsieve" / "bootstrap_assets.py"
    module_path.parent.mkdir(parents=True)
    module_path.write_text("# source module\n", encoding="utf-8")
    (project_root / "src" / "shotsieve" / "__init__.py").write_text("", encoding="utf-8")
    (project_root / "pyproject.toml").write_text("[project]\nname='shotsieve'\n", encoding="utf-8")
    monkeypatch.setattr(bootstrap_module, "__file__", str(module_path))

    runtime_root = bootstrap_module.default_runtime_root()

    assert runtime_root == (project_root / "data" / "runtime").resolve()
    assert runtime_root != appdata_runtime.resolve()


def test_resolve_manifest_url_defaults_to_github_even_when_local_manifest_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest_path = tmp_path / "bootstrap-manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHOTSIEVE_BOOTSTRAP_MANIFEST_URL", raising=False)

    resolved = bootstrap_module.resolve_manifest_url(None)

    assert resolved == bootstrap_module.DEFAULT_MANIFEST_URL


def test_resolve_manifest_url_prefers_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOTSIEVE_BOOTSTRAP_MANIFEST_URL", "https://example.invalid/custom.json")

    resolved = bootstrap_module.resolve_manifest_url(None)

    assert resolved == "https://example.invalid/custom.json"


def test_fetch_manifest_raises_friendly_error_for_non_default_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request, timeout: int):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        raise _not_found_http_error(url)

    monkeypatch.setattr(
        bootstrap_module.urllib.request,
        "build_opener",
        lambda *_handlers: types.SimpleNamespace(open=fake_urlopen),
    )

    with pytest.raises(SystemExit, match="Failed to load bootstrap manifest"):
        bootstrap_module.fetch_manifest("https://example.invalid/bootstrap-manifest.json")


def test_fetch_manifest_rejects_unverified_static_fallback_when_default_manifest_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(request, timeout: int):
        url = request.full_url if hasattr(request, "full_url") else str(request)
        raise urllib.error.URLError(f"offline: {url}")

    monkeypatch.setattr(
        bootstrap_module.urllib.request,
        "build_opener",
        lambda *_handlers: types.SimpleNamespace(open=fake_urlopen),
    )

    with pytest.raises(SystemExit, match="checksummed release manifest.*valid release manifest.*manual package"):
        bootstrap_module.fetch_manifest(bootstrap_module.DEFAULT_MANIFEST_URL)


def test_parse_runtime_asset_requires_a_valid_sha256_digest() -> None:
    entry = {
        "id": "windows-cpu",
        "platform": "windows",
        "runtime": "cpu",
        "url": "https://example.invalid/runtime.zip",
        "archive_name": "runtime.zip",
        "executable_name": "ShotSieve-CPU.exe",
        "variant_folder_name": "ShotSieve-windows-cpu",
    }

    with pytest.raises(SystemExit, match="missing keys: sha256"):
        bootstrap_module.parse_runtime_asset(entry)

    entry["sha256"] = "z" * 64
    with pytest.raises(SystemExit, match="valid 64-digit SHA-256"):
        bootstrap_module.parse_runtime_asset(entry)


def test_fetch_manifest_uses_release_api_digest_for_404_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_tag = "v9.9.9"
    release_payload = {
        "tag_name": release_tag,
        "assets": [
            {
                "name": "ShotSieve-windows-cpu-x64.zip",
                "browser_download_url": "https://github.com/example/ShotSieve/releases/download/v9.9.9/ShotSieve-windows-cpu-x64.zip",
                "digest": "sha256:" + "a" * 64,
            }
        ],
    }

    def fake_open_url(url: str):
        if url == bootstrap_module.DEFAULT_MANIFEST_URL:
            raise _not_found_http_error(url)
        assert url == "https://api.github.com/repos/cfelicio/ShotSieve/releases/latest"
        return io.BytesIO(json.dumps(release_payload).encode("utf-8"))

    monkeypatch.setattr(bootstrap_module, "open_url", fake_open_url)

    manifest = bootstrap_module.fetch_manifest(bootstrap_module.DEFAULT_MANIFEST_URL)

    assert manifest["release_tag"] == release_tag
    asset = bootstrap_module.select_manifest_asset(manifest, "windows-cpu")
    assert asset["sha256"] == "a" * 64


def test_find_local_runtime_archive_in_parent_dist_root_for_frozen_launcher_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_name = "ShotSieve-windows-nvidia-cuda-x64.zip"
    dist_root = tmp_path / "dist"
    dist_root.mkdir(parents=True)
    local_archive = dist_root / archive_name
    local_archive.write_bytes(b"runtime-archive")

    launcher_dir = dist_root / "bootstrap-launcher-nvidia" / "ShotSieve"
    launcher_dir.mkdir(parents=True)
    fake_executable = launcher_dir / "ShotSieve.exe"
    fake_executable.write_bytes(b"fake-launcher")

    unrelated_cwd = tmp_path / "elsewhere"
    unrelated_cwd.mkdir(parents=True)
    monkeypatch.chdir(unrelated_cwd)

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_executable), raising=False)

    found = bootstrap_module.find_local_runtime_archive(archive_name)

    assert found is not None
    assert found.resolve() == local_archive.resolve()


def test_maybe_prepare_torch_runtime_skips_when_bundle_already_contains_torch(tmp_path: Path) -> None:
    install_dir = tmp_path / "install"
    bundled_torch = install_dir / "_internal" / "torch"
    bundled_torch.mkdir(parents=True)
    (bundled_torch / "__init__.py").write_text("", encoding="utf-8")

    asset = bootstrap_module.RuntimeAsset(
        id="windows-nvidia-cuda",
        platform="windows",
        runtime="cuda",
        url="https://example.invalid/runtime.zip",
        archive_name="runtime.zip",
        executable_name="ShotSieve-NVIDIA-CUDA.exe",
        variant_folder_name="ShotSieve-windows-nvidia-cuda",
        sha256=None,
    )

    def fail_input(_: str) -> str:
        raise AssertionError("input() should not be called when torch is bundled")

    env_updates = bootstrap_sidecar.maybe_prepare_torch_runtime(
        asset,
        install_dir=install_dir,
        runtime_root=tmp_path / "runtime",
        input_func=fail_input,
    )

    assert env_updates == {}


def test_maybe_prepare_torch_runtime_uses_existing_sidecar_site_packages(tmp_path: Path) -> None:
    runtime_root = tmp_path / "runtime"
    install_dir = tmp_path / "install"
    install_dir.mkdir(parents=True)
    site_packages = bootstrap_sidecar.sidecar_site_packages_dir(runtime_root, "windows-nvidia-cuda")
    (site_packages / "torch").mkdir(parents=True)
    (site_packages / "torch" / "__init__.py").write_text("", encoding="utf-8")
    (site_packages / ".shotsieve-runtime.json").write_text(
        json.dumps(
            {
                "schema": bootstrap_sidecar.SIDECAR_STATE_VERSION,
                "kind": "runtime",
                "complete": True,
                "torch_complete": True,
                "plan": bootstrap_sidecar.torch_install_plan(
                    target_id="windows-nvidia-cuda", runtime="cuda"
                ).to_json(),
            }
        ),
        encoding="utf-8",
    )

    asset = bootstrap_module.RuntimeAsset(
        id="windows-nvidia-cuda",
        platform="windows",
        runtime="cuda",
        url="https://example.invalid/runtime.zip",
        archive_name="runtime.zip",
        executable_name="ShotSieve-NVIDIA-CUDA.exe",
        variant_folder_name="ShotSieve-windows-nvidia-cuda",
        sha256=None,
    )

    def fail_input(_: str) -> str:
        raise AssertionError("input() should not be called when sidecar torch exists")

    env_updates = bootstrap_sidecar.maybe_prepare_torch_runtime(
        asset,
        install_dir=install_dir,
        runtime_root=runtime_root,
        input_func=fail_input,
    )

    assert "PYTHONPATH" in env_updates
    assert str(site_packages) in env_updates["PYTHONPATH"]


def test_maybe_prepare_torch_runtime_auto_installs_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "runtime"
    install_dir = tmp_path / "install"
    install_dir.mkdir(parents=True)
    monkeypatch.setenv("SHOTSIEVE_BOOTSTRAP_AUTO_INSTALL_TORCH", "1")

    calls: list[tuple[str, Path]] = []

    def fake_install_torch_sidecar(*, runtime: str, site_packages: Path, output_func=print) -> bool:
        calls.append((runtime, site_packages))
        (site_packages / "torch").mkdir(parents=True)
        (site_packages / "torch" / "__init__.py").write_text("", encoding="utf-8")
        return True

    monkeypatch.setattr(bootstrap_sidecar, "install_torch_sidecar", fake_install_torch_sidecar)

    asset = bootstrap_module.RuntimeAsset(
        id="windows-nvidia-cuda",
        platform="windows",
        runtime="cuda",
        url="https://example.invalid/runtime.zip",
        archive_name="runtime.zip",
        executable_name="ShotSieve-NVIDIA-CUDA.exe",
        variant_folder_name="ShotSieve-windows-nvidia-cuda",
        sha256=None,
    )

    env_updates = bootstrap_sidecar.maybe_prepare_torch_runtime(
        asset,
        install_dir=install_dir,
        runtime_root=runtime_root,
    )

    assert len(calls) == 1
    assert calls[0][0] == "cuda"
    assert "PYTHONPATH" in env_updates


def test_load_embedded_pip_main_suppresses_distutils_replacement_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pip_main_module = _new_module("pip._internal.cli.main")

    def fake_main(args):
        return 0

    fake_pip_main_module.main = fake_main

    def fake_import_module(name: str):
        if name != "pip._internal.cli.main":
            raise ImportError(name)
        warnings.warn(
            "Setuptools is replacing distutils. Support for replacing an already imported distutils is deprecated.",
            UserWarning,
            stacklevel=1,
        )
        return fake_pip_main_module

    monkeypatch.setattr(bootstrap_sidecar.importlib, "import_module", fake_import_module)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        pip_main = bootstrap_sidecar._load_embedded_pip_main()

    assert pip_main is fake_main
    assert recorded == []


def test_process_is_alive_and_sidecar_lock_reclaims_reaped_child_pid(tmp_path: Path) -> None:
    import subprocess
    from shotsieve.model_assets import _process_is_alive

    assert _process_is_alive(os.getpid()) is True

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=10)
    dead_pid = child.pid
    assert _process_is_alive(dead_pid) is False

    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    lock_path = site_packages.with_name(f".{site_packages.name}{bootstrap_sidecar.SIDECAR_LOCK_SUFFIX}")
    lock_path.write_text(f"pid={dead_pid}\n", encoding="utf-8")

    with bootstrap_sidecar._sidecar_install_lock(site_packages):
        assert lock_path.exists()
        assert f"pid={os.getpid()}" in lock_path.read_text(encoding="utf-8")
    assert not lock_path.exists()


@pytest.mark.parametrize(
    ("raw_location", "error_match"),
    [
        ("http://example.com/bootstrap-manifest.json", "Insecure 'http://'"),
        ("HTTP://example.com/bootstrap-manifest.json", "Insecure 'http://'"),
        ("https://", "Invalid 'https://'"),
        ("ftp://example.com/bootstrap-manifest.json", "Unsupported bootstrap manifest URL scheme 'ftp'"),
        ("ftps://example.com/bootstrap-manifest.json", "Unsupported bootstrap manifest URL scheme 'ftps'"),
        ("data:application/json,{}", "Unsupported bootstrap manifest URL scheme 'data'"),
        ("javascript:alert(1)", "Unsupported bootstrap manifest URL scheme 'javascript'"),
    ],
)
def test_normalize_manifest_location_rejects_unsupported_schemes(raw_location: str, error_match: str) -> None:
    with pytest.raises(SystemExit, match=error_match):
        bootstrap_module._normalize_manifest_location(raw_location)


def test_normalize_manifest_location_accepts_https_file_and_local_paths(tmp_path: Path) -> None:
    assert bootstrap_module._normalize_manifest_location("https://example.com/m.json") == "https://example.com/m.json"
    assert bootstrap_module._normalize_manifest_location("file:///tmp/m.json") == "file:///tmp/m.json"
    local_manifest = tmp_path / "bootstrap-manifest.json"
    local_manifest.write_text("{}", encoding="utf-8")
    assert bootstrap_module._normalize_manifest_location(str(local_manifest)) == local_manifest.resolve().as_uri()
    missing_windows_path = r"C:\nonexistent-shotsieve\bootstrap-manifest.json"
    assert bootstrap_module._normalize_manifest_location(missing_windows_path) == missing_windows_path


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/runtime.zip",
        "file:///tmp/runtime.zip",
        "ftp://example.com/runtime.zip",
        "data:application/octet-stream,abc",
        "https://",
    ],
)
def test_parse_runtime_asset_rejects_non_https_urls(bad_url: str) -> None:
    base_entry = {
        "id": "windows-cpu",
        "platform": "windows",
        "runtime": "cpu",
        "archive_name": "runtime.zip",
        "executable_name": "ShotSieve-CPU.exe",
        "variant_folder_name": "ShotSieve-windows-cpu",
        "sha256": "a" * 64,
    }
    with pytest.raises(SystemExit, match="must use an 'https://' URL"):
        bootstrap_module.parse_runtime_asset({**base_entry, "url": bad_url})
    with pytest.raises(SystemExit, match="must use an 'https://' URL"):
        bootstrap_module.parse_runtime_asset(
            {
                **base_entry,
                "parts": [
                    {
                        "archive_name": "runtime.zip.001",
                        "url": bad_url,
                        "sha256": "b" * 64,
                    }
                ],
            }
        )


def test_latest_release_api_fallback_ignores_non_https_asset_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json

    class _JsonResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._buf.read()

    release_payload = {
        "tag_name": "v9.9.9",
        "assets": [
            {
                "name": "ShotSieve-windows-cpu-x64.zip",
                "browser_download_url": "http://github.com/example/ShotSieve/releases/download/v9.9.9/ShotSieve-windows-cpu-x64.zip",
                "digest": "sha256:" + "a" * 64,
            }
        ],
    }
    monkeypatch.setattr(bootstrap_module, "open_url", lambda _url: _JsonResponse(release_payload))
    result = bootstrap_module._try_manifest_from_latest_release_api(
        "https://github.com/example/ShotSieve/releases/latest/download/bootstrap-manifest.json",
        status_code=404,
    )
    assert result is None


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/example/repo", True),
        ("https://api.github.com/repos/example/repo", True),
        ("https://objects.githubusercontent.com/file.zip", True),
        ("HTTPS://GITHUB.COM:443/example/repo", True),
        ("http://github.com/example/repo", False),
        ("https://github.com:8443/example/repo", False),
        ("https://github.com@evil.example/payload", False),
        ("https://user:pass@github.com/example/repo", False),
        ("https://github.com.evil.example/payload", False),
        ("https://evil.example/payload", False),
        ("https://github.com:badport/example/repo", False),
    ],
)
def test_is_github_token_url_enforces_https_host_port_and_no_userinfo(url: str, expected: bool) -> None:
    assert bootstrap_module._is_github_token_url(url) is expected


def test_open_url_attaches_bearer_token_only_for_allowlisted_github_https(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOTSIEVE_GITHUB_TOKEN", "secret-token")
    captured: list[Any] = []

    def fake_open(request, timeout: int):
        captured.append(request)
        return io.BytesIO(b"ok")

    monkeypatch.setattr(
        bootstrap_module.urllib.request,
        "build_opener",
        lambda *handlers: types.SimpleNamespace(open=fake_open, handlers=handlers),
    )

    bootstrap_module.open_url("https://github.com/example/repo/releases/latest/download/bootstrap-manifest.json")
    bootstrap_module.open_url("http://github.com/example/repo/releases/latest/download/bootstrap-manifest.json")
    bootstrap_module.open_url("https://github.com:8443/example/repo")
    bootstrap_module.open_url("https://evil.example/payload")

    assert captured[0].get_header("Authorization") == "Bearer secret-token"
    assert captured[1].get_header("Authorization") is None
    assert captured[2].get_header("Authorization") is None
    assert captured[3].get_header("Authorization") is None


def test_safe_github_redirect_handler_strips_auth_and_blocks_downgrade() -> None:
    import urllib.request

    handler = bootstrap_module._SafeGitHubRedirectHandler()
    request = urllib.request.Request(
        "https://github.com/example/repo/releases/latest",
        headers={"Authorization": "Bearer secret-token", "User-Agent": "ShotSieve-Bootstrap/0.1"},
    )

    same_allowlist = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        Message(),
        "https://objects.githubusercontent.com/asset.zip",
    )
    assert same_allowlist is not None
    assert same_allowlist.get_header("Authorization") == "Bearer secret-token"

    cross_origin = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        Message(),
        "https://evil.example/payload",
    )
    assert cross_origin is not None
    assert cross_origin.get_header("Authorization") is None

    with pytest.raises(urllib.error.HTTPError, match="non-HTTPS"):
        handler.redirect_request(
            request,
            None,
            302,
            "Found",
            Message(),
            "http://github.com/downgrade",
        )


def test_download_archive_cleans_partial_file_and_uses_local_fallback_on_incomplete_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.client

    fallback_file = tmp_path / "fallback.zip"
    fallback_file.write_bytes(b"complete-local-archive")
    archive_path = tmp_path / "downloads" / "runtime.zip"
    archive_path.parent.mkdir()

    asset = bootstrap_module.RuntimeAsset(
        id="windows-cpu",
        platform="windows",
        runtime="cpu",
        archive_name="runtime.zip",
        executable_name="ShotSieve-CPU.exe",
        variant_folder_name="ShotSieve-CPU",
        url="https://example.com/runtime.zip",
        sha256="a" * 64,
    )

    class BrokenResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size: int = -1) -> bytes:
            raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(bootstrap_module, "open_url", lambda url: BrokenResponse())
    monkeypatch.setattr(bootstrap_module, "find_local_runtime_archive", lambda name: fallback_file)

    bootstrap_module._download_archive_with_local_fallback(asset=asset, archive_path=archive_path)
    assert archive_path.read_bytes() == b"complete-local-archive"


def test_duplicate_desktop_port_bind_fails_cleanly(tmp_path: Path) -> None:
    from shotsieve.web import build_review_server

    db1 = tmp_path / "db1.db"
    db2 = tmp_path / "db2.db"
    server1 = build_review_server(db1, host="127.0.0.1", port=0)
    port = server1.server_address[1]
    try:
        if sys.platform == "win32":
            with pytest.raises(OSError):
                build_review_server(db2, host="127.0.0.1", port=port)
    finally:
        server1.server_close()

