from __future__ import annotations

import importlib
import logging
from pathlib import Path
import threading
from typing import Sequence, cast

from . import learned_iqa_backend as backend_core
from . import learned_iqa_catalog
from . import learned_iqa_preprocessing
from . import learned_iqa_runtime
from .model_assets import attach_model_diagnostic


DEFAULT_BATCH_SIZE = learned_iqa_catalog.DEFAULT_BATCH_SIZE
DEFAULT_MODEL_NAME = learned_iqa_catalog.DEFAULT_MODEL_NAME

LearnedBackendUnavailableError = backend_core.LearnedBackendUnavailableError
LearnedScoreResult = backend_core.LearnedScoreResult
LearnedIqaBackend = backend_core.LearnedIqaBackend

validate_model_name = learned_iqa_catalog.validate_model_name

# Internal hooks retained for orchestration/monkeypatching inside this module.
detect_system_ram_mb = learned_iqa_runtime.detect_system_ram_mb
_effective_cpu_count = learned_iqa_runtime._effective_cpu_count
load_batch_tensor = learned_iqa_preprocessing.load_batch_tensor

log = logging.getLogger(__name__)
_cached_hw_capabilities: dict[str, object] | None = None
_hw_capabilities_lock = threading.Lock()


def build_learned_backend(model_name: str, *, device: str | None = None) -> LearnedIqaBackend:
    return cast(LearnedIqaBackend, backend_core.build_learned_backend(
        model_name,
        device=device,
        backend_cls=PyiqaBackend,
        normalize_model_name_fn=learned_iqa_catalog.normalize_model_name,
    ))


def _coerce_vram_mb(value: object) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def release_learned_backend(backend: object) -> None:
    backend_core.release_learned_backend(backend)


def import_pyiqa_runtime():
    return learned_iqa_runtime.import_pyiqa_runtime()


def runtime_supported_learned_models() -> tuple[str, ...]:
    try:
        pyiqa, torch = import_pyiqa_runtime()
        discovered_models = [
            learned_iqa_catalog.normalize_model_name(name)
            for name in pyiqa.list_models(metric_mode="NR")
        ]
        resolved_runtime = learned_iqa_runtime.resolve_device(None, torch_module=torch).runtime
        compatible_models = set(
            learned_iqa_catalog.runtime_compatible_model_names(
                discovered_models,
                torch_version=getattr(torch, "__version__", None),
                runtime=resolved_runtime,
            )
        )
        filtered = tuple(
            model for model in learned_iqa_catalog.SUPPORTED_MODEL_NAMES if model in compatible_models
        )
        return filtered
    except Exception:
        return ()


def runtime_curated_learned_models() -> tuple[str, ...]:
    available_models = set(runtime_supported_learned_models())
    return tuple(model for model in learned_iqa_catalog.UI_MODEL_CATALOG if model in available_models)


def detect_gpu_vram_mb(*, torch_module=None, import_module=importlib.import_module) -> int | None:
    return learned_iqa_runtime.detect_gpu_vram_mb(
        torch_module=torch_module,
        import_module=import_module,
        import_pyiqa_runtime_fn=import_pyiqa_runtime,
        detect_system_ram_mb_fn=detect_system_ram_mb,
    )


def invalidate_hw_cache() -> None:
    global _cached_hw_capabilities
    with _hw_capabilities_lock:
        _cached_hw_capabilities = None


def detect_hardware_capabilities() -> dict[str, object]:
    global _cached_hw_capabilities
    with _hw_capabilities_lock:
        if _cached_hw_capabilities is not None:
            return _cached_hw_capabilities

        _cached_hw_capabilities = {
            "cpu_count": _effective_cpu_count(),
            "ram_mb": detect_system_ram_mb(),
            "vram_mb": detect_gpu_vram_mb(),
        }
        return _cached_hw_capabilities


def recommended_cpu_workers(
    resource_profile: str | None = None,
    *,
    ram_mb: int | None = None,
    for_threads: bool = False,
) -> int:
    return learned_iqa_runtime.recommended_cpu_workers(
        resource_profile,
        ram_mb=ram_mb,
        for_threads=for_threads,
        cpu_count_fn=_effective_cpu_count,
        detect_system_ram_mb_fn=detect_system_ram_mb,
    )


def recommended_batch_size(model_name: str, *, vram_mb: int | None = None, resource_profile: str | None = None) -> int:
    return learned_iqa_runtime.recommended_batch_size(
        model_name,
        vram_mb=vram_mb,
        resource_profile=resource_profile,
    )


def _runtime_status_text_from_torch_import(
    *,
    import_module=importlib.import_module,
    system_name: str | None = None,
) -> str:
    try:
        torch_module = import_module("torch")
    except Exception:
        return learned_iqa_runtime.DEFAULT_RUNTIME_STATUS_TEXT

    try:
        statuses = learned_iqa_runtime.runtime_statuses(
            torch_module=torch_module,
            import_module=import_module,
            system_name=system_name,
        )
    except Exception:
        return learned_iqa_runtime.DEFAULT_RUNTIME_STATUS_TEXT

    return ",".join(
        f"{runtime}:{statuses.get(runtime, 'unknown')}"
        for runtime in learned_iqa_runtime.RUNTIME_STATUS_ORDER
    )


def unavailable_backend_payload(
    *,
    status: str,
    error: str | None = None,
    resource_profile: str | None = None,
    import_module=importlib.import_module,
    system_name: str | None = None,
) -> dict[str, object]:
    catalog = ",".join(learned_iqa_catalog.supported_learned_models())
    runtime_targets = ",".join(learned_iqa_catalog.supported_runtime_targets())
    auto_priority = ",".join(learned_iqa_runtime.auto_runtime_order())
    vendor_aliases = "nvidia->cuda,amd->rocm(with validated HIP build),intel->xpu,apple->mps"
    runtime_status_text = _runtime_status_text_from_torch_import(import_module=import_module, system_name=system_name)
    hardware = detect_hardware_capabilities()
    vram_mb = _coerce_vram_mb(hardware.get("vram_mb"))
    profile = learned_iqa_runtime._valid_profile(resource_profile)
    batch_recommendations = {
        model_name: recommended_batch_size(model_name, vram_mb=vram_mb, resource_profile=profile)
        for model_name in learned_iqa_catalog.SUPPORTED_MODEL_NAMES
    }

    payload = {
        "pyiqa": status,
        "default_model": DEFAULT_MODEL_NAME,
        "device_policy": learned_iqa_catalog.DEFAULT_DEVICE_POLICY,
        "default_device": "cpu",
        "default_runtime": "cpu",
        "runtime_fallback_reason": None,
        "runtime_targets": runtime_targets,
        "runtime_status": runtime_status_text,
        "auto_runtime_priority": auto_priority,
        "vendor_aliases": vendor_aliases,
        "modern_model_catalog": catalog,
        "modern_models_available": "",
        "model_catalog": learned_iqa_catalog.model_catalog_payload(),
        "hardware": hardware,
        "recommended_batch_sizes": batch_recommendations,
        "resource_profile": profile,
    }
    if error:
        payload["pyiqa_error"] = error
    return payload


def create_metric_safely(pyiqa_module, model_name: str, *, device):
    return backend_core.create_metric_safely(
        pyiqa_module,
        model_name,
        device=device,
        configure_runtime_noise_controls_fn=learned_iqa_runtime.configure_runtime_noise_controls,
        install_runtime_warning_filters_fn=learned_iqa_runtime.install_runtime_warning_filters,
    )


def resolve_learned_model_version(model_name: str, *, device: str | None = None) -> str:
    return backend_core.resolve_learned_model_version(
        model_name,
        device=device,
        import_pyiqa_runtime_fn=import_pyiqa_runtime,
        normalize_model_name_fn=learned_iqa_catalog.normalize_model_name,
        preferred_model_names_fn=learned_iqa_catalog.preferred_model_names,
        resolve_device_fn=learned_iqa_runtime.resolve_device,
    )


class PyiqaBackend:
    name: str
    model_version: str
    runtime: str
    device: str
    tensor_device: object
    input_size: int
    lower_better: bool
    score_range: str
    metric: object
    _pyiqa: object
    _torch: object

    def __init__(self, model_name: str, *, device: str | None = None) -> None:
        try:
            backend_core.initialize_backend(
                self,
                model_name,
                device=device,
                import_pyiqa_runtime_fn=import_pyiqa_runtime,
                normalize_model_name_fn=learned_iqa_catalog.normalize_model_name,
                preferred_model_names_fn=learned_iqa_catalog.preferred_model_names,
                resolve_device_fn=learned_iqa_runtime.resolve_device,
                create_metric_safely_fn=create_metric_safely,
                default_input_sizes=learned_iqa_catalog.DEFAULT_INPUT_SIZES,
                default_input_size=learned_iqa_catalog.DEFAULT_INPUT_SIZE,
            )
        except Exception as exc:
            attach_model_diagnostic(
                exc,
                phase="initializing_model",
                model_name=model_name,
                requested_runtime=device,
                actual_runtime=getattr(self, "runtime", None),
            )
            raise

    def close(self) -> None:
        backend_core.close_backend(self)

    def score_paths(
        self,
        image_paths: Sequence[Path],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        resource_profile: str | None = None,
        max_decode_pixels: int | None = None,
    ) -> list[LearnedScoreResult]:
        return backend_core.score_paths(
            self,
            image_paths,
            batch_size=batch_size,
            resource_profile=resource_profile,
            recommended_cpu_workers_fn=recommended_cpu_workers,
            max_batch_sizes=learned_iqa_catalog.MAX_BATCH_SIZES,
            load_batch_tensor_fn=load_batch_tensor,
            arrays_to_tensor_fn=learned_iqa_preprocessing._arrays_to_tensor,
            load_single_image_fn=learned_iqa_preprocessing._load_single_image,
            result_cls=LearnedScoreResult,
            log_module=log,
            max_decode_pixels=max_decode_pixels,
        )

    def _score_tensor_batch(self, batch_tensor):
        return backend_core.score_tensor_batch(
            self,
            batch_tensor,
            flatten_tensor_fn=learned_iqa_preprocessing.flatten_tensor,
            confidence_values_fn=learned_iqa_preprocessing.confidence_values,
            normalize_score_fn=learned_iqa_preprocessing.normalize_score,
            result_cls=LearnedScoreResult,
        )


def available_learned_backends(*, resource_profile: str | None = None) -> dict[str, object]:
    return backend_core.available_learned_backends(
        resource_profile=resource_profile,
        import_pyiqa_runtime_fn=import_pyiqa_runtime,
        unavailable_backend_payload_fn=unavailable_backend_payload,
        resolve_device_fn=learned_iqa_runtime.resolve_device,
        runtime_statuses_fn=learned_iqa_runtime.runtime_statuses,
        runtime_compatible_model_names_fn=learned_iqa_catalog.runtime_compatible_model_names,
        preferred_model_names_fn=learned_iqa_catalog.preferred_model_names,
        detect_hardware_capabilities_fn=detect_hardware_capabilities,
        valid_profile_fn=learned_iqa_runtime._valid_profile,
        recommended_batch_size_fn=recommended_batch_size,
        supported_model_names=learned_iqa_catalog.SUPPORTED_MODEL_NAMES,
        default_model_name=DEFAULT_MODEL_NAME,
        default_device_policy=learned_iqa_catalog.DEFAULT_DEVICE_POLICY,
        supported_runtime_targets_fn=learned_iqa_catalog.supported_runtime_targets,
        auto_runtime_order_fn=learned_iqa_runtime.auto_runtime_order,
        runtime_status_order=learned_iqa_runtime.RUNTIME_STATUS_ORDER,
        model_catalog_payload_fn=learned_iqa_catalog.model_catalog_payload,
    )


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MODEL_NAME",
    "LearnedBackendUnavailableError",
    "LearnedIqaBackend",
    "LearnedScoreResult",
    "PyiqaBackend",
    "available_learned_backends",
    "build_learned_backend",
    "create_metric_safely",
    "detect_gpu_vram_mb",
    "detect_hardware_capabilities",
    "import_pyiqa_runtime",
    "invalidate_hw_cache",
    "recommended_batch_size",
    "recommended_cpu_workers",
    "release_learned_backend",
    "resolve_learned_model_version",
    "runtime_curated_learned_models",
    "runtime_supported_learned_models",
    "unavailable_backend_payload",
    "validate_model_name",
]
