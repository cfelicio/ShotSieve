"""File export operations - copy or move selected files to a destination folder."""
from __future__ import annotations

import os
import stat
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from shotsieve.db import get_all_paired_file_ids, iter_sqlite_id_batches, normalize_path_case
from shotsieve.models import (
    FilesystemObservation,
    FileOperationResult,
    FileOperationSummary,
    attach_file_operation_summary,
    observe_filesystem_path,
)
from shotsieve.preview import delete_managed_preview_file
from shotsieve.scanner import canonical_path_key


@dataclass(slots=True)
class ExportSummary(FileOperationSummary):
    action: str = "export"
    contract_enabled: bool = True


class _PathObservationError(OSError):
    """Raised when a target cannot be safely classified before transfer."""

    def __init__(self, path: Path, observation: FilesystemObservation) -> None:
        super().__init__(observation.error_text or f"Unable to inspect {path}")
        self.path = path
        self.observation = observation


class _TransferCleanupError(OSError):
    """A transfer failed and its best-effort destination cleanup also failed."""

    def __init__(self, transfer_error: BaseException, cleanup_error: BaseException) -> None:
        super().__init__(f"{transfer_error}; destination cleanup failed: {cleanup_error}")
        self.transfer_error = transfer_error
        self.cleanup_error = cleanup_error


@dataclass(slots=True)
class _ExportRowOutcome:
    """Result of one export row, including whether the batch must stop."""

    result: FileOperationResult
    copied: int = 0
    moved: int = 0
    warnings: list[tuple[str, BaseException | str]] = field(default_factory=list)
    error: BaseException | None = None
    error_cause: BaseException | None = None
    needs_rollback: bool = False


def _validate_export_destination(destination: str, *, create_destination: bool) -> Path:
    # Keep the spelling supplied by the caller after making relative paths
    # absolute.  Resolving a remote path can perform an unnecessary network
    # round-trip and can also change the relationship between a mapped drive
    # and its equivalent UNC path.
    dest_path = Path(destination).expanduser()
    if not dest_path.is_absolute():
        dest_path = Path.cwd() / dest_path
    dest_path = Path(os.path.abspath(dest_path))

    # Defense-in-depth: refuse system-critical directories.
    _reject_system_directory(dest_path)

    if create_destination and not dest_path.exists():
        try:
            dest_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(f"Cannot create destination directory {dest_path}: {exc}") from exc

    try:
        destination_stat = dest_path.stat()
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(f"Destination directory does not exist: {dest_path}") from exc
    except OSError as exc:
        raise ValueError(f"Destination directory cannot be accessed: {dest_path}: {exc}") from exc
    if not stat.S_ISDIR(destination_stat.st_mode):
        raise ValueError(f"Destination path is not a directory: {dest_path}")
    return dest_path


def _resolve_export_target_ids(connection, unique_ids: list[int], *, pair_mode: str) -> list[int]:
    if pair_mode == "both":
        return get_all_paired_file_ids(connection, unique_ids)
    if pair_mode == "raw_only":
        companions_by_primary: dict[int, list[int]] = {}
        for id_batch in iter_sqlite_id_batches(connection, unique_ids):
            placeholders = ",".join("?" for _ in id_batch)
            companion_rows = connection.execute(
                f"""
                SELECT primary_file_id, companion_file_id
                  FROM file_pairs
                 WHERE primary_file_id IN ({placeholders})
                 ORDER BY primary_file_id ASC, companion_file_id ASC
                """,
                id_batch,
            ).fetchall()
            for pair_row in companion_rows:
                companions_by_primary.setdefault(int(pair_row["primary_file_id"]), []).append(
                    int(pair_row["companion_file_id"])
                )
        target_ids: list[int] = []
        for fid in unique_ids:
            companions = companions_by_primary.get(fid)
            if companions:
                target_ids.extend(companions)
            else:
                target_ids.append(fid)
        return list(dict.fromkeys(target_ids))

    primary_by_companion: dict[int, int] = {}
    for id_batch in iter_sqlite_id_batches(connection, unique_ids):
        placeholders = ",".join("?" for _ in id_batch)
        primary_rows = connection.execute(
            f"""
            SELECT companion_file_id, primary_file_id
              FROM file_pairs
             WHERE companion_file_id IN ({placeholders})
             ORDER BY companion_file_id ASC, primary_file_id ASC
            """,
            id_batch,
        ).fetchall()
        for pair_row in primary_rows:
            primary_by_companion.setdefault(
                int(pair_row["companion_file_id"]),
                int(pair_row["primary_file_id"]),
            )
    return list(dict.fromkeys(primary_by_companion.get(fid, fid) for fid in unique_ids))


def _load_export_rows(connection, file_ids: list[int], *, pair_mode: str) -> list:
    # Deduplicate while preserving the caller's order.  Besides matching the
    # requested selection order, this makes cancellation summaries identify
    # the rows that were actually left unprocessed rather than relying on
    # database ID ordering.
    unique_ids = list(dict.fromkeys(file_ids))

    rows_by_id = {}
    for id_batch in iter_sqlite_id_batches(connection, unique_ids):
        placeholders = ",".join("?" for _ in id_batch)
        selected_rows = connection.execute(
            f"SELECT id, path, preview_path FROM files WHERE id IN ({placeholders})",
            id_batch,
        ).fetchall()
        rows_by_id.update({row["id"]: row for row in selected_rows})
    rows = [rows_by_id[file_id] for file_id in unique_ids if file_id in rows_by_id]

    # Validate: all requested IDs must exist in the database.
    found_ids = {row["id"] for row in rows}
    missing_ids = [fid for fid in unique_ids if fid not in found_ids]
    if missing_ids:
        raise ValueError(f"File IDs not found in database: {missing_ids}")

    target_unique_ids = _resolve_export_target_ids(connection, unique_ids, pair_mode=pair_mode)
    if target_unique_ids != unique_ids:
        for id_batch in iter_sqlite_id_batches(connection, target_unique_ids):
            placeholders = ",".join("?" for _ in id_batch)
            selected_rows = connection.execute(
                f"SELECT id, path, preview_path FROM files WHERE id IN ({placeholders})",
                id_batch,
            ).fetchall()
            rows_by_id.update({row["id"]: row for row in selected_rows})
        rows = [rows_by_id[file_id] for file_id in target_unique_ids if file_id in rows_by_id]
    return rows


def export_files(
    connection,
    *,
    file_ids: list[int],
    destination: str,
    mode: str = "copy",
    preview_cache_root: Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
    pair_mode: str = "both",
    create_destination: bool = False,
) -> ExportSummary:
    """Copy or move files to a destination directory.

    Args:
        connection: SQLite database connection.
        file_ids: List of file IDs to export.
        destination: Destination directory path.
        mode: "copy" or "move".
        preview_cache_root: Root directory of preview cache. Used to safely
            clean up old preview files after a move operation.
        pair_mode: Pairing export mode: "both", "raw_only", or "rendered_only".
        create_destination: Whether to automatically create the destination
            directory if it does not already exist.

    Returns:
        ExportSummary with counts and any failures.

    Raises:
        ValueError: If mode is invalid, destination doesn't exist (and
            create_destination is False), or any file_ids are not found in the
            database.
    """
    if mode not in ("copy", "move"):
        raise ValueError(f"Export mode must be 'copy' or 'move', got '{mode}'")
    if pair_mode not in ("both", "raw_only", "rendered_only"):
        raise ValueError(f"Export pair_mode must be 'both', 'raw_only', or 'rendered_only', got '{pair_mode}'")

    dest_path = _validate_export_destination(destination, create_destination=create_destination)

    if not file_ids:
        return ExportSummary()

    rows = _load_export_rows(connection, file_ids, pair_mode=pair_mode)

    summary = ExportSummary()
    total_files = len(rows)

    if progress_callback is not None:
        try:
            progress_callback(0, total_files)
        except BaseException as exc:
            _stop_with_unprocessed(summary, rows, 0, exc, mode=mode, cancelled=isinstance(exc, InterruptedError))

    unlink_pairs = mode == "move" and pair_mode != "both"
    moved_ids: list[int] = []

    for index, row in enumerate(rows, start=1):
        if cancel_check is not None:
            try:
                cancel_check()
            except BaseException as exc:
                if mode == "move" and not unlink_pairs and moved_ids:
                    _unlink_diverged_pairs(connection, moved_ids)
                _stop_with_unprocessed(
                    summary,
                    rows,
                    index - 1,
                    exc,
                    mode=mode,
                    cancelled=isinstance(exc, InterruptedError),
                )

        outcome = _process_export_row(
            connection,
            row=row,
            destination=dest_path,
            mode=mode,
            preview_cache_root=preview_cache_root,
            unlink_pairs=unlink_pairs,
        )
        summary.add(outcome.result)
        summary.copied += outcome.copied
        summary.moved += outcome.moved
        if outcome.moved:
            moved_ids.append(int(row["id"]))
        for warning_stage, warning in outcome.warnings:
            summary.add_warning(
                file_id=int(row["id"]),
                source=str(row["path"]),
                stage=warning_stage,
                error=warning,
            )
        if outcome.error is not None:
            if mode == "move" and not unlink_pairs and moved_ids:
                _unlink_diverged_pairs(connection, moved_ids)
            _append_unprocessed_rows(summary, rows[index:], action=mode, error=outcome.error)
            attach_file_operation_summary(
                outcome.error,
                summary,
                needs_rollback=outcome.needs_rollback,
            )
            if outcome.error_cause is not None:
                try:
                    setattr(outcome.error, "catalog_error", outcome.error_cause)
                except Exception:
                    pass
                raise outcome.error from outcome.error_cause
            raise outcome.error
        _emit_progress(
            progress_callback,
            index,
            total_files,
            summary,
            rows,
            index,
            mode,
            before_stop=(
                (lambda: _unlink_diverged_pairs(connection, moved_ids))
                if mode == "move" and not unlink_pairs and moved_ids
                else None
            ),
        )

    if mode == "move" and not unlink_pairs and moved_ids:
        _unlink_diverged_pairs(connection, moved_ids)

    return summary


def _unlink_diverged_pairs(connection, moved_ids: Sequence[int]) -> None:
    """Remove pair links whose primary and companion no longer share a directory."""
    unique_moved = list(dict.fromkeys(int(fid) for fid in moved_ids))
    if not unique_moved:
        return
    diverged: list[tuple[int, int]] = []
    for id_batch in iter_sqlite_id_batches(connection, unique_moved):
        placeholders = ",".join("?" for _ in id_batch)
        pair_rows = connection.execute(
            f"""
            SELECT fp.primary_file_id, fp.companion_file_id,
                   p.path AS primary_path, c.path AS companion_path
              FROM file_pairs fp
              JOIN files p ON p.id = fp.primary_file_id
              JOIN files c ON c.id = fp.companion_file_id
             WHERE fp.primary_file_id IN ({placeholders})
                OR fp.companion_file_id IN ({placeholders})
            """,
            (*id_batch, *id_batch),
        ).fetchall()
        for pair_row in pair_rows:
            p_path = Path(pair_row["primary_path"])
            c_path = Path(pair_row["companion_path"])
            if canonical_path_key(p_path.parent) != canonical_path_key(c_path.parent):
                diverged.append((int(pair_row["primary_file_id"]), int(pair_row["companion_file_id"])))
    if diverged:
        connection.executemany(
            "DELETE FROM file_pairs WHERE primary_file_id = ? AND companion_file_id = ?",
            diverged,
        )
        connection.commit()


def _process_export_row(
    connection,
    *,
    row,
    destination: Path,
    mode: str,
    preview_cache_root: Path | None,
    unlink_pairs: bool = False,
) -> _ExportRowOutcome:
    """Run validation and one copy/move without mutating the aggregate summary."""
    source = Path(row["path"])
    source_observation = observe_filesystem_path(source)
    if source_observation.state != "present":
        source_error = source_observation.error_text or "Source file not found"
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=None,
                stage="source_check",
                error=source_error,
                retry_safe=source_observation.state == "missing",
                fallback="Source file not found",
                source_observation=source_observation,
            ),
        )

    try:
        target = _resolve_target(destination, source.name)
    except _PathObservationError as exc:
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=str(exc.path),
                stage="destination_selection",
                error=exc,
                retry_safe=True,
                source_observation=source_observation,
                destination_observation=exc.observation,
            ),
        )
    except (OSError, ValueError) as exc:
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=None,
                stage="destination_selection",
                error=exc,
                retry_safe=True,
                source_observation=source_observation,
            ),
        )

    if mode == "copy":
        return _copy_export_row(row, source=source, target=target, mode=mode)
    return _move_export_row(
        connection,
        row,
        source=source,
        target=target,
        mode=mode,
        preview_cache_root=preview_cache_root,
        unlink_pairs=unlink_pairs,
    )


def _copy_export_row(row, *, source: Path, target: Path, mode: str) -> _ExportRowOutcome:
    """Perform copy-only filesystem work and classify post-failure state."""
    try:
        metadata_warning = _copy_without_overwrite(source, target)
    except OSError as exc:
        collision = isinstance(exc, FileExistsError)
        destination_observation = observe_filesystem_path(target)
        if collision:
            outcome = "failed"
            retry_safe = True
        else:
            outcome = "failed" if destination_observation.state == "missing" else "uncertain"
            retry_safe = outcome == "failed"
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=str(target),
                stage="destination_selection" if collision else "transfer",
                error=exc,
                retry_safe=retry_safe,
                outcome=outcome,
                source_observation=observe_filesystem_path(source),
                destination_observation=destination_observation,
            ),
        )
    except Exception as exc:
        destination_observation = observe_filesystem_path(target)
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=str(target),
                stage="transfer",
                error=exc,
                retry_safe=False,
                outcome="uncertain",
                source_observation=observe_filesystem_path(source),
                destination_observation=destination_observation,
            ),
            error=exc,
        )

    return _ExportRowOutcome(
        result=FileOperationResult(
            file_id=int(row["id"]),
            source=str(source),
            destination=str(target),
            action=mode,
            outcome="success",
            stage="transfer",
        ),
        copied=1,
        warnings=(
            [("transfer_metadata", metadata_warning)]
            if metadata_warning is not None
            else []
        ),
    )


def _move_export_row(
    connection,
    row,
    *,
    source: Path,
    target: Path,
    mode: str,
    preview_cache_root: Path | None,
    unlink_pairs: bool = False,
) -> _ExportRowOutcome:
    """Transfer one source, then reconcile the catalog before cleanup."""
    try:
        metadata_warning = _move_without_overwrite(source, target)
    except OSError as exc:
        collision = isinstance(exc, FileExistsError)
        source_after = observe_filesystem_path(source)
        destination_after = observe_filesystem_path(target)
        if collision:
            outcome = "failed"
            retry_safe = True
        else:
            outcome = (
                "failed"
                if source_after.state == "present" and destination_after.state == "missing"
                else "uncertain"
            )
            retry_safe = outcome == "failed"
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=str(target),
                stage="destination_selection" if collision else "transfer",
                error=exc,
                retry_safe=retry_safe,
                outcome=outcome,
                source_observation=source_after,
                destination_observation=destination_after,
            ),
        )
    except Exception as exc:
        source_after = observe_filesystem_path(source)
        destination_after = observe_filesystem_path(target)
        return _ExportRowOutcome(
            result=_result_from_error(
                row,
                action=mode,
                destination=str(target),
                stage="transfer",
                error=exc,
                retry_safe=False,
                outcome="uncertain",
                source_observation=source_after,
                destination_observation=destination_after,
            ),
            error=exc,
        )

    try:
        connection.execute(
            "UPDATE files SET path = ?, path_key = ?, preview_path = NULL, preview_status = 'missing', move_managed = 1 WHERE id = ?",
            (str(target), canonical_path_key(target), row["id"]),
        )
        if unlink_pairs:
            connection.execute(
                "DELETE FROM file_pairs WHERE primary_file_id = ? OR companion_file_id = ?",
                (row["id"], row["id"]),
            )
        # Persist each moved row so a later filesystem or database failure does
        # not roll back paths for files already moved on disk.
        connection.commit()
    except BaseException as exc:
        try:
            result, needs_rollback = _reconcile_move_catalog_failure(
                connection,
                row=row,
                source=source,
                target=target,
                catalog_error=exc,
            )
        except BaseException as restore_error:
            return _ExportRowOutcome(
                result=_result_from_error(
                    row,
                    action=mode,
                    destination=str(target),
                    stage="catalog_update",
                    error=f"{exc}; compensation failed: {restore_error}",
                    retry_safe=False,
                    outcome="catalog_failed",
                    source_observation=observe_filesystem_path(source),
                    destination_observation=observe_filesystem_path(target),
                ),
                error=restore_error,
                error_cause=exc,
                needs_rollback=True,
            )
        return _ExportRowOutcome(
            result=result,
            error=exc,
            needs_rollback=needs_rollback,
        )

    warnings: list[tuple[str, BaseException | str]] = []
    if metadata_warning is not None:
        warnings.append(("transfer_metadata", metadata_warning))
    try:
        # Preview cleanup is best effort and happens only after catalog update.
        delete_managed_preview_file(
            row["preview_path"],
            source_path=row["path"],
            preview_cache_root=preview_cache_root,
        )
    except Exception as exc:
        warnings.append(("preview_cleanup", exc))

    return _ExportRowOutcome(
        result=FileOperationResult(
            file_id=int(row["id"]),
            source=str(source),
            destination=str(target),
            action=mode,
            outcome="success",
            stage="catalog_update",
        ),
        moved=1,
        warnings=warnings,
    )


def _append_unprocessed_rows(
    summary: ExportSummary,
    rows,
    *,
    action: str,
    error: BaseException,
) -> None:
    accounted_ids = {item.file_id for item in summary.items}
    for row in rows:
        file_id = int(row["id"])
        if file_id in accounted_ids:
            continue
        summary.add(
            FileOperationResult(
                file_id=file_id,
                source=str(row["path"]),
                destination=None,
                action=action,
                outcome="unprocessed",
                stage="not_started",
                error_text=str(error),
                retry_safe=True,
            )
        )
        accounted_ids.add(file_id)


def _rollback_catalog_transaction(connection) -> str | None:
    try:
        connection.rollback()
    except BaseException as exc:
        return str(exc) or exc.__class__.__name__
    return None


def _read_catalog_row(connection, file_id: int):
    try:
        row = connection.execute(
            "SELECT path, preview_path FROM files WHERE id = ?",
            (file_id,),
        ).fetchone()
    except BaseException as exc:
        return None, str(exc) or exc.__class__.__name__
    return row, None


def _same_catalog_path(value: object, path: Path) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return normalize_path_case(str(Path(value).resolve())) == normalize_path_case(str(path.resolve()))
    except OSError:
        return normalize_path_case(value) == normalize_path_case(str(path))


def _catalog_failure_text(
    catalog_error: BaseException,
    *,
    rollback_error: str | None,
    catalog_read_error: str | None,
) -> str:
    details = [str(catalog_error) or catalog_error.__class__.__name__]
    if rollback_error:
        details.append(f"catalog rollback failed: {rollback_error}")
    if catalog_read_error:
        details.append(f"catalog observation failed: {catalog_read_error}")
    return "; ".join(details)


def _reconcile_move_catalog_failure(
    connection,
    *,
    row,
    source: Path,
    target: Path,
    catalog_error: BaseException,
) -> tuple[FileOperationResult, bool]:
    """Reconcile a move after an UPDATE/COMMIT error.

    A move changes the filesystem before the catalog.  The transaction is
    rolled back first, then the row is read back before any compensation is
    attempted.  This avoids restoring the file underneath a catalog update
    that may have committed despite reporting an error.
    """
    rollback_error = _rollback_catalog_transaction(connection)
    catalog_row, catalog_read_error = _read_catalog_row(connection, int(row["id"]))
    source_observation = observe_filesystem_path(source)
    destination_observation = observe_filesystem_path(target)
    error_text = _catalog_failure_text(
        catalog_error,
        rollback_error=rollback_error,
        catalog_read_error=catalog_read_error,
    )

    if catalog_row is not None and _same_catalog_path(catalog_row["path"], target):
        # The catalog agrees with the moved bytes.  The caller still receives
        # the original error, but must not retry or compensate this file.
        return (
            _result_from_error(
                row,
                action="move",
                destination=str(target),
                stage="catalog_update",
                error=error_text,
                retry_safe=False,
                outcome="uncertain",
                source_observation=source_observation,
                destination_observation=destination_observation,
            ),
            False,
        )

    if catalog_row is not None and _same_catalog_path(catalog_row["path"], Path(row["path"])):
        try:
            _restore_moved_source(source, target)
        except BaseException as restore_error:
            try:
                setattr(restore_error, "file_operation_recovery_error", str(restore_error))
            except Exception:
                pass
            raise

        source_observation = observe_filesystem_path(source)
        destination_observation = observe_filesystem_path(target)
        return (
            _result_from_error(
                row,
                action="move",
                destination=None,
                stage="catalog_update",
                error=error_text,
                retry_safe=(
                    source_observation.state == "present"
                    and destination_observation.state == "missing"
                    and rollback_error is None
                ),
                outcome="failed",
                source_observation=source_observation,
                destination_observation=destination_observation,
            ),
            rollback_error is not None,
        )

    # We cannot prove which catalog state won, so leave both paths visible in
    # the result and force manual inspection.  The outer owner must roll back
    # again rather than committing a transaction whose state was not read.
    return (
        _result_from_error(
            row,
            action="move",
            destination=str(target),
            stage="catalog_update",
            error=error_text,
            retry_safe=False,
            outcome="uncertain",
            source_observation=source_observation,
            destination_observation=destination_observation,
        ),
        True,
    )


def _result_from_error(
    row,
    *,
    action: str,
    destination: str | None,
    stage: str,
    error: BaseException | str,
    retry_safe: bool,
    fallback: str | None = None,
    outcome: str = "failed",
    source_observation: FilesystemObservation | None = None,
    destination_observation: FilesystemObservation | None = None,
) -> FileOperationResult:
    error_text = str(error) or fallback
    if fallback and isinstance(error, FileNotFoundError):
        error_text = fallback
    return FileOperationResult(
        file_id=int(row["id"]),
        source=str(row["path"]),
        destination=destination,
        action=action,
        outcome=outcome,
        stage=stage,
        error_text=error_text,
        errno=getattr(error, "errno", None),
        winerror=getattr(error, "winerror", None),
        retry_safe=retry_safe,
        source_state=source_observation.state if source_observation is not None else "unknown",
        destination_state=(
            destination_observation.state if destination_observation is not None else None
        ),
        observation_errors=_observation_errors(
            source_observation=source_observation,
            destination_observation=destination_observation,
            source=str(row["path"]),
            destination=destination,
        ),
    )


def _observation_errors(
    *,
    source_observation: FilesystemObservation | None,
    destination_observation: FilesystemObservation | None,
    source: str,
    destination: str | None,
) -> list[str]:
    errors: list[str] = []
    if source_observation is not None and source_observation.error_text:
        errors.append(f"source '{source}': {source_observation.error_text}")
    if destination_observation is not None and destination_observation.error_text:
        target = destination or "<unknown destination>"
        errors.append(f"destination '{target}': {destination_observation.error_text}")
    return errors


def _emit_progress(
    progress_callback: Callable[[int, int], None] | None,
    processed: int,
    total: int,
    summary: ExportSummary,
    rows,
    next_index: int,
    mode: str,
    *,
    before_stop: Callable[[], None] | None = None,
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(processed, total)
    except BaseException as exc:
        if before_stop is not None:
            before_stop()
        _stop_with_unprocessed(
            summary,
            rows,
            next_index,
            exc,
            mode=mode,
            cancelled=isinstance(exc, InterruptedError),
        )


def _stop_with_unprocessed(
    summary: ExportSummary,
    rows,
    start_index: int,
    error: BaseException,
    *,
    mode: str,
    cancelled: bool,
) -> None:
    accounted_ids = {item.file_id for item in summary.items}
    for row in rows[start_index:]:
        file_id = int(row["id"])
        if file_id in accounted_ids:
            continue
        summary.add(
            FileOperationResult(
                file_id=file_id,
                source=str(row["path"]),
                destination=None,
                action=mode,
                outcome="unprocessed",
                stage="not_started",
                error_text=str(error),
                retry_safe=True,
            )
        )
        accounted_ids.add(file_id)
    attach_file_operation_summary(error, summary, cancelled=cancelled)
    raise error


def _copy_without_overwrite(source: Path, target: Path) -> BaseException | None:
    """Copy bytes to a new target without replacing an existing file.

    The data copy is the portable part of a transfer.  Some remote providers
    do not implement all of the metadata operations used by ``copystat``;
    those failures must not turn an otherwise complete file copy into a
    failed move.  The caller reports them as a warning.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor = os.open(target, flags, 0o666)
    created = True
    try:
        with os.fdopen(descriptor, "wb") as destination_stream, source.open("rb") as source_stream:
            shutil.copyfileobj(source_stream, destination_stream)
    except BaseException as transfer_error:
        if created:
            try:
                target.unlink()
            except FileNotFoundError:
                pass
            except BaseException as cleanup_error:
                raise _TransferCleanupError(transfer_error, cleanup_error) from transfer_error
        raise

    try:
        shutil.copystat(source, target)
    except (OSError, NotImplementedError) as metadata_error:
        return metadata_error
    return None


def _move_without_overwrite(source: Path, target: Path) -> BaseException | None:
    """Move one file using an exclusive, remote-safe copy/delete sequence.

    Hard links are not a portable move primitive: they are unavailable on
    many filesystems and are provider-dependent over SMB/NFS.  Copying into a
    newly-created target works across volumes, mapped drives, UNC paths, and
    local filesystems while retaining the no-overwrite guarantee.
    """
    metadata_warning = _copy_without_overwrite(source, target)
    try:
        _unlink_moved_source(source)
    except OSError:
        # A copy/delete move can leave both paths.  The caller records this as
        # partial/uncertain and deliberately does not retry it implicitly.
        raise
    return metadata_warning


def _unlink_moved_source(source: Path) -> None:
    """Remove a copied source, including Windows read-only files."""
    try:
        source.unlink()
    except PermissionError:
        if os.name != "nt":
            raise
        # Windows treats the DOS read-only attribute as a delete denial.  A
        # normal move is still allowed to remove such a file, so clear only
        # that attribute and retry.  Other ACL/share denials still propagate.
        os.chmod(source, stat.S_IWRITE)
        source.unlink()


def _resolve_target(dest_dir: Path, filename: str) -> Path:
    """Find a non-colliding target path, adding _2, _3, etc. if needed."""
    target = dest_dir / filename
    observation = observe_filesystem_path(target)
    if observation.state == "missing":
        return target
    if observation.state == "unknown":
        raise _PathObservationError(target, observation)

    stem = target.stem
    suffix = target.suffix
    max_attempts = 10_000
    for counter in range(2, 2 + max_attempts):
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        observation = observe_filesystem_path(candidate)
        if observation.state == "missing":
            return candidate
        if observation.state == "unknown":
            raise _PathObservationError(candidate, observation)
    raise ValueError(f"Could not find a unique filename for {filename} after {max_attempts} attempts")


def _restore_moved_source(source: Path, target: Path) -> None:
    target_observation = observe_filesystem_path(target)
    if target_observation.state == "missing":
        return
    if target_observation.state == "unknown":
        raise _PathObservationError(target, target_observation)

    source_observation = observe_filesystem_path(source)
    if source_observation.state == "present":
        raise FileExistsError(f"Cannot restore moved file without replacing existing source: {source}")
    if source_observation.state == "unknown":
        raise _PathObservationError(source, source_observation)
    _move_without_overwrite(target, source)


def _reject_system_directory(dest: Path) -> None:
    """Raise ValueError if *dest* is inside a system-critical directory."""
    import platform

    system = platform.system()
    resolved = normalize_path_case(str(dest.resolve()))

    if system == "Windows":
        blocked = (
            normalize_path_case("c:\\windows"),
            normalize_path_case("c:\\program files"),
            normalize_path_case("c:\\program files (x86)"),
        )
    else:
        blocked = (
            normalize_path_case("/bin"),
            normalize_path_case("/sbin"),
            normalize_path_case("/usr/bin"),
            normalize_path_case("/usr/sbin"),
            normalize_path_case("/boot"),
            normalize_path_case("/proc"),
            normalize_path_case("/sys"),
        )

    for prefix in blocked:
        if resolved == prefix or resolved.startswith(prefix + ("/" if system != "Windows" else "\\")):
            raise ValueError(f"Cannot export to system directory: {dest}")
