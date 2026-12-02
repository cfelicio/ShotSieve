from __future__ import annotations

import csv
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

from shotsieve.db import (
    get_all_paired_file_ids,
    iter_sqlite_id_batches,
    normalize_resolved_path,
    root_path_filter,
)
from shotsieve.performance import log_duration, monotonic_seconds
from shotsieve.review_cache import (
    _PRUNE_MISSING_CACHE_BATCH_SIZE,
    _is_within_dir,
    _resolve_ready_preview_path,
    _resolve_source_path_within_roots,
    _trusted_delete_roots,
    apply_missing_cache_entries,
    clear_cache_scope,
    delete_files,
    media_path_for_file,
    normalize_file_ids,
    preview_missing_cache_entries,
    prune_missing_cache_entries,
    remove_files_from_cache,
)
from shotsieve.review_filters import (
    SORT_ORDERS,
    VALID_DECISION_STATES,
    _build_after_id_filter,
    _build_file_filters,
    _build_format_filters,
    _build_issue_filters,
    _build_metadata_status_filters,
    _build_resolution_filters,
    _build_review_browser_where,
    _build_review_browser_where_from_request,
    _build_review_state_where_from_request,
    _build_review_state_filters,
    _build_score_filters,
    _build_size_filters,
    _compile_where_clause,
    _normalize_review_filter_request,
)

__all__ = [
    "SORT_ORDERS",
    "ThreadPoolExecutor",
    "VALID_DECISION_STATES",
    "_PRUNE_MISSING_CACHE_BATCH_SIZE",
    "_build_after_id_filter",
    "_build_file_filters",
    "_build_format_filters",
    "_build_issue_filters",
    "_build_metadata_status_filters",
    "_build_resolution_filters",
    "_build_review_browser_where",
    "_build_review_state_filters",
    "_build_score_filters",
    "_build_size_filters",
    "_compile_where_clause",
    "_is_within_dir",
    "_resolve_ready_preview_path",
    "_resolve_source_path_within_roots",
    "_review_summary",
    "_trusted_delete_roots",
    "apply_missing_cache_entries",
    "clear_cache_scope",
    "count_review_files",
    "decision_csv",
    "delete_files",
    "get_review_file_detail",
    "list_analysis_diagnostics",
    "list_review_browser_file_ids",
    "list_review_files",
    "list_review_state_file_ids",
    "list_roots",
    "list_scan_runs",
    "media_path_for_file",
    "normalize_file_ids",
    "prune_missing_cache_entries",
    "preview_missing_cache_entries",
    "remove_files_from_cache",
    "review_overview",
    "review_selection_revision",
    "update_review_state",
    "update_review_state_batch",
]


def _review_summary(connection, *, root: str | None = None) -> dict[str, int]:
    where_clause, params = _compile_where_clause(_build_file_filters(root=root))
    counts = connection.execute(
        f"""
        SELECT
            COUNT(files.id) AS total_files,
            COUNT(scores.file_id) AS scored_files,
            SUM(COALESCE(review_state.delete_marked, 0)) AS delete_marked,
            SUM(COALESCE(review_state.export_marked, 0)) AS export_marked
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        LEFT JOIN review_state ON review_state.file_id = files.id
        {where_clause}
        """,
        tuple(params),
    ).fetchone()

    return {
        "total_files": int(counts["total_files"] or 0),
        "scored_files": int(counts["scored_files"] or 0),
        "delete_marked": int(counts["delete_marked"] or 0),
        "export_marked": int(counts["export_marked"] or 0),
    }


def review_overview(connection, *, root: str | None = None) -> dict[str, object]:
    """Return explicit active-library and catalog totals without splitting the cache."""
    started_at = monotonic_seconds()
    catalog = _review_summary(connection)
    root_stripped = root.strip() if root else None
    if root_stripped:
        active_library = _review_summary(connection, root=root_stripped)
        resolved_roots = [str(Path(p).expanduser().resolve()) for p in root_stripped.split("|") if p.strip()]
        active_root = "|".join(resolved_roots) if resolved_roots else None
    else:
        active_library = {
            "total_files": 0,
            "scored_files": 0,
            "delete_marked": 0,
            "export_marked": 0,
        }
        active_root = None

    log_duration(
        "review.overview",
        started_at,
        scope="root" if root_stripped else "catalog",
        total_files=active_library["total_files"],
    )

    return {
        # Keep summary for existing callers. New clients should use the explicit
        # active_library and catalog fields so their labels cannot be ambiguous.
        "summary": active_library if root_stripped else catalog,
        "active_library": {"root": active_root, **active_library},
        "catalog": catalog,
        "roots": list_roots(connection),
        "scan_runs": list_scan_runs(connection),
    }


def list_roots(connection) -> list[str]:
    rows = connection.execute(
        "SELECT DISTINCT root_path FROM scan_runs ORDER BY root_path ASC"
    ).fetchall()
    return [row["root_path"] for row in rows]


def _spreadsheet_safe_text(value: object) -> str:
    """Keep exported text cells from being interpreted as spreadsheet formulas."""
    text = "" if value is None else str(value)
    if text.startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def decision_csv(connection, *, root: str, decision: str = "both") -> str:
    """Render all marked decisions in one root from a single database snapshot."""
    root_text = str(root or "").strip()
    if not root_text:
        raise ValueError("root is required")
    if decision not in {"approved", "rejected", "both"}:
        raise ValueError("decision must be one of: approved, rejected, both")

    root_path = Path(root_text).expanduser().resolve()
    root_clause, root_params = root_path_filter("files.path_key", root_path)
    decision_conditions: list[str] = []
    if decision in {"approved", "both"}:
        decision_conditions.append("COALESCE(review_state.export_marked, 0) = 1")
    if decision in {"rejected", "both"}:
        decision_conditions.append("COALESCE(review_state.delete_marked, 0) = 1")

    rows = connection.execute(
        f"""
        SELECT files.id, files.path, review_state.export_marked,
               review_state.delete_marked, review_state.updated_time
        FROM files
        JOIN review_state ON review_state.file_id = files.id
        WHERE {root_clause}
          AND ({" OR ".join(decision_conditions)})
        ORDER BY files.path_key ASC, files.id ASC
        """,
        tuple(root_params),
    ).fetchall()

    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow(("file_id", "decision", "source_path", "library_root", "decision_updated_time"))
    library_root = str(root_path)
    for row in rows:
        row_decision = "approved" if int(row["export_marked"] or 0) else "rejected"
        writer.writerow((
            str(row["id"]),
            row_decision,
            _spreadsheet_safe_text(row["path"]),
            _spreadsheet_safe_text(library_root),
            str(row["updated_time"] or ""),
        ))
    return "\ufeff" + output.getvalue()


def list_scan_runs(connection, *, limit: int = 6) -> list[dict[str, object]]:
    rows = connection.execute(
        """
        SELECT root_path, started_time, completed_time, status,
               files_seen, files_added, files_updated, files_unchanged, files_removed, error_text
        FROM scan_runs
        ORDER BY started_time DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def list_analysis_diagnostics(
    connection,
    *,
    root: str | None = None,
    limit: int = 100,
) -> dict[str, object]:
    """Return actionable reasons for files that do not currently have a score."""
    conditions, params = _build_file_filters(root=root)
    conditions.append("scores.file_id IS NULL")
    where_clause = "WHERE " + " AND ".join(conditions)
    bounded_limit = max(1, min(int(limit), 500))

    rows = connection.execute(
        f"""
        SELECT files.path, files.format, files.preview_status, files.last_error,
               files.analysis_status, files.analysis_error, files.last_analysis_time
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        {where_clause}
        ORDER BY files.last_analysis_time DESC, files.last_scan_time DESC, files.id ASC
        LIMIT ?
        """,
        (*params, bounded_limit),
    ).fetchall()
    total_row = connection.execute(
        f"""
        SELECT COUNT(files.id) AS row_count
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        {where_clause}
        """,
        tuple(params),
    ).fetchone()

    items: list[dict[str, object]] = []
    for row in rows:
        status = str(row["analysis_status"] or "").strip() or "pending"
        error = str(row["analysis_error"] or "").strip()
        if row["preview_status"] == "failed":
            detail = str(row["last_error"] or "").strip() or "Preview generation failed."
            error = f"Preview generation failed: {detail}"
            status = "failed"
        if not error and status == "skipped":
            error = "No compatible analysis image is available."
        if not error and status == "failed":
            error = "Analysis failed without an error detail."
        if not error:
            error = "Not analyzed yet. Run Analyze or Re-Score."
        items.append({
            "path": row["path"],
            "format": row["format"],
            "status": status,
            "error": error,
            "last_analysis_time": row["last_analysis_time"],
        })

    return {"total": int(total_row["row_count"] or 0), "items": items}


def count_review_files(
    connection,
    *,
    root: str | None = None,
    marked: str = "all",
    issues: str = "all",
    query: str | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    formats: list[str] | None = None,
    min_mp: float | None = None,
    max_mp: float | None = None,
    min_width: int | None = None,
    max_width: int | None = None,
    min_height: int | None = None,
    max_height: int | None = None,
    min_edge: int | None = None,
    max_edge: int | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
    metadata: str = "all",
    group_pairs: bool = True,
) -> int:
    """Return the total count of files matching the score-backed review browser filters."""
    started_at = monotonic_seconds()
    filter_request = _normalize_review_filter_request(
        root=root,
        marked=marked,
        issues=issues,
        query=query,
        min_score=min_score,
        max_score=max_score,
        formats=formats,
        min_mp=min_mp,
        max_mp=max_mp,
        min_width=min_width,
        max_width=max_width,
        min_height=min_height,
        max_height=max_height,
        min_edge=min_edge,
        max_edge=max_edge,
        min_size=min_size,
        max_size=max_size,
        metadata=metadata,
        group_pairs=group_pairs,
    )
    where_clause, params = _build_review_browser_where_from_request(filter_request)
    sql = f"""
        SELECT COUNT(*) AS total
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        LEFT JOIN review_state ON review_state.file_id = files.id
        {where_clause}
    """
    row = connection.execute(sql, tuple(params)).fetchone()
    total = int(row["total"] or 0)
    log_duration(
        "review.count",
        started_at,
        scope="root" if root else "catalog",
        marked=marked,
        issues=issues,
        has_query=bool(query),
        total=total,
    )
    return total


def review_selection_revision(
    connection,
    *,
    scope: str,
    root: str | None = None,
    marked: str = "all",
    issues: str = "all",
    query: str | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    formats: list[str] | None = None,
    min_mp: float | None = None,
    max_mp: float | None = None,
    min_width: int | None = None,
    max_width: int | None = None,
    min_height: int | None = None,
    max_height: int | None = None,
    min_edge: int | None = None,
    max_edge: int | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
    metadata: str = "all",
    group_pairs: bool = True,
) -> str:
    started_at = monotonic_seconds()
    filter_request = _normalize_review_filter_request(
        root=root,
        marked=marked,
        issues=issues,
        query=query,
        min_score=min_score,
        max_score=max_score,
        formats=formats,
        min_mp=min_mp,
        max_mp=max_mp,
        min_width=min_width,
        max_width=max_width,
        min_height=min_height,
        max_height=max_height,
        min_edge=min_edge,
        max_edge=max_edge,
        min_size=min_size,
        max_size=max_size,
        metadata=metadata,
        group_pairs=group_pairs,
    )
    if scope == "review-browser":
        where_clause, params = _build_review_browser_where_from_request(filter_request)
        joins = """
            LEFT JOIN scores ON scores.file_id = files.id
            LEFT JOIN review_state ON review_state.file_id = files.id
        """
    elif scope == "review-state":
        where_clause, params = _build_review_state_where_from_request(filter_request)
        joins = "LEFT JOIN review_state ON review_state.file_id = files.id"
    else:
        raise ValueError("scope must be one of: review-browser, review-state")

    selected_ids = connection.execute(
        f"""
        SELECT DISTINCT files.id
        FROM files
        {joins}
        {where_clause}
        ORDER BY files.id ASC
        """,
        tuple(params),
    )
    digest = hashlib.sha256()
    total = 0
    for row in selected_ids:
        digest.update(str(int(row[0])).encode("ascii"))
        digest.update(b"\0")
        total += 1
    scope_key = "catalog"
    if root:
        resolved_roots = [normalize_resolved_path(Path(p).expanduser().resolve()) for p in root.split("|") if p.strip()]
        scope_key = "|".join(resolved_roots) if resolved_roots else "catalog"
    revision = f"{scope}|{scope_key}|{total}|{digest.hexdigest()}"
    log_duration(
        "review.selection_revision",
        started_at,
        scope=scope,
        root_scoped=bool(root),
        marked=marked,
    )
    return revision


def list_review_files(
    connection,
    *,
    root: str | None = None,
    sort: str = "score_asc",
    marked: str = "all",
    issues: str = "all",
    query: str | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    formats: list[str] | None = None,
    min_mp: float | None = None,
    max_mp: float | None = None,
    min_width: int | None = None,
    max_width: int | None = None,
    min_height: int | None = None,
    max_height: int | None = None,
    min_edge: int | None = None,
    max_edge: int | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
    metadata: str = "all",
    group_pairs: bool = True,
    limit: int = 60,
    offset: int = 0,
) -> list[dict[str, object]]:
    started_at = monotonic_seconds()
    order_by = SORT_ORDERS.get(sort, SORT_ORDERS["score_asc"])
    filter_request = _normalize_review_filter_request(
        root=root,
        marked=marked,
        issues=issues,
        query=query,
        min_score=min_score,
        max_score=max_score,
        formats=formats,
        min_mp=min_mp,
        max_mp=max_mp,
        min_width=min_width,
        max_width=max_width,
        min_height=min_height,
        max_height=max_height,
        min_edge=min_edge,
        max_edge=max_edge,
        min_size=min_size,
        max_size=max_size,
        metadata=metadata,
        group_pairs=group_pairs,
    )
    where_clause, params = _build_review_browser_where_from_request(filter_request)
    sql_parts = [
        """
        SELECT files.id, files.path, files.format, files.preview_status, files.preview_path,
               files.width, files.height, files.size_bytes, files.capture_time, files.last_error,
               scores.overall_score,
               scores.learned_backend, scores.learned_score_normalized, scores.learned_confidence,
               COALESCE(review_state.decision_state, 'pending') AS decision_state,
               COALESCE(review_state.delete_marked, 0) AS delete_marked,
               COALESCE(review_state.export_marked, 0) AS export_marked,
               review_state.updated_time,
               companion_file.id AS companion_id,
               companion_file.path AS companion_path,
               companion_file.format AS companion_format,
               companion_file.size_bytes AS companion_size_bytes,
               companion_file.width AS companion_width,
               companion_file.height AS companion_height
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        LEFT JOIN review_state ON review_state.file_id = files.id
        LEFT JOIN file_pairs
          ON file_pairs.primary_file_id = files.id
         AND file_pairs.companion_file_id = (
             SELECT MIN(fp.companion_file_id)
               FROM file_pairs fp
              WHERE fp.primary_file_id = files.id
         )
        LEFT JOIN files AS companion_file ON companion_file.id = file_pairs.companion_file_id
        """,
        where_clause,
    ]

    sql_parts.append(f"ORDER BY {order_by}")
    sql_parts.append("LIMIT ? OFFSET ?")
    params.extend([limit, offset])

    rows = connection.execute(" ".join(sql_parts), tuple(params)).fetchall()
    payload: list[dict[str, object]] = []
    for row in rows:
        item = dict(row)
        c_id = item.pop("companion_id", None)
        c_path = item.pop("companion_path", None)
        c_fmt = item.pop("companion_format", None)
        c_sz = item.pop("companion_size_bytes", None)
        c_w = item.pop("companion_width", None)
        c_h = item.pop("companion_height", None)
        if c_id is not None:
            item["is_pair"] = True
            item["companion"] = {
                "id": int(c_id),
                "path": c_path,
                "format": c_fmt,
                "size_bytes": c_sz,
                "width": c_w,
                "height": c_h,
            }
        else:
            item["is_pair"] = False
            item["companion"] = None
        payload.append(item)
    log_duration(
        "review.list",
        started_at,
        scope="root" if root else "catalog",
        sort=sort if sort in SORT_ORDERS else "score_asc",
        offset=offset,
        limit=limit,
        result_count=len(payload),
    )
    return payload


def list_review_browser_file_ids(
    connection,
    *,
    root: str | None = None,
    marked: str = "all",
    issues: str = "all",
    query: str | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    formats: list[str] | None = None,
    min_mp: float | None = None,
    max_mp: float | None = None,
    min_width: int | None = None,
    max_width: int | None = None,
    min_height: int | None = None,
    max_height: int | None = None,
    min_edge: int | None = None,
    max_edge: int | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
    metadata: str = "all",
    group_pairs: bool = True,
    limit: int | None = None,
    after_id: int | None = None,
) -> list[int]:
    """Return score-backed review browser ids in ascending keyset order."""
    filter_request = _normalize_review_filter_request(
        root=root,
        marked=marked,
        issues=issues,
        query=query,
        min_score=min_score,
        max_score=max_score,
        formats=formats,
        min_mp=min_mp,
        max_mp=max_mp,
        min_width=min_width,
        max_width=max_width,
        min_height=min_height,
        max_height=max_height,
        min_edge=min_edge,
        max_edge=max_edge,
        min_size=min_size,
        max_size=max_size,
        metadata=metadata,
        group_pairs=group_pairs,
    )
    where_clause, params = _build_review_browser_where_from_request(
        filter_request,
        after_id=after_id,
    )
    sql = f"""
        SELECT files.id
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        LEFT JOIN review_state ON review_state.file_id = files.id
        {where_clause}
        ORDER BY files.id ASC
    """
    if limit is not None:
        sql = f"{sql}\n        LIMIT ?"
        params.append(limit)
    rows = connection.execute(sql, tuple(params)).fetchall()
    return [int(row["id"]) for row in rows]


def list_review_state_file_ids(
    connection,
    *,
    marked: str,
    root: str | None = None,
    query: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    after_id: int | None = None,
) -> list[int]:
    """Return file ids filtered by user review-state only, without requiring score rows."""
    filter_request = _normalize_review_filter_request(
        root=root,
        marked=marked,
        query=query,
    )
    where_clause, params = _build_review_state_where_from_request(
        filter_request,
        after_id=after_id,
    )
    sql = f"""
        SELECT files.id
        FROM files
        LEFT JOIN review_state ON review_state.file_id = files.id
        {where_clause}
        ORDER BY files.id ASC
    """
    if limit is not None:
        if after_id is not None and after_id > 0:
            sql = f"{sql}\n        LIMIT ?"
            params.append(limit)
        else:
            sql = f"{sql}\n        LIMIT ? OFFSET ?"
            params.extend([limit, offset])
    rows = connection.execute(sql, tuple(params)).fetchall()
    return [int(row["id"]) for row in rows]


def get_review_file_detail(connection, file_id: int) -> dict[str, object] | None:
    row = connection.execute(
        """
        SELECT files.id, files.path, files.format, files.preview_status, files.preview_path,
               files.width, files.height, files.size_bytes, files.capture_time, files.last_error,
               scores.overall_score,
               scores.learned_backend, scores.learned_raw_score, scores.learned_score_normalized,
               scores.learned_confidence,
               COALESCE(review_state.decision_state, 'pending') AS decision_state,
               COALESCE(review_state.delete_marked, 0) AS delete_marked,
               COALESCE(review_state.export_marked, 0) AS export_marked,
               review_state.updated_time,
               companion_file.id AS companion_id,
               companion_file.path AS companion_path,
               companion_file.format AS companion_format,
               companion_file.size_bytes AS companion_size_bytes,
               companion_file.width AS companion_width,
               companion_file.height AS companion_height
        FROM files
        LEFT JOIN scores ON scores.file_id = files.id
        LEFT JOIN review_state ON review_state.file_id = files.id
        LEFT JOIN file_pairs
          ON file_pairs.primary_file_id = files.id
         AND file_pairs.companion_file_id = (
             SELECT MIN(fp.companion_file_id)
               FROM file_pairs fp
              WHERE fp.primary_file_id = files.id
         )
        LEFT JOIN files AS companion_file ON companion_file.id = file_pairs.companion_file_id
        WHERE files.id = ?
        """,
        (file_id,),
    ).fetchone()
    if row is None:
        return None
    item = dict(row)
    c_id = item.pop("companion_id", None)
    c_path = item.pop("companion_path", None)
    c_fmt = item.pop("companion_format", None)
    c_sz = item.pop("companion_size_bytes", None)
    c_w = item.pop("companion_width", None)
    c_h = item.pop("companion_height", None)
    if c_id is not None:
        item["is_pair"] = True
        item["companion"] = {
            "id": int(c_id),
            "path": c_path,
            "format": c_fmt,
            "size_bytes": c_sz,
            "width": c_w,
            "height": c_h,
        }
    else:
        item["is_pair"] = False
        item["companion"] = None
    return item


def update_review_state(
    connection,
    *,
    file_id: int,
    decision_state: str | None = None,
    delete_marked: bool | None = None,
    export_marked: bool | None = None,
    updated_time: str,
    group_pairs: bool = True,
) -> None:
    if file_id <= 0:
        raise ValueError("file_id must be a positive integer")

    if decision_state is not None and decision_state not in VALID_DECISION_STATES:
        raise ValueError(f"decision_state must be one of: {', '.join(sorted(VALID_DECISION_STATES))}")

    if delete_marked is True and export_marked is True:
        raise ValueError("delete_marked and export_marked cannot both be true")

    file_row = connection.execute(
        "SELECT 1 FROM files WHERE id = ?",
        (file_id,),
    ).fetchone()
    if file_row is None:
        raise ValueError("file_id does not exist in the cache")

    target_ids = get_all_paired_file_ids(connection, [file_id]) if group_pairs else [file_id]
    for target_fid in target_ids:
        existing = connection.execute(
            "SELECT decision_state, delete_marked, export_marked FROM review_state WHERE file_id = ?",
            (target_fid,),
        ).fetchone()

        final_decision_state = decision_state if decision_state is not None else (existing["decision_state"] if existing else "pending")
        final_delete_marked = int(delete_marked if delete_marked is not None else (existing["delete_marked"] if existing else 0))
        final_export_marked = int(export_marked if export_marked is not None else (existing["export_marked"] if existing else 0))

        if final_delete_marked and final_export_marked:
            raise ValueError("delete_marked and export_marked cannot both be true")

        connection.execute(
            """
            INSERT INTO review_state(file_id, decision_state, delete_marked, export_marked, updated_time)
            VALUES(?, ?, ?, ?, ?)
            ON CONFLICT(file_id) DO UPDATE SET
                decision_state = excluded.decision_state,
                delete_marked = excluded.delete_marked,
                export_marked = excluded.export_marked,
                updated_time = excluded.updated_time
            """,
            (
                target_fid,
                final_decision_state,
                final_delete_marked,
                final_export_marked,
                updated_time,
            ),
        )


def update_review_state_batch(
    connection,
    *,
    file_ids: Iterable[int],
    decision_state: str | None = None,
    delete_marked: bool | None = None,
    export_marked: bool | None = None,
    updated_time: str,
    group_pairs: bool = True,
) -> int:
    normalized_ids = normalize_file_ids(file_ids)
    if decision_state is not None and decision_state not in VALID_DECISION_STATES:
        raise ValueError(f"decision_state must be one of: {', '.join(sorted(VALID_DECISION_STATES))}")

    if delete_marked is True and export_marked is True:
        raise ValueError("delete_marked and export_marked cannot both be true")

    existing_file_ids: set[int] = set()
    for id_batch in iter_sqlite_id_batches(connection, normalized_ids):
        placeholders = ",".join("?" for _ in id_batch)
        rows = connection.execute(
            f"SELECT id FROM files WHERE id IN ({placeholders})",
            tuple(id_batch),
        ).fetchall()
        existing_file_ids.update(int(row["id"]) for row in rows)
    if len(existing_file_ids) != len(normalized_ids):
        raise ValueError("One or more file_ids do not exist in the cache")

    existing_by_id = {}
    target_ids = get_all_paired_file_ids(connection, normalized_ids) if group_pairs else normalized_ids
    for id_batch in iter_sqlite_id_batches(connection, target_ids):
        placeholders = ",".join("?" for _ in id_batch)
        existing_rows = connection.execute(
            f"SELECT file_id, decision_state, delete_marked, export_marked FROM review_state WHERE file_id IN ({placeholders})",
            tuple(id_batch),
        ).fetchall()
        existing_by_id.update({int(row["file_id"]): row for row in existing_rows})

    upserts: list[tuple[int, str, int, int, str]] = []
    for file_id in target_ids:
        existing = existing_by_id.get(file_id)
        final_decision_state = decision_state if decision_state is not None else (existing["decision_state"] if existing else "pending")
        final_delete_marked = int(delete_marked if delete_marked is not None else (existing["delete_marked"] if existing else 0))
        final_export_marked = int(export_marked if export_marked is not None else (existing["export_marked"] if existing else 0))

        if final_delete_marked and final_export_marked:
            raise ValueError("delete_marked and export_marked cannot both be true")

        upserts.append((file_id, final_decision_state, final_delete_marked, final_export_marked, updated_time))

    connection.executemany(
        """
        INSERT INTO review_state(file_id, decision_state, delete_marked, export_marked, updated_time)
        VALUES(?, ?, ?, ?, ?)
        ON CONFLICT(file_id) DO UPDATE SET
            decision_state = excluded.decision_state,
            delete_marked = excluded.delete_marked,
            export_marked = excluded.export_marked,
            updated_time = excluded.updated_time
        """,
        upserts,
    )

    return len(normalized_ids)
