from __future__ import annotations

from pathlib import Path

from shotsieve.db import (
    candidate_companion_path_keys,
    connect,
    get_all_paired_file_ids,
    initialize_database,
    normalize_resolved_path,
    reconcile_catalog_pairs,
)
from shotsieve.export import export_files
from shotsieve.review import (
    count_review_files,
    get_review_file_detail,
    list_review_files,
    review_selection_revision,
    update_review_state,
    update_review_state_batch,
)
from shotsieve.review_cache import delete_files
from shotsieve.scoring import LearnedScoreResult, fetch_score_rows, upsert_score_row
from shotsieve.web import build_options_payload


def _create_sample_pair(
    db_path: Path,
    folder: Path,
    stem: str = "DSC_0001",
    raw_ext: str = ".arw",
    rendered_ext: str = ".jpg",
) -> tuple[int, int, Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    raw_file = folder / f"{stem}{raw_ext}"
    rendered_file = folder / f"{stem}{rendered_ext}"
    raw_file.write_bytes(b"RAW_DATA_12345")
    rendered_file.write_bytes(b"JPEG_DATA_67890")

    connection = connect(db_path)
    try:
        cur1 = connection.execute(
            """
            INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status)
            VALUES(?, ?, ?, ?, 1000.0, 4000, 3000, 'ready')
            """,
            (str(rendered_file), normalize_resolved_path(rendered_file), rendered_ext.lstrip("."), len(rendered_file.read_bytes())),
        )
        rendered_id = cur1.lastrowid

        cur2 = connection.execute(
            """
            INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status)
            VALUES(?, ?, ?, ?, 1000.0, 4000, 3000, 'ready')
            """,
            (str(raw_file), normalize_resolved_path(raw_file), raw_ext.lstrip("."), len(raw_file.read_bytes())),
        )
        raw_id = cur2.lastrowid

        connection.execute(
            """
            INSERT INTO scan_runs(started_time, completed_time, root_path, status)
            VALUES('2026-01-01T00:00:00Z', '2026-01-01T00:01:00Z', ?, 'completed')
            """,
            (str(folder),),
        )
        connection.commit()
    finally:
        connection.close()

    return rendered_id, raw_id, rendered_file, raw_file


def test_candidate_companion_path_keys(tmp_path: Path) -> None:
    raw_path = tmp_path / "DSC_0042.ARW"
    candidates = candidate_companion_path_keys(raw_path)
    assert len(candidates) > 0
    jpg_key = normalize_resolved_path(tmp_path / "DSC_0042.jpg")
    heic_key = normalize_resolved_path(tmp_path / "DSC_0042.heic")
    assert jpg_key in candidates
    assert heic_key in candidates

    jpg_path = tmp_path / "DSC_0042.JPG"
    raw_candidates = candidate_companion_path_keys(jpg_path)
    assert len(raw_candidates) > 0
    arw_key = normalize_resolved_path(tmp_path / "DSC_0042.arw")
    cr3_key = normalize_resolved_path(tmp_path / "DSC_0042.cr3")
    assert arw_key in raw_candidates
    assert cr3_key in raw_candidates


def test_reconcile_and_link_file_pairs(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, _, _ = _create_sample_pair(db_path, tmp_path / "photos")

    connection = connect(db_path)
    try:
        newly_linked = reconcile_catalog_pairs(connection)
        connection.commit()
        assert newly_linked == 1

        pairs = connection.execute("SELECT primary_file_id, companion_file_id FROM file_pairs").fetchall()
        assert len(pairs) == 1
        assert int(pairs[0]["primary_file_id"]) == rendered_id
        assert int(pairs[0]["companion_file_id"]) == raw_id

        # Idempotent: running again links 0 additional
        assert reconcile_catalog_pairs(connection) == 0

        paired_ids = get_all_paired_file_ids(connection, [rendered_id])
        assert set(paired_ids) == {rendered_id, raw_id}

        paired_ids_from_raw = get_all_paired_file_ids(connection, [raw_id])
        assert set(paired_ids_from_raw) == {rendered_id, raw_id}
    finally:
        connection.close()


def test_review_queries_with_grouping(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, _, _ = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.execute(
            "INSERT INTO scores(file_id, overall_score, learned_score_normalized) VALUES(?, 85.0, 85.0)",
            (rendered_id,),
        )
        connection.execute(
            "INSERT INTO scores(file_id, overall_score, learned_score_normalized) VALUES(?, 85.0, 85.0)",
            (raw_id,),
        )
        connection.commit()

        # Grouping enabled (default): 1 tile returned
        total = count_review_files(connection, group_pairs=True)
        assert total == 1

        files = list_review_files(connection, group_pairs=True)
        assert len(files) == 1
        assert files[0]["id"] == rendered_id
        assert files[0]["is_pair"] is True
        assert files[0]["companion"] is not None
        assert files[0]["companion"]["id"] == raw_id
        assert files[0]["companion"]["format"] == "arw"

        # Grouping disabled: 2 tiles returned
        total_unpaired = count_review_files(connection, group_pairs=False)
        assert total_unpaired == 2

        files_unpaired = list_review_files(connection, group_pairs=False)
        assert len(files_unpaired) == 2

        detail = get_review_file_detail(connection, rendered_id)
        assert detail is not None
        assert detail["is_pair"] is True
        assert detail["companion"]["id"] == raw_id
    finally:
        connection.close()


def test_update_review_state_synchronizes_pairs(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, _, _ = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.commit()

        update_review_state(connection, file_id=rendered_id, decision_state="export", export_marked=True, updated_time="2026-11-14T00:00:00Z")
        connection.commit()

        rendered_state = connection.execute("SELECT decision_state, export_marked FROM review_state WHERE file_id = ?", (rendered_id,)).fetchone()
        raw_state = connection.execute("SELECT decision_state, export_marked FROM review_state WHERE file_id = ?", (raw_id,)).fetchone()

        assert rendered_state["decision_state"] == "export"
        assert rendered_state["export_marked"] == 1
        assert raw_state["decision_state"] == "export"
        assert raw_state["export_marked"] == 1

        # Test batch update sync
        update_review_state_batch(connection, file_ids=[rendered_id], decision_state="delete", delete_marked=True, export_marked=False, updated_time="2026-11-14T01:00:00Z")
        connection.commit()

        rendered_del = connection.execute("SELECT decision_state, delete_marked FROM review_state WHERE file_id = ?", (rendered_id,)).fetchone()
        raw_del = connection.execute("SELECT decision_state, delete_marked FROM review_state WHERE file_id = ?", (raw_id,)).fetchone()

        assert rendered_del["decision_state"] == "delete"
        assert rendered_del["delete_marked"] == 1
        assert raw_del["decision_state"] == "delete"
        assert raw_del["delete_marked"] == 1
    finally:
        connection.close()


def test_export_pair_modes(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, rendered_file, raw_file = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.commit()

        dest_both = tmp_path / "dest_both"
        dest_both.mkdir()
        summary_both = export_files(connection, file_ids=[rendered_id], destination=str(dest_both), mode="copy", pair_mode="both")
        assert summary_both.copied == 2
        assert (dest_both / rendered_file.name).exists()
        assert (dest_both / raw_file.name).exists()

        dest_raw = tmp_path / "dest_raw"
        dest_raw.mkdir()
        summary_raw = export_files(connection, file_ids=[rendered_id], destination=str(dest_raw), mode="copy", pair_mode="raw_only")
        assert summary_raw.copied == 1
        assert not (dest_raw / rendered_file.name).exists()
        assert (dest_raw / raw_file.name).exists()

        dest_rendered = tmp_path / "dest_rendered"
        dest_rendered.mkdir()
        summary_rendered = export_files(connection, file_ids=[rendered_id], destination=str(dest_rendered), mode="copy", pair_mode="rendered_only")
        assert summary_rendered.copied == 1
        assert (dest_rendered / rendered_file.name).exists()
        assert not (dest_rendered / raw_file.name).exists()
    finally:
        connection.close()


def test_delete_pair_removes_both_files(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, rendered_file, raw_file = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.commit()

        delete_files(connection, file_ids=[rendered_id], delete_from_disk=True)
        connection.commit()

        assert not rendered_file.exists()
        assert not raw_file.exists()

        count = connection.execute("SELECT COUNT(*) AS c FROM files WHERE id IN (?, ?)", (rendered_id, raw_id)).fetchone()["c"]
        assert count == 0

        pairs_count = connection.execute("SELECT COUNT(*) AS c FROM file_pairs WHERE primary_file_id = ? OR companion_file_id = ?", (rendered_id, raw_id)).fetchone()["c"]
        assert pairs_count == 0
    finally:
        connection.close()


def test_fetch_score_rows_with_grouping(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    photo_dir = tmp_path / "photos"
    rendered_id, raw_id, _, _ = _create_sample_pair(db_path, photo_dir)
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.commit()

        # Grouping enabled (default): only primary (rendered) file is queued
        rows_grouped = fetch_score_rows(connection, limit=10, raw_root=photo_dir, group_pairs=True)
        assert len(rows_grouped) == 1
        assert rows_grouped[0]["id"] == rendered_id

        # Grouping disabled: both files are queued
        rows_all = fetch_score_rows(connection, limit=10, raw_root=photo_dir, group_pairs=False)
        assert len(rows_all) == 2
    finally:
        connection.close()


def test_scoring_mirrors_to_companion_raw(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, _, _ = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.commit()

        rendered_row = connection.execute("SELECT id, modified_time, size_bytes FROM files WHERE id = ?", (rendered_id,)).fetchone()
        learned = LearnedScoreResult(raw_score=88.5, normalized_score=88.5, confidence=1.0)
        upsert_score_row(
            connection,
            rendered_row,
            learned=learned,
            learned_backend="musiq",
            learned_model_version="1.0",
        )
        connection.commit()

        raw_score = connection.execute(
            "SELECT overall_score, learned_backend, model_version FROM scores WHERE file_id = ?",
            (raw_id,),
        ).fetchone()
        assert raw_score is not None
        assert raw_score["overall_score"] == 88.5
        assert raw_score["learned_backend"] == "musiq"
        assert raw_score["model_version"] == "learned:1.0"
    finally:
        connection.close()


def test_build_options_payload_includes_pair_settings(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)
    options = build_options_payload(db_path=db_path)
    assert options["default_group_pairs"] is True
    assert options["default_pair_export_mode"] == "both"
    assert options["pair_export_modes"] == ["both", "raw_only", "rendered_only"]


def test_selection_revision_with_grouping(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, _, _ = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        connection.execute(
            "INSERT INTO scores(file_id, overall_score, learned_score_normalized) VALUES(?, 85.0, 85.0)",
            (rendered_id,),
        )
        connection.execute(
            "INSERT INTO scores(file_id, overall_score, learned_score_normalized) VALUES(?, 85.0, 85.0)",
            (raw_id,),
        )
        connection.commit()

        rev_grouped = review_selection_revision(connection, scope="review-browser", group_pairs=True)
        rev_ungrouped = review_selection_revision(connection, scope="review-browser", group_pairs=False)
        assert "|1|" in rev_grouped
        assert "|2|" in rev_ungrouped
        assert rev_grouped != rev_ungrouped

        rev_marked_before = review_selection_revision(connection, scope="review-browser", marked="export", group_pairs=True)
        assert "|0|" in rev_marked_before

        update_review_state(connection, file_id=rendered_id, decision_state="export", export_marked=True, updated_time="2026-11-14T00:00:00Z")
        connection.commit()

        rev_marked_after = review_selection_revision(connection, scope="review-browser", marked="export", group_pairs=True)
        assert "|1|" in rev_marked_after
        assert rev_marked_after != rev_marked_before
    finally:
        connection.close()


def test_ungrouped_delete_and_review_state_preserve_companion(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, jpg_path, raw_path = _create_sample_pair(db_path, tmp_path / "photos")
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)

        update_review_state(
            connection,
            file_id=rendered_id,
            decision_state="delete",
            delete_marked=True,
            updated_time="2026-12-01T00:00:00Z",
            group_pairs=False,
        )
        connection.commit()

        raw_state = connection.execute(
            "SELECT decision_state, delete_marked FROM review_state WHERE file_id = ?",
            (raw_id,),
        ).fetchone()
        assert raw_state is None

        update_review_state_batch(
            connection,
            file_ids=[rendered_id],
            decision_state="export",
            delete_marked=False,
            export_marked=True,
            updated_time="2026-12-01T00:00:01Z",
            group_pairs=False,
        )
        connection.commit()
        assert connection.execute("SELECT 1 FROM review_state WHERE file_id = ?", (raw_id,)).fetchone() is None

        delete_files(connection, file_ids=[rendered_id], delete_from_disk=True, group_pairs=False)
        assert not jpg_path.exists()
        assert raw_path.exists()
        assert connection.execute("SELECT 1 FROM files WHERE id = ?", (raw_id,)).fetchone() is not None
    finally:
        connection.close()


def test_partial_pair_move_unlinks_file_pairs_so_source_delete_preserves_moved_file(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    rendered_id, raw_id, jpg_path, raw_path = _create_sample_pair(db_path, tmp_path / "photos")
    dest_dir = tmp_path / "moved_raws"
    dest_dir.mkdir()
    connection = connect(db_path)
    try:
        reconcile_catalog_pairs(connection)
        summary = export_files(
            connection,
            file_ids=[rendered_id],
            destination=dest_dir,
            mode="move",
            pair_mode="raw_only",
        )
        assert summary.moved == 1
        moved_raw = dest_dir / raw_path.name
        assert moved_raw.exists()
        assert not raw_path.exists()
        assert jpg_path.exists()

        # Pair link must be removed once the companion moved to another directory.
        pair_count = connection.execute("SELECT COUNT(*) FROM file_pairs").fetchone()[0]
        assert pair_count == 0

        # Deleting the remaining JPEG (even with group_pairs=True) must not touch the moved RAW.
        delete_files(connection, file_ids=[rendered_id], delete_from_disk=True, group_pairs=True)
        assert not jpg_path.exists()
        assert moved_raw.exists()
        assert connection.execute("SELECT 1 FROM files WHERE id = ?", (raw_id,)).fetchone() is not None
    finally:
        connection.close()


def test_multi_raw_companions_no_duplicate_review_rows_and_raw_only_exports_all(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    photo_dir = tmp_path / "photos"
    rendered_id, cr3_id, _, cr3_path = _create_sample_pair(db_path, photo_dir, stem="IMG_MULTI", raw_ext=".CR3")
    dng_path = photo_dir / "IMG_MULTI.DNG"
    dng_path.write_bytes(b"fake dng content")
    dest_dir = tmp_path / "out_raws"
    dest_dir.mkdir()

    connection = connect(db_path)
    try:
        dng_id = connection.execute(
            "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) VALUES(?, ?, 'dng', 16, 1700000000.0, 4000, 3000, 'new')",
            (str(dng_path), normalize_resolved_path(dng_path)),
        ).lastrowid
        connection.execute(
            "INSERT INTO scores(file_id, overall_score, learned_score_normalized) VALUES(?, 88.0, 88.0)",
            (rendered_id,),
        )
        connection.commit()

        reconcile_catalog_pairs(connection)
        connection.commit()

        # Review listing must emit 1 card matching count_review_files.
        items = list_review_files(connection, group_pairs=True)
        total = count_review_files(connection, group_pairs=True)
        assert total == 1
        assert len(items) == 1
        assert items[0]["id"] == rendered_id

        # RAW format filter under group_pairs=True must include the paired card.
        raw_filtered = list_review_files(connection, formats=["raw"], group_pairs=True)
        assert len(raw_filtered) == 1
        assert raw_filtered[0]["id"] == rendered_id

        # raw_only export must copy both RAW companions without dropping the second.
        summary = export_files(connection, file_ids=[rendered_id], destination=dest_dir, mode="copy", pair_mode="raw_only")
        assert summary.copied == 2
        assert (dest_dir / cr3_path.name).exists()
        assert (dest_dir / dng_path.name).exists()

        # Both RAWs inherited the JPEG's score on reconciliation.
        for rid in (cr3_id, int(dng_id)):
            score_row = connection.execute("SELECT overall_score FROM scores WHERE file_id = ?", (rid,)).fetchone()
            assert score_row is not None and score_row["overall_score"] == 88.0
    finally:
        connection.close()


def test_get_all_paired_file_ids_preserves_order_over_500_ids(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)

    connection = connect(db_path)
    try:
        rows = [
            (f"/photos/img_{idx:04d}.jpg", f"img_{idx:04d}.jpg", "jpg", 10, 1000.0, 10, 10, "ready")
            for idx in range(1, 611)
        ]
        connection.executemany(
            "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        # Link id 1 -> 605, id 500 -> 602, id 609 -> 608 (so 609 is a primary discovered from companion 608)
        connection.executemany(
            "INSERT INTO file_pairs(primary_file_id, companion_file_id, pair_type, created_time) "
            "VALUES(?, ?, 'raw_pair', '2026-01-01T00:00:00Z')",
            [(1, 605), (500, 602), (609, 608)],
        )
        connection.commit()

        input_ids = list(range(600, 0, -1))
        input_ids.append(608)
        input_ids.append(500)  # duplicate to verify dedup
        paired = get_all_paired_file_ids(connection, input_ids)
    finally:
        connection.close()

    expected_inputs = list(range(600, 0, -1)) + [608]
    assert paired[: len(expected_inputs)] == expected_inputs
    assert paired[len(expected_inputs) :] == [602, 605, 609]


def test_export_pair_modes_batch_file_pairs_queries_and_preserve_order(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    initialize_database(db_path)
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    dest_raw = tmp_path / "dest_raw"
    dest_raw.mkdir()
    dest_rendered = tmp_path / "dest_rendered"
    dest_rendered.mkdir()

    connection = connect(db_path)
    primary_ids: list[int] = []
    raw_ids: list[int] = []
    try:
        for idx in range(25):
            jpg = photo_dir / f"IMG_{idx:03d}.jpg"
            raw = photo_dir / f"IMG_{idx:03d}.arw"
            jpg.write_bytes(b"JPG")
            raw.write_bytes(b"RAW")
            pid = int(
                connection.execute(
                    "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) "
                    "VALUES(?, ?, 'jpg', 3, 1000.0, 10, 10, 'ready')",
                    (str(jpg), normalize_resolved_path(jpg)),
                ).lastrowid
            )
            rid = int(
                connection.execute(
                    "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) "
                    "VALUES(?, ?, 'arw', 3, 1000.0, 10, 10, 'ready')",
                    (str(raw), normalize_resolved_path(raw)),
                ).lastrowid
            )
            connection.execute(
                "INSERT INTO file_pairs(primary_file_id, companion_file_id, pair_type, created_time) "
                "VALUES(?, ?, 'raw_pair', '2026-01-01T00:00:00Z')",
                (pid, rid),
            )
            primary_ids.append(pid)
            raw_ids.append(rid)
        connection.commit()

        traced_raw: list[str] = []
        connection.set_trace_callback(traced_raw.append)
        raw_summary = export_files(
            connection,
            file_ids=list(reversed(primary_ids)) + [primary_ids[-1]],
            destination=dest_raw,
            mode="copy",
            pair_mode="raw_only",
        )
        connection.set_trace_callback(None)
        assert raw_summary.copied == 25
        assert [item.file_id for item in raw_summary.items] == list(reversed(raw_ids))
        assert len([stmt for stmt in traced_raw if "file_pairs" in stmt]) == 1

        traced_rendered: list[str] = []
        connection.set_trace_callback(traced_rendered.append)
        rendered_summary = export_files(
            connection,
            file_ids=list(reversed(raw_ids)) + [raw_ids[-1]],
            destination=dest_rendered,
            mode="copy",
            pair_mode="rendered_only",
        )
        connection.set_trace_callback(None)
        assert rendered_summary.copied == 25
        assert [item.file_id for item in rendered_summary.items] == list(reversed(primary_ids))
        assert len([stmt for stmt in traced_rendered if "file_pairs" in stmt]) == 1
    finally:
        connection.close()


def test_reconcile_catalog_pairs_batches_queries_and_mirrors_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    initialize_database(db_path)

    connection = connect(db_path)
    primary_ids: list[int] = []
    raw_ids: list[int] = []
    try:
        for idx in range(50):
            jpg = photo_dir / f"IMG_{idx:03d}.jpg"
            raw = photo_dir / f"IMG_{idx:03d}.arw"
            jpg.write_bytes(b"JPG")
            raw.write_bytes(b"RAW_BYTES")
            pid = int(
                connection.execute(
                    "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) "
                    "VALUES(?, ?, 'jpg', 3, 1000.0, 10, 10, 'ready')",
                    (str(jpg), normalize_resolved_path(jpg)),
                ).lastrowid
            )
            rid = int(
                connection.execute(
                    "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) "
                    "VALUES(?, ?, 'arw', 9, 2000.0, 10, 10, 'ready')",
                    (str(raw), normalize_resolved_path(raw)),
                ).lastrowid
            )
            if idx % 2 == 0:
                connection.execute(
                    """
                    INSERT INTO scores(
                        file_id, overall_score, learned_backend, learned_raw_score,
                        learned_score_normalized, learned_confidence, source_modified_time,
                        source_size_bytes, preset_name, model_version,
                        image_conversion_version, computed_time
                    )
                    VALUES(?, 82.5, 'topiq_nr', 0.825, 82.5, 0.9, 1000.0, 3, 'learned_only', 'v1', 'c1', '2026-01-01T00:00:00Z')
                    """,
                    (pid,),
                )
                connection.execute(
                    """
                    INSERT INTO review_state(file_id, decision_state, delete_marked, export_marked, updated_time)
                    VALUES(?, 'export', 0, 1, '2026-01-01T00:00:00Z')
                    """,
                    (pid,),
                )
            primary_ids.append(pid)
            raw_ids.append(rid)
        connection.commit()

        traced: list[str] = []
        connection.set_trace_callback(traced.append)
        newly_linked = reconcile_catalog_pairs(connection)
        connection.set_trace_callback(None)
        connection.commit()

        assert newly_linked == 50
        # Batched reconciliation issues bounded SQL statements rather than O(N) per-pair queries
        # (SQLite's review_state trigger re-emits the same INSERT trace string once per row).
        assert len([stmt for stmt in traced if "WHERE path_key IN" in stmt]) == 1
        assert len([stmt for stmt in traced if "INSERT INTO file_pairs" in stmt]) == 1
        assert len([stmt for stmt in traced if "INSERT OR IGNORE INTO scores" in stmt]) == 1
        assert len(set(traced)) <= 10

        # Spot-check mirrored score & review_state metadata on late-linked RAW companions.
        mirrored_score = connection.execute(
            "SELECT overall_score, source_modified_time, source_size_bytes FROM scores WHERE file_id = ?",
            (raw_ids[0],),
        ).fetchone()
        assert mirrored_score is not None
        assert mirrored_score["overall_score"] == 82.5
        assert mirrored_score["source_modified_time"] == 2000.0
        assert mirrored_score["source_size_bytes"] == 9

        mirrored_review = connection.execute(
            "SELECT decision_state, export_marked FROM review_state WHERE file_id = ?",
            (raw_ids[0],),
        ).fetchone()
        assert mirrored_review is not None
        assert mirrored_review["decision_state"] == "export"
        assert int(mirrored_review["export_marked"]) == 1
    finally:
        connection.close()


def test_reconcile_catalog_pairs_syncs_multi_raw_companions_transitively(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    photo_dir = tmp_path / "photos"
    photo_dir.mkdir()
    initialize_database(db_path)

    connection = connect(db_path)
    try:
        def insert_file(name: str, fmt: str, size: int, mtime: float) -> int:
            path = photo_dir / name
            path.write_bytes(b"x" * size)
            return int(
                connection.execute(
                    "INSERT INTO files(path, path_key, format, size_bytes, modified_time, width, height, scan_status) "
                    "VALUES(?, ?, ?, ?, ?, 10, 10, 'ready')",
                    (str(path), normalize_resolved_path(path), fmt, size, mtime),
                ).lastrowid
            )

        def insert_score(file_id: int, score: float, mtime: float, size: int) -> None:
            connection.execute(
                """
                INSERT INTO scores(
                    file_id, overall_score, learned_backend, learned_raw_score,
                    learned_score_normalized, learned_confidence, source_modified_time,
                    source_size_bytes, preset_name, model_version,
                    image_conversion_version, computed_time
                )
                VALUES(?, ?, 'topiq_nr', ?, ?, 0.9, ?, ?, 'learned_only', 'v1', 'c1', '2026-01-01T00:00:00Z')
                """,
                (file_id, score, score / 100.0, score, mtime, size),
            )

        # Case 1 (forward ID order): scored/reviewed ARW + unscored JPG + unscored DNG.
        fwd_arw = insert_file("IMG_FWD.arw", "arw", 11, 1001.0)
        fwd_jpg = insert_file("IMG_FWD.jpg", "jpg", 3, 1002.0)
        fwd_dng = insert_file("IMG_FWD.dng", "dng", 13, 1003.0)
        insert_score(fwd_arw, 80.0, 1001.0, 11)
        connection.execute(
            "INSERT INTO review_state(file_id, decision_state, delete_marked, export_marked, updated_time) "
            "VALUES(?, 'export', 0, 1, '2026-01-01T00:00:00Z')",
            (fwd_arw,),
        )

        # Case 2 (reverse ID order): unscored DNG + unscored JPG + scored/reviewed ARW.
        rev_dng = insert_file("IMG_REV.dng", "dng", 17, 2001.0)
        rev_jpg = insert_file("IMG_REV.jpg", "jpg", 5, 2002.0)
        rev_arw = insert_file("IMG_REV.arw", "arw", 19, 2003.0)
        insert_score(rev_arw, 75.0, 2003.0, 19)
        connection.execute(
            "INSERT INTO review_state(file_id, decision_state, delete_marked, export_marked, updated_time) "
            "VALUES(?, 'delete', 1, 0, '2026-01-01T00:00:00Z')",
            (rev_arw,),
        )

        # Case 3 (two scored companions + unscored primary): primary takes first
        # companion deterministically and existing companion scores are preserved.
        conf_arw = insert_file("IMG_CONF.arw", "arw", 21, 3001.0)
        conf_jpg = insert_file("IMG_CONF.jpg", "jpg", 7, 3002.0)
        conf_dng = insert_file("IMG_CONF.dng", "dng", 23, 3003.0)
        insert_score(conf_arw, 88.0, 3001.0, 21)
        insert_score(conf_dng, 62.0, 3003.0, 23)
        connection.commit()

        newly_linked = reconcile_catalog_pairs(connection)
        connection.commit()

        assert newly_linked == 6

        for fid, expected_mtime, expected_size in (
            (fwd_arw, 1001.0, 11),
            (fwd_jpg, 1002.0, 3),
            (fwd_dng, 1003.0, 13),
        ):
            score_row = connection.execute(
                "SELECT overall_score, source_modified_time, source_size_bytes FROM scores WHERE file_id = ?",
                (fid,),
            ).fetchone()
            assert score_row is not None
            assert score_row["overall_score"] == 80.0
            assert score_row["source_modified_time"] == expected_mtime
            assert score_row["source_size_bytes"] == expected_size

            review_row = connection.execute(
                "SELECT decision_state, delete_marked, export_marked FROM review_state WHERE file_id = ?",
                (fid,),
            ).fetchone()
            assert review_row is not None
            assert review_row["decision_state"] == "export"
            assert int(review_row["delete_marked"]) == 0
            assert int(review_row["export_marked"]) == 1

        for fid, expected_mtime, expected_size in (
            (rev_dng, 2001.0, 17),
            (rev_jpg, 2002.0, 5),
            (rev_arw, 2003.0, 19),
        ):
            score_row = connection.execute(
                "SELECT overall_score, source_modified_time, source_size_bytes FROM scores WHERE file_id = ?",
                (fid,),
            ).fetchone()
            assert score_row is not None
            assert score_row["overall_score"] == 75.0
            assert score_row["source_modified_time"] == expected_mtime
            assert score_row["source_size_bytes"] == expected_size

            review_row = connection.execute(
                "SELECT decision_state, delete_marked, export_marked FROM review_state WHERE file_id = ?",
                (fid,),
            ).fetchone()
            assert review_row is not None
            assert review_row["decision_state"] == "delete"
            assert int(review_row["delete_marked"]) == 1
            assert int(review_row["export_marked"]) == 0

        conf_scores = {
            int(row["file_id"]): row["overall_score"]
            for row in connection.execute(
                "SELECT file_id, overall_score FROM scores WHERE file_id IN (?, ?, ?)",
                (conf_arw, conf_jpg, conf_dng),
            ).fetchall()
        }
        assert conf_scores == {conf_arw: 88.0, conf_jpg: 88.0, conf_dng: 62.0}
    finally:
        connection.close()




