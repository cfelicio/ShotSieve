"""Tests for media streaming and preview delivery."""
from __future__ import annotations

import io
import platform
import threading
from hashlib import sha1
from http import HTTPStatus
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image
from playwright.sync_api import Error as PlaywrightError

from shotsieve.db import database, initialize_database
from shotsieve.export import export_files
from shotsieve.scanner import canonical_path_key, scan_root
from shotsieve.web import build_handler

from conftest import create_image, find_free_port


class TestMediaStreaming:
    def test_moved_catalog_photo_remains_available_through_media_routes(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        source_path = photo_dir / "test.jpg"
        create_image(source_path)
        destination = tmp_path / "moved"
        destination.mkdir()
        preview_dir = tmp_path / "data" / "previews"

        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=preview_dir,
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]
            export_files(
                connection,
                file_ids=[file_id],
                destination=str(destination),
                mode="move",
            )

        moved_bytes = (destination / "test.jpg").read_bytes()
        for variant in ("source", "preview"):
            response = urlopen(f"{base_url}/api/media/{variant}?id={file_id}")
            assert response.read() == moved_bytes

    def test_moved_media_rejects_symlink_replacement_outside_allowed_roots(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        source_path = photo_dir / "test.jpg"
        create_image(source_path)
        destination = tmp_path / "moved"
        destination.mkdir()

        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=tmp_path / "data" / "previews",
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]
            export_files(connection, file_ids=[file_id], destination=str(destination), mode="move")

        moved_path = destination / source_path.name
        outside_path = tmp_path / "outside.jpg"
        create_image(outside_path)
        moved_path.unlink()
        try:
            moved_path.symlink_to(outside_path)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlink creation is unavailable: {exc}")

        for variant in ("source", "preview"):
            with pytest.raises(HTTPError) as exc_info:
                urlopen(f"{base_url}/api/media/{variant}?id={file_id}")
            assert exc_info.value.code == HTTPStatus.FORBIDDEN

    @pytest.mark.parametrize("variant", ["source", "preview"])
    def test_mutable_media_reloads_replaced_content(self, test_server, variant):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        source_path = photo_dir / "test.jpg"
        create_image(source_path)
        preview_dir = tmp_path / "data" / "previews"

        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=preview_dir,
            )
            file_row = connection.execute(
                "SELECT id, preview_path FROM files LIMIT 1",
            ).fetchone()

        file_id = file_row["id"]
        media_path = source_path if variant == "source" else Path(file_row["preview_path"])
        url = f"{base_url}/api/media/{variant}?id={file_id}"

        first_response = urlopen(url)
        first_body = first_response.read()
        assert first_response.headers.get("Cache-Control") == "private, no-cache"

        replacement_body = f"replacement {variant}".encode("ascii")
        media_path.write_bytes(replacement_body)

        second_response = urlopen(url)
        assert second_response.headers.get("Cache-Control") == "private, no-cache"
        assert second_response.read() == replacement_body
        assert first_body != replacement_body

    def test_media_response_preserves_byte_ranges_with_mutable_cache_policy(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        source_path = photo_dir / "test.jpg"
        source_body = b"0123456789"
        source_path.write_bytes(source_body)
        preview_dir = tmp_path / "data" / "previews"

        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=preview_dir,
                generate_previews=False,
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]

        request = Request(
            f"{base_url}/api/media/source?id={file_id}",
            headers={"Range": "bytes=2-5"},
        )
        response = urlopen(request)

        assert response.status == HTTPStatus.PARTIAL_CONTENT
        assert response.headers.get("Cache-Control") == "private, no-cache"
        assert response.headers.get("Content-Range") == "bytes 2-5/10"
        assert response.read() == source_body[2:6]

    def test_media_response_includes_content_length(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        create_image(photo_dir / "test.jpg")
        preview_dir = tmp_path / "data" / "previews"

        from shotsieve.db import database
        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=preview_dir,
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]

        response = urlopen(f"{base_url}/api/media/source?id={file_id}")
        content_length = response.headers.get("Content-Length")
        assert content_length is not None
        body = response.read()
        assert len(body) == int(content_length)

    def test_active_source_media_is_downloaded_and_sandboxed(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        source_path = photo_dir / "unsafe.svg"
        source_body = b'<svg xmlns="http://www.w3.org/2000/svg"><script>window.pwned = true;</script></svg>'
        source_path.write_bytes(source_body)

        initialize_database(db_path)
        with database(db_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO files(path, path_key, size_bytes, format, preview_status, scan_status)
                VALUES(?, ?, ?, 'svg', 'not_requested', 'unchanged')
                """,
                (str(source_path.resolve()), canonical_path_key(source_path), len(source_body)),
            )
            connection.execute(
                """
                INSERT INTO scan_runs(started_time, completed_time, root_path, status)
                VALUES('now', 'now', ?, 'completed')
                """,
                (str(photo_dir.resolve()),),
            )
            file_id = cursor.lastrowid

        response = urlopen(f"{base_url}/api/media/source?id={file_id}")
        assert response.headers.get("Content-Type") == "application/octet-stream"
        assert response.headers.get("Content-Disposition", "").startswith("attachment;")
        assert response.headers.get("Content-Security-Policy") == "sandbox"
        assert response.read() == source_body

    def test_active_source_media_cannot_execute_script_or_post_to_api(self, test_server, chromium_page):
        base_url, db_path, tmp_path = test_server
        page, _ = chromium_page
        photo_dir = tmp_path / "svg-library"
        photo_dir.mkdir()
        source_path = photo_dir / "unsafe.svg"
        source_path.write_text(
            """
            <svg xmlns="http://www.w3.org/2000/svg">
              <script>
                window.shotsieveSvgExecuted = true;
                fetch('/api/review/batch', {method: 'POST', body: '{}'});
              </script>
            </svg>
            """,
            encoding="utf-8",
        )

        initialize_database(db_path)
        with database(db_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO files(path, path_key, size_bytes, format, preview_status, scan_status)
                VALUES(?, ?, ?, 'svg', 'not_requested', 'unchanged')
                """,
                (str(source_path.resolve()), canonical_path_key(source_path), source_path.stat().st_size),
            )
            connection.execute(
                """
                INSERT INTO scan_runs(started_time, completed_time, root_path, status)
                VALUES('now', 'now', ?, 'completed')
                """,
                (str(photo_dir.resolve()),),
            )
            file_id = cursor.lastrowid

        api_posts: list[str] = []
        page.on(
            "request",
            lambda request: api_posts.append(request.url)
            if request.method == "POST" and "/api/" in request.url
            else None,
        )

        try:
            with page.expect_download(timeout=5000) as download_info:
                try:
                    page.goto(f"{base_url}/api/media/source?id={file_id}")
                except PlaywrightError:
                    # Chromium reports ERR_ABORTED for some download navigations.
                    pass
            download = download_info.value
            assert download.suggested_filename == source_path.name
        except PlaywrightError as exc:
            pytest.fail(f"active source did not take the download path: {exc}")

        assert page.evaluate("window.shotsieveSvgExecuted") is None
        assert api_posts == []

    def test_media_preview_returns_valid_image(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        create_image(photo_dir / "test.jpg")
        preview_dir = tmp_path / "data" / "previews"

        from shotsieve.db import database
        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=preview_dir,
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]

        response = urlopen(f"{base_url}/api/media/preview?id={file_id}")
        body = response.read()
        image = Image.open(io.BytesIO(body))
        assert image.size[0] > 0 and image.size[1] > 0

    def test_media_preview_allows_custom_preview_directory_outside_default_root(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        create_image(photo_dir / "test.jpg")
        custom_preview_dir = tmp_path / "external-previews"

        from shotsieve.db import database
        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".jpg",),
                preview_dir=custom_preview_dir,
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]

        response = urlopen(f"{base_url}/api/media/preview?id={file_id}")
        assert response.status == HTTPStatus.OK
        body = response.read()
        image = Image.open(io.BytesIO(body))
        assert image.size[0] > 0 and image.size[1] > 0

    def test_media_preview_allows_normalized_preview_hash_for_custom_preview_directory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from http.server import ThreadingHTTPServer

        monkeypatch.setattr(platform, "system", lambda: "Windows")

        db_path = tmp_path / "data" / "shotsieve.db"
        preview_dir = tmp_path / "external-previews"
        preview_dir.mkdir(parents=True)
        photo_dir = tmp_path / "Photos"
        photo_dir.mkdir()
        source_path = photo_dir / "Sample.jpg"
        create_image(source_path)

        normalized_preview_name = (
            f"{sha1(canonical_path_key(source_path).encode('utf-8')).hexdigest()}.jpg"
        )
        preview_path = preview_dir / normalized_preview_name
        create_image(preview_path)

        initialize_database(db_path)
        with database(db_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO files(path, path_key, preview_path, preview_status, scan_status)
                VALUES(?, ?, ?, 'ready', 'unchanged')
                """,
                (
                    str(source_path.resolve()),
                    canonical_path_key(source_path),
                    str(preview_path.resolve()),
                ),
            )
            file_id = cursor.lastrowid

        port = find_free_port()
        server = ThreadingHTTPServer(("127.0.0.1", port), build_handler(db_path))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            response = urlopen(f"http://127.0.0.1:{port}/api/media/preview?id={file_id}")
            assert response.status == HTTPStatus.OK
            body = response.read()
            image = Image.open(io.BytesIO(body))
            assert image.size[0] > 0 and image.size[1] > 0
        finally:
            server.shutdown()

    def test_media_source_uses_webp_content_type_fallback_when_guess_missing(self, test_server, monkeypatch):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        webp_path = photo_dir / "sample.webp"
        webp_path.write_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
        preview_dir = tmp_path / "data" / "previews"

        from shotsieve import web as web_module
        from shotsieve.db import database

        monkeypatch.setattr(web_module.mimetypes, "guess_type", lambda _: (None, None))

        with database(db_path) as connection:
            scan_root(
                connection,
                root=photo_dir,
                recursive=True,
                extensions=(".webp",),
                preview_dir=preview_dir,
                generate_previews=False,
            )
            file_id = connection.execute("SELECT id FROM files LIMIT 1").fetchone()["id"]

        response = urlopen(f"{base_url}/api/media/source?id={file_id}")
        assert response.headers.get("Content-Type") == "image/webp"

    def test_zero_byte_media_returns_200_without_range_and_416_with_range(self, test_server):
        base_url, db_path, tmp_path = test_server
        photo_dir = tmp_path / "photos"
        photo_dir.mkdir()
        empty_path = photo_dir / "empty.jpg"
        empty_path.write_bytes(b"")

        with database(db_path) as connection:
            connection.execute(
                "INSERT INTO scan_runs(started_time, completed_time, root_path, status) "
                "VALUES('2026-01-01T00:00:00Z', '2026-01-01T00:01:00Z', ?, 'completed')",
                (str(photo_dir.resolve()),),
            )
            file_id = int(
                connection.execute(
                    "INSERT INTO files(path, path_key, format, size_bytes, modified_time, scan_status) "
                    "VALUES(?, ?, 'jpg', 0, 1700000000.0, 'new')",
                    (str(empty_path.resolve()), canonical_path_key(empty_path)),
                ).lastrowid
            )

        response = urlopen(f"{base_url}/api/media/source?id={file_id}")
        assert response.status == HTTPStatus.OK
        assert response.headers.get("Content-Length") == "0"
        assert response.read() == b""

        range_req = Request(
            f"{base_url}/api/media/source?id={file_id}",
            headers={"Range": "bytes=0-10"},
        )
        with pytest.raises(HTTPError) as exc_info:
            urlopen(range_req)
        assert exc_info.value.code == HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE

