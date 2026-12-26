from __future__ import annotations

from http import HTTPStatus
from typing import Any
from urllib.parse import urlparse

from shotsieve.web_route_common import (
    WebRouteContext,
    WebRouteDependencies,
    log_request_message,
    send_json_error,
    serve_static,
)
from shotsieve.web_route_files import (
    _handle_file_action_post_routes,
    _handle_filesystem_get_routes,
    _handle_media_get_routes,
)
from shotsieve.web_route_jobs import (
    _handle_analysis_post_routes,
    _handle_cache_post_routes,
    _handle_job_cancel_post_routes,
    _handle_job_get_routes,
)
from shotsieve.web_route_review import (
    _handle_overview_get_routes,
    _handle_review_get_routes,
    _handle_review_post_routes,
)

_STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/styles-layout.css": ("styles-layout.css", "text/css; charset=utf-8"),
    "/styles-workstation.css": ("styles-workstation.css", "text/css; charset=utf-8"),
    "/styles-polish.css": ("styles-polish.css", "text/css; charset=utf-8"),
    "/app-state.js": ("app-state.js", "application/javascript; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/app-utils.js": ("app-utils.js", "application/javascript; charset=utf-8"),
    "/app-busy.js": ("app-busy.js", "application/javascript; charset=utf-8"),
    "/app-review.js": ("app-review.js", "application/javascript; charset=utf-8"),
    "/app-workflow-polling.js": ("app-workflow-polling.js", "application/javascript; charset=utf-8"),
    "/app-workflow-operation-results.js": ("app-workflow-operation-results.js", "application/javascript; charset=utf-8"),
    "/app-workflow-compare.js": ("app-workflow-compare.js", "application/javascript; charset=utf-8"),
    "/app-workflow-export-ui.js": ("app-workflow-export-ui.js", "application/javascript; charset=utf-8"),
    "/app-workflow-export.js": ("app-workflow-export.js", "application/javascript; charset=utf-8"),
    "/app-workflow-library-operations.js": ("app-workflow-library-operations.js", "application/javascript; charset=utf-8"),
    "/app-workflow-library-analysis.js": ("app-workflow-library-analysis.js", "application/javascript; charset=utf-8"),
    "/app-workflow-library-browser.js": ("app-workflow-library-browser.js", "application/javascript; charset=utf-8"),
    "/app-workflow-library.js": ("app-workflow-library.js", "application/javascript; charset=utf-8"),
    "/app-workflows.js": ("app-workflows.js", "application/javascript; charset=utf-8"),
    "/app-grid.js": ("app-grid.js", "application/javascript; charset=utf-8"),
    "/app-controller.js": ("app-controller.js", "application/javascript; charset=utf-8"),
    "/app-events.js": ("app-events.js", "application/javascript; charset=utf-8"),
}


def _handle_static_get_routes(handler: Any, context: WebRouteContext, parsed: Any) -> bool:
    static_entry = _STATIC_FILES.get(parsed.path)
    if static_entry is None:
        return False
    serve_static(handler, *static_entry, static_dir=context.static_dir)
    return True


def handle_get(handler: Any, context: WebRouteContext) -> None:
    parsed = urlparse(handler.path)
    route_families = (
        _handle_static_get_routes,
        _handle_overview_get_routes,
        _handle_job_get_routes,
        _handle_filesystem_get_routes,
        _handle_review_get_routes,
        _handle_media_get_routes,
    )
    for route_family in route_families:
        if route_family(handler, context, parsed):
            return

    handler.send_error(HTTPStatus.NOT_FOUND, "Route not found")


def handle_post(handler: Any, context: WebRouteContext) -> None:
    parsed = urlparse(handler.path)

    route_families = (
        _handle_review_post_routes,
        _handle_analysis_post_routes,
        _handle_job_cancel_post_routes,
        _handle_cache_post_routes,
        _handle_file_action_post_routes,
    )
    for route_family in route_families:
        if route_family(handler, context, parsed):
            return

    handler.send_error(HTTPStatus.NOT_FOUND, "Route not found")


__all__ = [
    "WebRouteContext",
    "WebRouteDependencies",
    "_STATIC_FILES",
    "handle_get",
    "handle_post",
    "log_request_message",
    "send_json_error",
]
