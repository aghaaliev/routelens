"""Serve the RouteLens analytics dashboard and its packaged assets."""

from pathlib import Path

from fastapi import APIRouter
from starlette.responses import FileResponse

router = APIRouter()
ASSETS = Path(__file__).with_name("dashboard_assets")


@router.get("/dashboard", response_class=FileResponse, include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(
        ASSETS / "index.html",
        media_type="text/html",
        headers={
            "Content-Security-Policy": (
                "default-src 'none'; script-src 'self'; style-src 'self'; "
                "connect-src 'self'; form-action 'none'; base-uri 'none'; "
                "frame-ancestors 'none'"
            ),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/dashboard/analytics.css", response_class=FileResponse, include_in_schema=False)
async def dashboard_styles() -> FileResponse:
    return FileResponse(ASSETS / "analytics.css", media_type="text/css")


@router.get("/dashboard/analytics.js", response_class=FileResponse, include_in_schema=False)
async def dashboard_script() -> FileResponse:
    return FileResponse(ASSETS / "analytics.js", media_type="text/javascript")
