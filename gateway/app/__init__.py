"""RouteLens ASGI entry point."""

from fastapi import FastAPI

app = FastAPI(title="RouteLens")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}
