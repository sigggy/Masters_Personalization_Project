"""FastAPI application serving internal Manifold data."""

from __future__ import annotations

import os

from fastapi import Depends, FastAPI

from .routes import contracts, embeddings, users
from .security import require_api_key

app = FastAPI(
    title="Manifold Research API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.include_router(users.router)
app.include_router(embeddings.router)
app.include_router(contracts.router)


@app.get("/health", summary="API health probe")
async def health() -> dict[str, str]:
    """Simple unauthenticated endpoint to confirm the service is alive."""
    return {"status": "ok"}


@app.get("/auth-check", summary="Validate API key access")
async def auth_check(
    _api_key: str = Depends(require_api_key),
) -> dict[str, str | bool]:
    """
    Confirm that API key authentication is correctly configured.
    """
    return {"status": "ok", "authenticated": True}


def main() -> None:
    """Entry point for `python -m manifold_api.main`."""
    import uvicorn

    uvicorn.run(
        "manifold_api.main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )


if __name__ == "__main__":
    main()
