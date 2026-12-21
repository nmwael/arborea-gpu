from __future__ import annotations

import uvicorn

from .config import settings


def main() -> None:
    if not settings.allow_nonlocal and settings.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(
            f"Refusing to bind to non-local host {settings.host!r}. "
            "Set VGI_ALLOW_NONLOCAL=1 if you really mean to expose this."
        )
    uvicorn.run(
        "server.api:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
