"""Loopback-only installed server with authenticated graceful shutdown."""

from __future__ import annotations

import argparse
import os
import secrets

import uvicorn
from fastapi import FastAPI, Header, HTTPException

from .installed_profile import APP_ID, environment_profile


def local_server(app: FastAPI, port: int) -> uvicorn.Server:
    return uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            access_log=False,
            # Counted from when the answer was handed over, not from when it was read:
            # with the default of 5 s a slow computer could not finish a large download.
            timeout_keep_alive=600,
            timeout_graceful_shutdown=30,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    profile = environment_profile()
    if profile is None:
        raise ValueError("An installed profile is required.")
    from .main import app

    key = app.state.settings.local_access_key
    if os.environ.get("LABVIZ_DESKTOP_MODE") == "1":
        if not key:
            raise ValueError("A desktop launch key is required.")
        from .desktop_lifecycle import install

        install(app, profile, key)
    server = local_server(app, args.port)

    @app.post("/api/v1/local/shutdown")
    def shutdown(
        local_key: str | None = Header(default=None, alias="X-LabViz-Local-Key"),
    ) -> dict[str, str | bool]:
        if not local_key or not key or not secrets.compare_digest(local_key, key):
            raise HTTPException(status_code=403, detail="Invalid local launch credential.")
        server.should_exit = True
        return {"accepted": True, "appId": APP_ID, "profileId": profile.identifier}

    server.run()


if __name__ == "__main__":
    main()
