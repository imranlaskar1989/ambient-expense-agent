"""Root ASGI entrypoint for Cloud Run (--no-build) and container hosts.

Exposes ``app`` at ``main:app`` so Python buildpacks / Cloud Run prebuilt
source deployments can auto-infer ``uvicorn main:app --port 8080 --host 0.0.0.0``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
if _VENDOR_DIR.is_dir() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

from app.fast_api_app import app  # noqa: E402

__all__ = ["app"]

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8080")),
    )
