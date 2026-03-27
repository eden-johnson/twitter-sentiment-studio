"""
Bootstrap Streamlit with local workspace dependencies.

Usage:
    python launch_dashboard.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEPS_DIR = BASE_DIR / ".deps"

if DEPS_DIR.exists():
    sys.path.insert(0, str(DEPS_DIR))

from streamlit.web import cli as stcli


if __name__ == "__main__":
    port = os.getenv("PORT", "8501")
    address = os.getenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
    sys.argv = [
        "streamlit",
        "run",
        str(BASE_DIR / "dashboard.py"),
        f"--server.port={port}",
        f"--server.address={address}",
        "--server.headless=true",
        "--global.developmentMode=false",
    ]
    raise SystemExit(stcli.main())
