from __future__ import annotations

import sys

from run_pipeline import app


if __name__ == "__main__":
    if "--start-server" not in sys.argv and "--no-start-server" not in sys.argv:
        sys.argv.append("--no-start-server")
    app()
