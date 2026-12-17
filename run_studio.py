"""One-command launcher for Auri Ultrasound Belt & Piezoelectric Matrix Studio."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Auri Ultrasound Studio.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\n  Auri Ultrasound Belt & Piezo Matrix Studio")
    print(f"  Running 100% locally on PyMUST physics -> {url}\n")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(1.1)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("ultrasim_app.studio_api:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
