"""Command line entry point: python -m ecgai.serve --host 127.0.0.1 --port 8000"""
from __future__ import annotations

import argparse

import uvicorn

from ecgai.serve.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m ecgai.serve",
        description="Serve the ECG image model: the web app at / and the JSON API under /api/.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1, local only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", default="web/model", help="directory with model.onnx and model_meta.json")
    parser.add_argument("--web-dir", default="web", help="directory with the static web app (may contain the model directory, must not lie inside it)")
    parser.add_argument("--api-only", action="store_true", help="do not serve the static web app")
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="allow this origin to call the API from another site (repeatable; default: none)",
    )
    parser.add_argument("--no-access-log", action="store_true", help="do not log request lines")
    args = parser.parse_args()

    app = create_app(
        model_dir=args.model_dir,
        web_dir=None if args.api_only else args.web_dir,
        cors_origins=args.cors_origin,
    )
    # The access log holds method, path, and status only. Request bodies (images) are never logged.
    uvicorn.run(app, host=args.host, port=args.port, access_log=not args.no_access_log, log_level="info")


if __name__ == "__main__":
    main()
