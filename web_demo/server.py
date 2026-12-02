from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
INDEX_PATH = WEB_DIR / "index.html"
DEFAULT_KEYWORDS_PATH = ROOT_DIR / "configs" / "umkm_keywords.txt"
MAX_BODY_BYTES = 50 * 1024 * 1024

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.postprocess_id import normalize_id_itn


@dataclass(frozen=True)
class ServerState:
    model: Any
    model_name: str
    model_size_mb: float
    default_keywords: tuple[str, ...]


@dataclass(frozen=True)
class TranscribeRequest:
    wav_bytes: bytes
    language: str | None
    itn: bool
    keywords: list[str] | None


def load_keywords_file(path: Path | None) -> tuple[str, ...]:
    if path is None or not path.is_file():
        return ()
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(line.strip() for line in lines if line.strip())


def parse_transcribe_request(raw_body: bytes) -> TranscribeRequest:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    audio_b64 = payload.get("audio_b64")
    if not isinstance(audio_b64, str) or not audio_b64.strip():
        raise ValueError("Missing required field 'audio_b64'")

    try:
        wav_bytes = base64.b64decode(audio_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 audio data: {exc}") from exc

    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Decoded audio must be a valid WAV file")

    raw_lang = payload.get("language", "id")
    if raw_lang is None or (isinstance(raw_lang, str) and not raw_lang.strip()):
        language = None
    elif isinstance(raw_lang, str):
        language = raw_lang.strip()
    else:
        raise ValueError("Field 'language' must be a string or null")

    itn = bool(payload.get("itn", True))

    raw_keywords = payload.get("keywords")
    if raw_keywords is None:
        keywords = None
    elif isinstance(raw_keywords, list) and all(isinstance(k, str) for k in raw_keywords):
        cleaned = [k.strip() for k in raw_keywords if k.strip()]
        keywords = cleaned or None
    else:
        raise ValueError("Field 'keywords' must be a list of strings or null")

    return TranscribeRequest(
        wav_bytes=wav_bytes,
        language=language,
        itn=itn,
        keywords=keywords,
    )


def run_transcription(state: ServerState, req: TranscribeRequest) -> dict[str, Any]:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(req.wav_bytes)
            tmp_path = tmp.name

        t0 = time.perf_counter()
        result = state.model.transcribe(
            tmp_path,
            language=req.language,
            keywords=req.keywords,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    raw_text = str(result.get("text", "")).strip()
    final_text = normalize_id_itn(raw_text) if req.itn else raw_text

    return {
        "raw_text": raw_text,
        "text": final_text,
        "language": result.get("language") or req.language or "",
        "ttft_ms": round(float(result.get("ttft_ms", 0.0)), 1),
        "decode_tps": round(float(result.get("decode_tps", 0.0)), 1),
        "elapsed_ms": round(elapsed_ms, 1),
    }


def make_handler(state: ServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: HTTPStatus, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path) -> None:
            try:
                body = path.read_bytes()
            except OSError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html not found"})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0]
            if route in ("/", "/index.html"):
                self._send_html(INDEX_PATH)
                return
            if route == "/api/info":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ready",
                        "model_name": state.model_name,
                        "model_size_mb": state.model_size_mb,
                        "default_keywords": list(state.default_keywords),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0]
            if route != "/api/transcribe":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return

            if content_length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty request body"})
                return
            if content_length > MAX_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Payload exceeds {MAX_BODY_BYTES // (1024 * 1024)} MB limit"},
                )
                return

            raw_body = self.rfile.read(content_length)
            try:
                req = parse_transcribe_request(raw_body)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            try:
                response = run_transcription(state, req)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.OK, response)

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[web_demo] {self.address_string()} - {format % args}\n")

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cactus Whistle Indonesian ASR web demo")
    parser.add_argument("--weights", type=Path, required=True, help="Path to .cact model archive")
    parser.add_argument(
        "--keywords-file",
        type=Path,
        default=DEFAULT_KEYWORDS_PATH if DEFAULT_KEYWORDS_PATH.is_file() else None,
        help="Optional default keywords file (one term per line)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    weights_path = args.weights.expanduser().resolve()
    if not weights_path.is_file():
        sys.stderr.write(f"Error: weights file not found: {weights_path}\n")
        return 1

    from cactus.agent.whistle import Whistle

    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 1)
    keywords = load_keywords_file(args.keywords_file)
    sys.stderr.write(f"Loading Whistle model: {weights_path.name} ({size_mb} MB)...\n")
    model = Whistle(weights=str(weights_path))
    state = ServerState(
        model=model,
        model_name=weights_path.name,
        model_size_mb=size_mb,
        default_keywords=keywords,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    sys.stderr.write(
        f"Serving Whistle ASR demo on http://{args.host}:{args.port} "
        f"(model={state.model_name}, keywords={len(state.default_keywords)})\n"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.stderr.write("\nShutting down...\n")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
