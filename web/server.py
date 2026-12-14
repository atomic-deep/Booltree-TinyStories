"""Run Booltree TinyStories 30M locally. Omit --port to inspect a saved ESP32-S3 example."""

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

FILES = {
    "/": (WEB / "index.html", "text/html"),
    "/app.js": (WEB / "app.js", "text/javascript"),
    "/app.css": (WEB / "app.css", "text/css"),
    "/atomic-deep.svg": (WEB / "atomic-deep.svg", "image/svg+xml"),
    "/geist.woff2": (WEB / "geist.woff2", "font/woff2"),
}


def validate(data):
    if not isinstance(data, dict) or data.keys() != {"prompt", "tokens", "seed", "sampling", "guard"}:
        raise ValueError("Expected a story opening and sampling settings.")
    prompt = data["prompt"]
    if not (
        isinstance(prompt, str)
        and prompt.strip()
        and len(prompt) <= 1023
        and prompt.isascii()
        and prompt.isprintable()
    ):
        raise ValueError("Use one line of 1–1023 printable ASCII characters.")
    if type(data["guard"]) is not bool:
        raise ValueError("Word guard must be on or off.")
    options = data["sampling"]
    bounds = {"index": (0, 0), "temperature": (20, 150), "min_p": (0, 50), "top_p": (10, 100)}
    if not isinstance(options, dict) or options.keys() != bounds.keys():
        raise ValueError("Invalid sampling controls.")
    fields = {**options, "tokens": data["tokens"], "seed": data["seed"]}
    bounds.update(tokens=(1, 256), seed=(0, 2**32 - 1))
    for key, (low, high) in bounds.items():
        if type(fields[key]) is not int or not low <= fields[key] <= high:
            raise ValueError(f"Invalid {key}.")
    return data


class Bridge(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, port, http_port):
        self.port = port
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", http_port), Handler)

    def exchange(self, request=None):
        if not self.port:
            if request is not None:
                raise RuntimeError("Restart with --port to generate a story.")
            path = ROOT / "benchmarks/example.json"
            if not path.is_file():
                raise RuntimeError("No saved example. Start with --port to connect your board.")
            example = json.loads(path.read_bytes())
            return {**example, "saved": True}
        from firmware.device import Device

        # Keep status checks out of an active generation and release USB between requests.
        with self.lock:
            device = Device(self.port)
            try:
                board, _ = device.info()
                if (
                    board.get("target") != "esp32s3"
                    or board.get("protocol") != 1
                    or board.get("story_count") != 1
                    or board.get("word_guard") != 1
                    or board.get("model_bytes") != 7_273_448
                ):
                    raise RuntimeError("Flash Booltree TinyStories 30M and reconnect.")
                result = {"board": board, "port": self.port}
                if request is not None:
                    device.configure()
                    result["sampling"] = device.sampling(**request["sampling"], guard=request["guard"])
                    result["run"] = device.generate(
                        request["prompt"], request["seed"], request["tokens"], stop_eos=True
                    )
                return result
            finally:
                device.serial.close()


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass

    def reply(self, status, data, media="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", media + ("; charset=utf-8" if media.startswith("text/") else ""))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; object-src 'none'; "
                "base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass

    def local(self, post=False):
        host = self.headers.get("Host")
        port = self.server.server_port
        origin = self.headers.get("Origin")
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and (
            (not post and not origin) or origin == f"http://{host}"
        )

    def exchange(self, request=None):
        try:
            self.reply(200, self.server.exchange(request))
        except ImportError:
            self.reply(503, {"error": "Install pyserial to connect your board."})
        except OSError:
            self.reply(503, {"error": "Check the serial port and USB cable. Close other serial clients."})
        except (RuntimeError, ValueError, KeyError, IndexError) as exc:
            self.reply(503, {"error": str(exc)})

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "Use the local Booltree page."})
        path = self.path.partition("?")[0]
        if path == "/status":
            if self.headers.get("X-Booltree") != "1":
                return self.reply(403, {"error": "Use the local Booltree page."})
            return self.exchange()
        if path not in FILES or not FILES[path][0].is_file():
            return self.reply(404, {"error": "File not found."})
        file, media = FILES[path]
        self.reply(200, file.read_bytes(), media)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192 or self.headers.get("Transfer-Encoding"):
                raise ValueError("Invalid request length.")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("Incomplete request.")
            if not self.local(post=True):
                return self.reply(403, {"error": "Use the local Booltree page."})
            if self.path != "/generate":
                return self.reply(404, {"error": "Unknown action."})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "Expected JSON."})
            request = validate(json.loads(body))
        except (ValueError, RecursionError, TimeoutError) as exc:
            return self.reply(400, {"error": str(exc)})
        self.exchange(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="Serial port, e.g. COM3 or /dev/ttyUSB0")
    parser.add_argument("--http-port", type=int, default=8787)
    parser.add_argument("--open", action="store_true", help="Open Booltree in your browser")
    args = parser.parse_args()
    try:
        server = Bridge(args.port, args.http_port)
    except OSError as exc:
        raise SystemExit(f"Could not bind to the local port. Try --http-port 8788. {exc}") from exc
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Booltree TinyStories 30M at {url}  ·  Press Ctrl+C to stop.", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
