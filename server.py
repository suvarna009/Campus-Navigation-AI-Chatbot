"""Lightweight HTTP server for the Campus Navigation AI Bot.

Uses only the Python standard library (zero external packages required).
Serves the interactive SVG map + AI chat UI and JSON API endpoints:
- GET  /api/map
- POST /api/route
- POST /api/chat
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from ai_agent import CampusNavigationAgent
from campus_graph import CampusMap
from search_algorithms import multi_stop_route, run_search

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _load_dotenv() -> None:
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class CampusServerState:
    def __init__(self) -> None:
        self.campus = CampusMap()
        self.agent = CampusNavigationAgent(self.campus)


STATE = CampusServerState()


class CampusRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for static UI and navigation APIs."""

    server_version = "CampusNavBot/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Clean concise server logs
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/map":
            nodes_data = [
                {
                    "id": n.id,
                    "name": n.name,
                    "x": n.x,
                    "y": n.y,
                    "category": n.category,
                    "description": n.description,
                    "is_junction": n.is_junction,
                    "aliases": list(n.aliases),
                }
                for n in STATE.campus.nodes.values()
            ]
            edges_data = [
                {
                    "source": e.source,
                    "target": e.target,
                    "distance": e.distance,
                    "road_type": e.road_type,
                }
                for e in STATE.campus.edges
            ]
            self._send_json(
                HTTPStatus.OK,
                {
                    "nodes": nodes_data,
                    "edges": edges_data,
                    "named_count": len(STATE.campus.named_locations()),
                    "total_nodes": len(nodes_data),
                    "total_edges": len(edges_data),
                },
            )
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        # Serve static files
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        if path == "/api/route":
            start_id = body.get("start_id", "")
            goal_id = body.get("goal_id", "")
            waypoints = body.get("waypoints") or []

            if waypoints and len(waypoints) >= 2:
                invalid = [w for w in waypoints if w not in STATE.campus.nodes]
                if invalid:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown nodes: {invalid}"})
                    return
                res = multi_stop_route(STATE.campus, waypoints)
                self._send_json(HTTPStatus.OK, {"route": res.to_dict(STATE.campus)})
                return

            if start_id not in STATE.campus.nodes or goal_id not in STATE.campus.nodes:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Both start_id and goal_id must be valid campus node IDs."},
                )
                return

            res = run_search(STATE.campus, start_id, goal_id)
            self._send_json(HTTPStatus.OK, {"route": res.to_dict(STATE.campus)})
            return

        if path == "/api/chat":
            message = str(body.get("message", ""))
            current_start = body.get("current_start_id")
            api_key = body.get("api_key") or None
            provider = str(body.get("provider", "auto"))

            resp = STATE.agent.handle_message(
                message=message,
                current_start_id=current_start,
                api_key=api_key,
                provider=provider,
            )
            self._send_json(
                HTTPStatus.OK,
                {
                    "reply": resp.reply,
                    "intent": resp.intent,
                    "ai_mode": resp.ai_mode,
                    "route": resp.route,
                    "highlight_nodes": resp.highlight_nodes,
                    "detected_start": resp.detected_start,
                    "detected_goal": resp.detected_goal,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint"})


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Campus Navigation AI Bot Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), CampusRequestHandler)
    print(f"Campus Navigation AI Bot running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()


if __name__ == "__main__":
    main()
