# -*- coding: utf-8 -*-
"""Zero-dependency stdlib Web Server for interactive Mahjong UI & live algorithm debug.

Usage:
    PYTHONPATH=. python3 ui/server.py --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

# Allow direct execution (`python3 ui/server.py`) as well as `PYTHONPATH=. python3 ui/server.py`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ui.game_session import GameSession  # noqa: E402


DEFAULT_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')

_CONTENT_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.htm': 'text/html; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.ico': 'image/x-icon',
    '.txt': 'text/plain; charset=utf-8',
}

_MAX_BODY_BYTES = 1024 * 1024


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val != 0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ('1', 'true', 'yes', 'on'):
            return True
        if s in ('0', 'false', 'no', 'off', ''):
            return False
    return default


def _first_qs(qs: Dict[str, list], key: str) -> Optional[str]:
    vals = qs.get(key)
    if not vals:
        return None
    return vals[0]


class SessionManager:
    """Thread-safe controller managing GameSession instances and static assets."""

    def __init__(self, static_dir: str = DEFAULT_STATIC_DIR, max_sessions: int = 32) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, GameSession] = {}
        self._order: list[str] = []
        self._current_id: Optional[str] = None
        self._max_sessions = max(1, int(max_sessions))
        self.static_dir = os.path.realpath(static_dir)

    def _get_or_create_locked(self, game_id: Optional[str] = None) -> GameSession:
        if game_id and game_id in self._sessions:
            return self._sessions[game_id]
        if self._current_id and self._current_id in self._sessions:
            return self._sessions[self._current_id]
        sess = GameSession(rules='jinbei_v2')
        self._store_locked(sess)
        return sess

    def _store_locked(self, sess: GameSession) -> None:
        self._sessions[sess.game_id] = sess
        self._order.append(sess.game_id)
        self._current_id = sess.game_id
        while len(self._order) > self._max_sessions:
            old_id = self._order.pop(0)
            if old_id != self._current_id:
                self._sessions.pop(old_id, None)

    def handle_new_game(
        self,
        payload: Dict[str, Any],
        qs: Optional[Dict[str, list]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {'error': 'Request body must be a JSON object'}
        qs = qs or {}
        rules = payload.get('rules', 'jinbei_v2')
        opponents = payload.get('opponents', None)
        seed = payload.get('seed', None)
        human_seat = payload.get('human_seat', 0)

        if seed == '' or seed is None:
            seed_val = None
        else:
            try:
                seed_val = int(seed)
            except (TypeError, ValueError):
                return 400, {'error': f'Invalid seed: {seed!r}'}

        try:
            human_seat_val = int(human_seat)
        except (TypeError, ValueError):
            return 400, {'error': f'Invalid human_seat: {human_seat!r}'}

        debug = _parse_bool(
            payload.get('debug', _first_qs(qs, 'debug')), default=False,
        )
        god = _parse_bool(
            payload.get('god', _first_qs(qs, 'god')), default=False,
        )

        try:
            sess = GameSession(
                rules=rules,
                opponents=opponents,
                seed=seed_val,
                human_seat=human_seat_val,
            )
        except (ValueError, KeyError, TypeError) as exc:
            return 400, {'error': str(exc)}

        with self._lock:
            self._store_locked(sess)
            state = sess.to_dict(debug=debug, god=god)
        return 200, state

    def handle_get_state(
        self,
        qs: Optional[Dict[str, list]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        qs = qs or {}
        debug = _parse_bool(_first_qs(qs, 'debug'), default=False)
        god = _parse_bool(_first_qs(qs, 'god'), default=False)
        game_id = _first_qs(qs, 'game_id')

        with self._lock:
            sess = self._get_or_create_locked(game_id=game_id)
            state = sess.to_dict(debug=debug, god=god)
        return 200, state

    def handle_action(
        self,
        payload: Dict[str, Any],
        qs: Optional[Dict[str, list]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        if not isinstance(payload, dict):
            return 400, {'error': 'Request body must be a JSON object'}
        qs = qs or {}
        debug = _parse_bool(
            payload.get('debug', _first_qs(qs, 'debug')), default=False,
        )
        god = _parse_bool(
            payload.get('god', _first_qs(qs, 'god')), default=False,
        )
        game_id = payload.get('game_id') or _first_qs(qs, 'game_id')

        with self._lock:
            if game_id and game_id not in self._sessions:
                return 404, {'error': f'Unknown game_id: {game_id!r}'}
            sess = self._get_or_create_locked(game_id=game_id)
            try:
                sess.step_action(payload)
            except (ValueError, TypeError) as exc:
                return 400, {'error': str(exc)}
            state = sess.to_dict(debug=debug, god=god)
        return 200, state

    def read_static_file(self, rel_path: str) -> Tuple[int, str, bytes]:
        """Safely resolve and read a file strictly inside `self.static_dir`."""
        cleaned = unquote(rel_path).lstrip('/')
        if not cleaned or '\x00' in cleaned:
            return 404, 'text/plain; charset=utf-8', b'Not Found'

        candidate = os.path.realpath(os.path.join(self.static_dir, cleaned))
        # Strict directory containment guard against path traversal
        if candidate != self.static_dir and not candidate.startswith(self.static_dir + os.sep):
            return 403, 'text/plain; charset=utf-8', b'Forbidden'
        if not os.path.isfile(candidate):
            return 404, 'text/plain; charset=utf-8', b'Not Found'

        ext = os.path.splitext(candidate)[1].lower()
        ctype = _CONTENT_TYPES.get(ext, 'application/octet-stream')
        with open(candidate, 'rb') as fh:
            return 200, ctype, fh.read()


class MahjongHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with `allow_reuse_address` and an attached `SessionManager`."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        handler_cls,
        manager: Optional[SessionManager] = None,
    ) -> None:
        self.manager = manager if manager is not None else SessionManager()
        super().__init__(server_address, handler_cls)


class MahjongRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static assets and JSON Mahjong API endpoints."""

    server: MahjongHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self.server, 'quiet', False):
            return
        super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        no_store: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        if no_store:
            self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self._send_bytes(status, 'application/json; charset=utf-8', raw, no_store=True)

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        cl_hdr = self.headers.get('Content-Length')
        if not cl_hdr:
            return {}, None
        try:
            length = int(cl_hdr)
        except ValueError:
            return None, 'Invalid Content-Length header'
        if length < 0 or length > _MAX_BODY_BYTES:
            return None, 'Request body size out of bounds'
        if length == 0:
            return {}, None
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f'Invalid JSON body: {exc}'
        if not isinstance(obj, dict):
            return None, 'JSON body must be an object'
        return obj, None

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == '/' or path == '/index.html':
            status, ctype, data = self.server.manager.read_static_file('index.html')
            self._send_bytes(status, ctype, data)
            return

        if path.startswith('/static/'):
            rel = path[len('/static/'):]
            status, ctype, data = self.server.manager.read_static_file(rel)
            self._send_bytes(status, ctype, data)
            return

        if path == '/api/state':
            status, payload = self.server.manager.handle_get_state(qs)
            self._send_json(status, payload)
            return

        self._send_json(404, {'error': f'Unknown GET endpoint: {path}'})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        body, err = self._read_json_body()
        if err is not None:
            self._send_json(400, {'error': err})
            return
        assert body is not None

        if path == '/api/new_game':
            status, payload = self.server.manager.handle_new_game(body, qs)
            self._send_json(status, payload)
            return

        if path == '/api/action':
            status, payload = self.server.manager.handle_action(body, qs)
            self._send_json(status, payload)
            return

        self._send_json(404, {'error': f'Unknown POST endpoint: {path}'})


def create_server(
    host: str = '127.0.0.1',
    port: int = 8765,
    static_dir: str = DEFAULT_STATIC_DIR,
    quiet: bool = False,
) -> MahjongHTTPServer:
    """Create and return a configured `MahjongHTTPServer` (does not call `serve_forever`)."""
    manager = SessionManager(static_dir=static_dir)
    srv = MahjongHTTPServer((host, int(port)), MahjongRequestHandler, manager=manager)
    srv.quiet = bool(quiet)
    return srv


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='Interactive Mahjong Web UI & Live Algorithm Debug Server',
    )
    parser.add_argument('--host', default='127.0.0.1', help='Bind address (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8765, help='Bind port (default: 8765)')
    parser.add_argument(
        '--static-dir', default=DEFAULT_STATIC_DIR, help='Static assets directory',
    )
    parser.add_argument('--quiet', action='store_true', help='Suppress per-request access logs')
    args = parser.parse_args(argv)

    srv = create_server(
        host=args.host,
        port=args.port,
        static_dir=args.static_dir,
        quiet=args.quiet,
    )
    print(f'Mahjong Web UI server listening on http://{args.host}:{args.port}')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down server...')
    finally:
        srv.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
