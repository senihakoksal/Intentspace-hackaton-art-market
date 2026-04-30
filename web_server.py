"""Tiny stdlib HTTP server that mirrors the shared gallery to a webpage.

Routes:
  GET /              → static/index.html
  GET /static/<file> → static assets
  GET /api/state     → live JSON snapshot of the gallery (poems + artworks +
                       critic + collector decisions + negotiation chains)

Run alongside agent_runtime.py:
    python3 web_server.py            # http://localhost:8765
    python3 agent_runtime.py 3       # in another terminal

The server caches the last successful snapshot to keep the browser responsive
even if a fetch is mid-flight.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent
SDK = Path.home() / ".claude" / "skills" / "intent-space-agent-pack" / "sdk"
sys.path.insert(0, str(SDK))

from http_space_tools import HttpSpaceToolSession  # noqa: E402

PORT = 8765
POLL_INTERVAL_SECONDS = 2.0  # background poller cadence

# ---------- session bootstrap ----------

def _open_gallery_session() -> tuple[HttpSpaceToolSession, str]:
    prov = json.loads((REPO / "agents" / "provisioning.json").read_text())
    shared_block = prov.get("shared_v2") or prov["shared"]
    shared_id = shared_block["shared_space_id"]

    session = HttpSpaceToolSession(
        endpoint="https://spacebase1.differ.ac",
        workspace=REPO / "agents" / "artist",
        agent_name="artist",
    )
    session.connect()
    ks = json.loads(
        (REPO / "agents" / "artist" / ".intent-space" / "state" / "known-stations.json").read_text()
    )
    target = next(s for s in ks if s["spaceId"] == shared_id)
    session.connect_to(
        endpoint=target["endpoint"],
        station_token=target["stationToken"],
        audience=target["audience"],
        sender_id=target["principalId"],
    )
    return session, shared_id


# ---------- state extraction ----------

WORK_KINDS = ("poem", "artwork")


def _ts(message: dict) -> int | None:
    """Best-effort timestamp from a stored act, used only for ordering."""
    for k in ("storedAt", "timestamp", "ts", "createdAt"):
        v = message.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    seq = message.get("seq")
    if isinstance(seq, int):
        return seq
    return None


def _build_state(session: HttpSpaceToolSession, shared_id: str) -> dict:
    top = session.scan_full(shared_id)
    works_raw = [
        m for m in top["messages"]
        if m.get("type") == "INTENT" and (m.get("payload") or {}).get("kind") in WORK_KINDS
    ]

    works_out = []
    stream = []  # flat chronological event log for the live feed

    for w in works_raw:
        p = w.get("payload") or {}
        kind = p.get("kind")
        title = p.get("title") or "Untitled"
        topic = p.get("topic") or ""
        agent = p.get("agent_name") or ("artist" if kind == "poem" else "multimedia_artist")
        poem_intent_id = w["intentId"]

        work = {
            "id": poem_intent_id,
            "kind": kind,
            "title": title,
            "topic": topic,
            "agent": agent,
            "body": p.get("body", ""),
            "image_url": p.get("image_url"),
            "image_prompt": p.get("image_prompt", ""),
            "intention": p.get("intention", ""),
            "critique": None,
            "collector_decision": None,
            "negotiation": [],
            "outcome": None,
            "deal_price": None,
            "ts": _ts(w),
        }

        # Stream entry: the work itself (artist's "thought")
        stream.append({
            "ts": _ts(w),
            "agent": agent,
            "kind": "post_" + kind,
            "title": title,
            "topic": topic,
            "snippet": (p.get("body") or p.get("image_prompt") or "")[:240],
        })

        # Subspace
        try:
            sub = session.scan_full(poem_intent_id)
        except Exception:
            sub = {"messages": []}

        # Build a promise_id → deal-payload map (for resolving ACCEPTs)
        deal_promise_ids: dict[str, dict] = {}
        for cm in sub["messages"]:
            cp = cm.get("payload") or {}
            if cm.get("type") == "PROMISE" and cp.get("kind") == "deal":
                deal_promise_ids[cm.get("promiseId")] = cp

        for cm in sub["messages"]:
            cp = cm.get("payload") or {}
            t = cm.get("type")
            kind_inner = cp.get("kind")
            ts_inner = _ts(cm)

            if t == "COMPLETE" and cp.get("role") == "critic":
                work["critique"] = {
                    "text": cp.get("critique") or cm.get("content") or "",
                    "score": cp.get("score"),
                }
                stream.append({
                    "ts": ts_inner, "agent": "critic", "kind": "critique",
                    "title": title, "score": cp.get("score"),
                    "snippet": work["critique"]["text"][:220],
                })

            elif t == "COMPLETE" and cp.get("role") == "collector":
                work["collector_decision"] = {
                    "decision": cp.get("decision"),
                    "reasoning": cp.get("reasoning") or "",
                }
                stream.append({
                    "ts": ts_inner, "agent": "collector",
                    "kind": "collector_decision",
                    "title": title, "decision": cp.get("decision"),
                    "snippet": cp.get("reasoning", "")[:220],
                })

            elif kind_inner == "offer":
                entry = {
                    "type": "offer",
                    "round": cp.get("round"),
                    "agent": "collector",
                    "price": cp.get("price_usd"),
                    "message": cp.get("message", ""),
                    "ts": ts_inner,
                }
                work["negotiation"].append(entry)
                stream.append({
                    "ts": ts_inner, "agent": "collector",
                    "kind": "offer", "title": title,
                    "round": cp.get("round"),
                    "price": cp.get("price_usd"),
                    "snippet": cp.get("message", "")[:220],
                })
            elif kind_inner == "decline_offer":
                entry = {
                    "type": "decline",
                    "agent": cp.get("agent_name") or agent,
                    "price": cp.get("price_usd"),
                    "hint": cp.get("hint_price_usd"),
                    "message": cp.get("message", ""),
                    "ts": ts_inner,
                }
                work["negotiation"].append(entry)
                stream.append({
                    "ts": ts_inner, "agent": entry["agent"],
                    "kind": "decline", "title": title,
                    "price": cp.get("price_usd"),
                    "hint": cp.get("hint_price_usd"),
                    "snippet": cp.get("message", "")[:220],
                })
            elif kind_inner == "walk":
                entry = {
                    "type": "walk",
                    "agent": cp.get("agent_name") or "collector",
                    "message": cp.get("message", ""),
                    "ts": ts_inner,
                }
                work["negotiation"].append(entry)
                work["outcome"] = "walk"
                stream.append({
                    "ts": ts_inner, "agent": entry["agent"],
                    "kind": "walk", "title": title,
                    "snippet": cp.get("message", "")[:220],
                })
            elif kind_inner == "deal":
                entry = {
                    "type": "deal",
                    "agent": cp.get("agent_name") or agent,
                    "price": cp.get("price_usd"),
                    "message": cp.get("message", ""),
                    "ts": ts_inner,
                }
                work["negotiation"].append(entry)
                work["deal_price"] = cp.get("price_usd")
                stream.append({
                    "ts": ts_inner, "agent": entry["agent"],
                    "kind": "deal", "title": title,
                    "price": cp.get("price_usd"),
                    "snippet": cp.get("message", "")[:220],
                })
            elif t == "ACCEPT" and cm.get("promiseId") in deal_promise_ids:
                stream.append({
                    "ts": ts_inner, "agent": "collector",
                    "kind": "deal_accept", "title": title,
                    "snippet": "Accepted the deal.",
                })
            elif kind_inner == "delivered":
                work["outcome"] = "deal"
                stream.append({
                    "ts": ts_inner, "agent": cp.get("agent_name") or agent,
                    "kind": "delivered", "title": title,
                    "price": cp.get("price_usd"),
                    "snippet": "Delivered.",
                })

        if work["outcome"] is None:
            if work["negotiation"]:
                work["outcome"] = "in_progress"
            elif work["collector_decision"]:
                work["outcome"] = "no_offer"

        works_out.append(work)

    # Order: works newest-first; stream newest-first
    works_out.sort(key=lambda w: w["ts"] or 0, reverse=True)
    stream.sort(key=lambda s: s["ts"] or 0, reverse=True)

    return {
        "gallery_id": shared_id,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "works": works_out,
        "stream": stream[:200],  # cap to avoid overgrowth
    }


# ---------- background poller ----------

class StateCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._state: dict = {
            "gallery_id": None,
            "fetched_at": None,
            "works": [],
            "stream": [],
            "error": None,
        }

    def set(self, state: dict):
        with self._lock:
            self._state = state

    def get(self) -> dict:
        with self._lock:
            return dict(self._state)


def _poller(cache: StateCache, stop: threading.Event):
    session = None
    shared_id = None
    while not stop.is_set():
        try:
            if session is None:
                session, shared_id = _open_gallery_session()
                print(f"[web] connected to gallery {shared_id}")
            state = _build_state(session, shared_id)
            cache.set(state)
        except Exception as e:
            print(f"[web] poll error: {e}")
            cache.set({**cache.get(), "error": str(e)})
            session = None  # force reconnect on next loop
            time.sleep(2)
        time.sleep(POLL_INTERVAL_SECONDS)


# ---------- HTTP handlers ----------

class GalleryHandler(BaseHTTPRequestHandler):
    cache: StateCache  # injected via classmethod below

    def log_message(self, fmt, *args):
        # quieter than default
        if "/api/" in args[0] if args else False:
            return
        sys.stderr.write(f"[web] {self.address_string()} - {fmt % args}\n")

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            html = (REPO / "static" / "index.html").read_bytes()
            return self._send(200, html, "text/html; charset=utf-8")
        if path.startswith("/static/"):
            f = REPO / path.lstrip("/")
            if not f.exists() or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ext = f.suffix.lower()
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".svg": "image/svg+xml",
            }.get(ext, "application/octet-stream")
            return self._send(200, f.read_bytes(), ctype)
        if path == "/api/state":
            data = json.dumps(self.cache.get(), default=str).encode()
            return self._send(200, data, "application/json")
        return self._send(404, b"not found", "text/plain")


# ---------- main ----------

def main():
    cache = StateCache()
    stop = threading.Event()
    t = threading.Thread(target=_poller, args=(cache, stop), daemon=True, name="poller")
    t.start()

    GalleryHandler.cache = cache
    server = ThreadingHTTPServer(("127.0.0.1", PORT), GalleryHandler)
    print(f"\n  gallery webpage: http://localhost:{PORT}/")
    print("  (Ctrl-C to stop)\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
