"""Loopback HTTP and SSE client for the dashboard."""
import json
from queue import Queue
from threading import BoundedSemaphore, Event, Thread
from urllib.parse import urlsplit

import httpx

_connections = BoundedSemaphore(4)
_TERMINALS = {"completed", "error", "cancelled"}


def base_url(url):
    parts = urlsplit(url)
    if (parts.scheme != "http" or parts.hostname not in ("localhost", "127.0.0.1", "::1")
            or parts.username or parts.password or parts.query or parts.fragment or parts.path not in ("", "/")):
        raise ValueError("Dashboard requires a loopback HTTP backend.")
    return url.rstrip("/") + "/api/v1"


def get(url, route):
    response = httpx.get(base_url(url) + route, timeout=3, trust_env=False)
    response.raise_for_status()
    return response.json()


def stream_events(lines):
    kind = None
    data = []
    for line in lines:
        if not line:
            if kind and data:
                yield kind, json.loads("\n".join(data))
            kind = None
            data.clear()
        elif line.startswith("event:"):
            kind = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))


class StreamJob:
    def __init__(self, url, request):
        self.url = base_url(url)
        self.events = Queue()
        self.stopped = Event()
        self.request_id = None
        if not _connections.acquire(blocking=False):
            raise ValueError("Dashboard streaming capacity is full.")
        Thread(target=self._receive, args=(request,), daemon=True).start()

    def cancel(self):
        self.stopped.set()
        if self.request_id:
            self._cancel_remote()

    def _cancel_remote(self):
        httpx.post(f"{self.url}/requests/{self.request_id}/cancel", timeout=3, trust_env=False)

    def _receive(self, request):
        try:
            with httpx.stream("POST", self.url + "/generate/stream", json=request, timeout=185,
                             trust_env=False) as response:
                if not response.is_success:
                    response.read()
                    self.events.put(("error", response.json()))
                    return
                for kind, payload in stream_events(response.iter_lines()):
                    if kind == "started":
                        self.request_id = payload["request_id"]
                        if self.stopped.is_set():
                            self._cancel_remote()
                    self.events.put((kind, payload))
                    if kind in _TERMINALS:
                        return
            self.events.put(("error", {"message": "Connection closed before the terminal event."}))
        except (httpx.HTTPError, ValueError, KeyError):
            self.events.put(("error", {"message": "The local API connection failed."}))
        finally:
            _connections.release()
