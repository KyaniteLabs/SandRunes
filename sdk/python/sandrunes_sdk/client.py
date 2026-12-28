"""Zero-dependency stdlib client for SandRunes (OpenAI, Anthropic, Ollama & Mesh APIs)."""

from __future__ import annotations

import http.client
import json
import select
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Iterator

_CONTROL_PATH_PREFIXES = ("/v1/mesh/", "/v1/sandrune/")
_ORIG_URLOPEN = urllib.request.urlopen
_RECONNECT_EXCS = (
    http.client.RemoteDisconnected,
    BrokenPipeError,
    ConnectionResetError,
    http.client.BadStatusLine,
)
_MAX_IDLE_PER_ORIGIN = 4


class SandRunesError(RuntimeError):
    """Structured HTTP/transport error raised by SandRunesClient (never swallowed)."""

    def __init__(self, message: str, *, status: int | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class SandRunesClient:
    """Ergonomic client for local llama-server and SandRunes Smart Fleet Router."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        control_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        default_priority: str | None = None,
        default_route: str | None = None,
    ) -> None:
        clean = base_url.strip().rstrip("/")
        if not (clean.startswith("http://") or clean.startswith("https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        self.base_url = clean
        if control_url is not None:
            ctrl = control_url.strip().rstrip("/")
            if not (ctrl.startswith("http://") or ctrl.startswith("https://")):
                raise ValueError(f"control_url must start with http:// or https://, got {control_url!r}")
            self.control_url: str | None = ctrl
        else:
            self.control_url = None
        self.api_key = api_key
        self.timeout = float(timeout)
        self.default_priority = default_priority
        self.default_route = default_route
        self._pool_lock = threading.Lock()
        self._conns: dict[tuple[str, str, int], list[http.client.HTTPConnection]] = {}

    def __enter__(self) -> SandRunesClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._pool_lock:
            buckets = list(self._conns.values())
            self._conns.clear()
        for bucket in buckets:
            for conn in bucket:
                try:
                    conn.close()
                except OSError:
                    pass

    def _acquire_conn(self, key: tuple[str, str, int]) -> tuple[http.client.HTTPConnection, bool]:
        scheme, host, port = key
        while True:
            conn: http.client.HTTPConnection | None = None
            with self._pool_lock:
                bucket = self._conns.get(key)
                if bucket:
                    conn = bucket.pop()
                    if not bucket:
                        del self._conns[key]
            if conn is None:
                break
            sock = conn.sock
            if sock is not None:
                try:
                    readable, _, _ = select.select([sock], [], [], 0.0)
                except (OSError, ValueError):
                    readable = [sock]
                if readable:
                    conn.close()
                    continue
            conn.timeout = self.timeout
            return conn, True
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=self.timeout)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn, False

    def _release_conn(self, key: tuple[str, str, int], conn: http.client.HTTPConnection, reusable: bool) -> None:
        if not reusable:
            conn.close()
            return
        evict: http.client.HTTPConnection | None = None
        with self._pool_lock:
            bucket = self._conns.setdefault(key, [])
            if len(bucket) < _MAX_IDLE_PER_ORIGIN:
                bucket.append(conn)
            else:
                evict = conn
        if evict is not None:
            evict.close()

    @staticmethod
    def _split_origin(url: str) -> tuple[tuple[str, str, int], str]:
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise SandRunesError(f"unsupported URL scheme: {parsed.scheme!r}")
        host = parsed.hostname or ""
        if not host:
            raise SandRunesError(f"missing URL host: {url!r}")
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        return (scheme, host, port), path

    @staticmethod
    def _resp_keep_alive(resp: http.client.HTTPResponse) -> bool:
        if resp.will_close or resp.version < 11:
            return False
        conn_hdr = (resp.getheader("Connection") or "").lower()
        return "close" not in conn_hdr

    @staticmethod
    def _parse_error_body(raw: str) -> Any:
        try:
            return json.loads(raw) if raw.strip() else raw
        except ValueError:
            return raw

    def _headers(
        self,
        *,
        priority: str | None = None,
        route: str | None = None,
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        hdrs: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        prio = priority or self.default_priority
        if prio:
            hdrs["X-Sandrune-Priority"] = prio
        rt = route or self.default_route
        if rt:
            hdrs["X-Sandrune-Route"] = rt
        if extra:
            hdrs.update(extra)
        return hdrs

    def _do_request_json(
        self,
        base: str,
        method: str,
        path: str,
        data: bytes | None,
        *,
        priority: str | None = None,
        route: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = f"{base}{path}"
        hdrs = self._headers(priority=priority, route=route, extra=extra_headers)
        if urllib.request.urlopen is not _ORIG_URLOPEN:
            req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                err_raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
                raise SandRunesError(f"HTTP {exc.code} on {method} {path}", status=exc.code, body=self._parse_error_body(err_raw)) from exc
            except (OSError, ValueError) as exc:
                raise SandRunesError(f"request failed on {method} {path}: {exc}") from exc

        idempotent = method.upper() in ("GET", "HEAD", "OPTIONS")
        hdrs["Connection"] = "keep-alive"
        key, req_path = self._split_origin(url)
        for attempt in range(2):
            conn: http.client.HTTPConnection | None = None
            reused = False
            try:
                conn, reused = self._acquire_conn(key)
                conn.request(method, req_path, body=data, headers=hdrs)
                resp = conn.getresponse()
                raw_bytes = resp.read()
                keep = self._resp_keep_alive(resp)
                self._release_conn(key, conn, keep)
                conn = None
            except _RECONNECT_EXCS as exc:
                if conn is not None:
                    conn.close()
                if attempt == 0 and reused and idempotent:
                    continue
                raise SandRunesError(f"request failed on {method} {path}: {exc}") from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if conn is not None:
                    conn.close()
                raise SandRunesError(f"request failed on {method} {path}: {exc}") from exc
            raw = raw_bytes.decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise SandRunesError(f"HTTP {resp.status} on {method} {path}", status=resp.status, body=self._parse_error_body(raw))
            try:
                return json.loads(raw) if raw.strip() else {}
            except ValueError as exc:
                raise SandRunesError(f"request failed on {method} {path}: {exc}") from exc
        raise SandRunesError(f"request failed on {method} {path}: connection closed")

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        priority: str | None = None,
        route: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        is_control = path.startswith(_CONTROL_PATH_PREFIXES)
        # Never infer a different origin from a 404 or replay a control request.
        # Callers must explicitly choose a trusted control_url for split-port setups.
        base = (self.control_url or self.base_url) if is_control else self.base_url
        return self._do_request_json(base, method, path, data, priority=priority, route=route, extra_headers=extra_headers)

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def models(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/models")

    def mesh_status(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/mesh/status")

    def discover(self, *, source: str = "all", sanitized: bool = True) -> dict[str, Any]:
        flag = "1" if sanitized else "0"
        return self._request_json("GET", f"/v1/sandrune/discover?source={source}&sanitized={flag}")

    def optimize_status(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/sandrune/optimize/status")

    def constrained_plan(self, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        if spec is None:
            return self._request_json("GET", "/v1/sandrune/constrained-plan")
        return self._request_json("POST", "/v1/sandrune/constrained-plan", spec)

    def fleet_plan(self, spec: dict[str, Any] | None = None) -> dict[str, Any]:
        if spec is None:
            return self._request_json("GET", "/v1/sandrune/fleet/plan")
        return self._request_json("POST", "/v1/sandrune/fleet/plan", spec)

    def fleet_failover_drill(self, drop_peer_id: str, *, nodes: list[dict[str, Any]] | None = None, model: dict[str, Any] | None = None, mode: str = "auto") -> dict[str, Any]:
        body: dict[str, Any] = {"drop_peer_id": drop_peer_id, "mode": mode}
        if nodes is not None:
            body["nodes"] = nodes
        if model is not None:
            body["model"] = model
        return self._request_json("POST", "/v1/sandrune/fleet/failover-drill", body)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "local",
        draft_model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        priority: str | None = None,
        route: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
        if draft_model is not None:
            body["draft_model"] = draft_model
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if response_format is not None:
            body["response_format"] = response_format
        if tools is not None:
            body["tools"] = tools
        if extra:
            body.update(extra)
        return self._request_json("POST", "/v1/chat/completions", body, priority=priority, route=route)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "local",
        temperature: float | None = None,
        max_tokens: int | None = None,
        priority: str | None = None,
        route: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if extra:
            body.update(extra)
        payload_bytes = json.dumps(body).encode("utf-8")
        hdrs = self._headers(priority=priority, route=route, extra={"Accept": "text/event-stream"})
        if urllib.request.urlopen is not _ORIG_URLOPEN:
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=payload_bytes,
                headers=hdrs,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        yield json.loads(payload)
            except urllib.error.HTTPError as exc:
                err_raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
                raise SandRunesError(f"HTTP {exc.code} on POST /v1/chat/completions", status=exc.code, body=err_raw) from exc
            return

        hdrs["Connection"] = "keep-alive"
        key, req_path = self._split_origin(f"{self.base_url}/v1/chat/completions")
        conn: http.client.HTTPConnection | None = None
        resp: http.client.HTTPResponse | None = None
        for attempt in range(2):
            reused = False
            try:
                conn, reused = self._acquire_conn(key)
                conn.request("POST", req_path, body=payload_bytes, headers=hdrs)
                resp = conn.getresponse()
                break
            except _RECONNECT_EXCS as exc:
                if conn is not None:
                    conn.close()
                    conn = None
                raise SandRunesError(f"request failed on POST /v1/chat/completions: {exc}") from exc
            except (OSError, http.client.HTTPException) as exc:
                if conn is not None:
                    conn.close()
                raise SandRunesError(f"request failed on POST /v1/chat/completions: {exc}") from exc
        if conn is None or resp is None:
            raise SandRunesError("request failed on POST /v1/chat/completions: connection closed")
        clean_end = False
        try:
            if resp.status >= 400:
                err_raw = resp.read().decode("utf-8", errors="replace")
                clean_end = True
                raise SandRunesError(f"HTTP {resp.status} on POST /v1/chat/completions", status=resp.status, body=err_raw)
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    clean_end = True
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    if resp.chunked and conn.sock is not None:
                        prev_to = conn.sock.gettimeout()
                        conn.sock.settimeout(0.2)
                        try:
                            resp.read(64)
                        except (OSError, http.client.HTTPException):
                            pass
                        finally:
                            try:
                                conn.sock.settimeout(prev_to)
                            except OSError:
                                pass
                    elif not resp.chunked and resp.length is not None and 0 < resp.length <= 2:
                        resp.read(resp.length)
                    clean_end = resp.isclosed()
                    break
                yield json.loads(payload)
        finally:
            self._release_conn(key, conn, clean_end and self._resp_keep_alive(resp))

    def responses(self, *, model: str = "local", input: Any, **kwargs: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "input": input, **kwargs}
        return self._request_json("POST", "/v1/responses", body)

    def anthropic_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "local",
        max_tokens: int = 1024,
        system: str | None = None,
        thinking: dict[str, Any] | None = None,
        priority: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
        if system is not None:
            body["system"] = system
        if thinking is not None:
            body["thinking"] = thinking
        return self._request_json(
            "POST",
            "/v1/messages",
            body,
            priority=priority,
            extra_headers={"anthropic-version": "2023-06-01"},
        )

    def embeddings(self, input_text: str | list[str], *, model: str = "local") -> dict[str, Any]:
        return self._request_json("POST", "/v1/embeddings", {"model": model, "input": input_text})

    def rerank(self, query: str, documents: list[str], *, model: str = "local", top_n: int | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "query": query, "documents": documents}
        if top_n is not None:
            body["top_n"] = top_n
        return self._request_json("POST", "/v1/rerank", body)
