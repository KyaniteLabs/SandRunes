"""Zero-dependency stdlib client for SandRunes (OpenAI, Anthropic, Ollama & Mesh APIs)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse, urlunparse
from typing import Any, Iterator

_CONTROL_PATH_PREFIXES = ("/v1/mesh/", "/v1/sandrune/")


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
        self._discovered_control_url: str | None = None
        self.api_key = api_key
        self.timeout = float(timeout)
        self.default_priority = default_priority
        self.default_route = default_route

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

    def _sibling_control_url(self) -> str | None:
        parsed = urlparse(self.base_url)
        if parsed.port != 8080 or not parsed.hostname:
            return None
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        return urlunparse((parsed.scheme, f"{host}:8088", "", "", "", "")).rstrip("/")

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
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(priority=priority, route=route, extra=extra_headers),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            try:
                err_body = json.loads(err_raw) if err_raw.strip() else err_raw
            except ValueError:
                err_body = err_raw
            raise SandRunesError(f"HTTP {exc.code} on {method} {path}", status=exc.code, body=err_body) from exc
        except (OSError, ValueError) as exc:
            raise SandRunesError(f"request failed on {method} {path}: {exc}") from exc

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
        base = (self.control_url or self._discovered_control_url or self.base_url) if is_control else self.base_url
        try:
            return self._do_request_json(base, method, path, data, priority=priority, route=route, extra_headers=extra_headers)
        except SandRunesError as exc:
            if is_control and exc.status == 404 and self.control_url is None and self._discovered_control_url is None:
                sibling = self._sibling_control_url()
                if sibling:
                    try:
                        res = self._do_request_json(sibling, method, path, data, priority=priority, route=route, extra_headers=extra_headers)
                    except SandRunesError:
                        raise exc
                    self._discovered_control_url = sibling
                    return res
            raise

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
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(priority=priority, route=route, extra={"Accept": "text/event-stream"}),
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
