export type SandRunesPriority = "interactive" | "normal" | "batch" | "P0" | "P1" | "P2";

export interface SandRunesClientOptions {
  baseUrl?: string;
  controlUrl?: string;
  apiKey?: string;
  defaultPriority?: SandRunesPriority;
  defaultRoute?: string;
  fetchImpl?: typeof fetch;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | Array<Record<string, unknown>>;
  name?: string;
  tool_call_id?: string;
}

export interface ChatRequest {
  model?: string;
  draft_model?: string;
  messages: ChatMessage[];
  temperature?: number;
  max_tokens?: number;
  response_format?: Record<string, unknown>;
  tools?: Array<Record<string, unknown>>;
  priority?: SandRunesPriority;
  route?: string;
}

export class SandRunesError extends Error {
  readonly status?: number;
  readonly body?: unknown;

  constructor(message: string, status?: number, body?: unknown) {
    super(message);
    this.name = "SandRunesError";
    this.status = status;
    this.body = body;
  }
}

export class SandRunesClient {
  private readonly baseUrl: string;
  private readonly controlUrl?: string;
  private discoveredControlUrl?: string;
  private readonly apiKey?: string;
  private readonly defaultPriority?: SandRunesPriority;
  private readonly defaultRoute?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: SandRunesClientOptions = {}) {
    const raw = (options.baseUrl ?? "http://127.0.0.1:8080").trim().replace(/\/+$/, "");
    if (!raw.startsWith("http://") && !raw.startsWith("https://")) {
      throw new Error(`baseUrl must start with http:// or https://, got ${raw}`);
    }
    this.baseUrl = raw;
    if (options.controlUrl !== undefined) {
      const ctrl = options.controlUrl.trim().replace(/\/+$/, "");
      if (!ctrl.startsWith("http://") && !ctrl.startsWith("https://")) {
        throw new Error(`controlUrl must start with http:// or https://, got ${ctrl}`);
      }
      this.controlUrl = ctrl;
    }
    this.apiKey = options.apiKey;
    this.defaultPriority = options.defaultPriority;
    this.defaultRoute = options.defaultRoute;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch;
  }

  private buildHeaders(opts?: {
    priority?: SandRunesPriority;
    route?: string;
    extra?: Record<string, string>;
  }): Record<string, string> {
    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
    };
    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    const prio = opts?.priority ?? this.defaultPriority;
    if (prio) headers["X-Sandrune-Priority"] = prio;
    const route = opts?.route ?? this.defaultRoute;
    if (route) headers["X-Sandrune-Route"] = route;
    if (opts?.extra) Object.assign(headers, opts.extra);
    return headers;
  }

  private siblingControlUrl(): string | undefined {
    try {
      const parsed = new URL(this.baseUrl);
      if (parsed.port !== "8080") return undefined;
      parsed.port = "8088";
      parsed.pathname = "";
      parsed.search = "";
      parsed.hash = "";
      return parsed.toString().replace(/\/+$/, "");
    } catch {
      return undefined;
    }
  }

  private async doRequestJson<T = Record<string, unknown>>(
    base: string,
    method: string,
    path: string,
    body?: unknown,
    opts?: { priority?: SandRunesPriority; route?: string; extra?: Record<string, string> },
  ): Promise<T> {
    const res = await this.fetchImpl(`${base}${path}`, {
      method,
      headers: this.buildHeaders(opts),
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await res.text();
    let parsed: unknown = text;
    try {
      parsed = text.trim() ? JSON.parse(text) : {};
    } catch {
      // preserve raw body for diagnostics
    }
    if (!res.ok) {
      throw new SandRunesError(`HTTP ${res.status} on ${method} ${path}`, res.status, parsed);
    }
    return parsed as T;
  }

  private async requestJson<T = Record<string, unknown>>(
    method: string,
    path: string,
    body?: unknown,
    opts?: { priority?: SandRunesPriority; route?: string; extra?: Record<string, string> },
  ): Promise<T> {
    const isControl = path.startsWith("/v1/mesh/") || path.startsWith("/v1/sandrune/");
    const base = isControl ? (this.controlUrl ?? this.discoveredControlUrl ?? this.baseUrl) : this.baseUrl;
    try {
      return await this.doRequestJson<T>(base, method, path, body, opts);
    } catch (err) {
      if (
        isControl &&
        err instanceof SandRunesError &&
        err.status === 404 &&
        this.controlUrl === undefined &&
        this.discoveredControlUrl === undefined
      ) {
        const sibling = this.siblingControlUrl();
        if (sibling) {
          try {
            const retryRes = await this.doRequestJson<T>(sibling, method, path, body, opts);
            this.discoveredControlUrl = sibling;
            return retryRes;
          } catch {
            throw err;
          }
        }
      }
      throw err;
    }
  }

  health() {
    return this.requestJson("GET", "/health");
  }

  models() {
    return this.requestJson("GET", "/v1/models");
  }

  meshStatus() {
    return this.requestJson("GET", "/v1/mesh/status");
  }

  discover(source = "all", sanitized = true) {
    const flag = sanitized ? "1" : "0";
    return this.requestJson("GET", `/v1/sandrune/discover?source=${encodeURIComponent(source)}&sanitized=${flag}`);
  }

  optimizeStatus() {
    return this.requestJson("GET", "/v1/sandrune/optimize/status");
  }

  constrainedPlan(spec?: Record<string, unknown>) {
    if (!spec) {
      return this.requestJson("GET", "/v1/sandrune/constrained-plan");
    }
    return this.requestJson("POST", "/v1/sandrune/constrained-plan", spec);
  }

  fleetPlan(spec?: Record<string, unknown>) {
    if (!spec) {
      return this.requestJson("GET", "/v1/sandrune/fleet/plan");
    }
    return this.requestJson("POST", "/v1/sandrune/fleet/plan", spec);
  }

  fleetFailoverDrill(spec: { drop_peer_id: string; nodes?: Array<Record<string, unknown>>; model?: Record<string, unknown>; mode?: string }) {
    return this.requestJson("POST", "/v1/sandrune/fleet/failover-drill", spec);
  }

  chat(req: ChatRequest) {
    const { priority, route, ...payload } = req;
    return this.requestJson(
      "POST",
      "/v1/chat/completions",
      { model: req.model ?? "local", stream: false, ...payload },
      { priority, route },
    );
  }

  async *streamChat(req: ChatRequest): AsyncGenerator<Record<string, unknown>> {
    const { priority, route, ...payload } = req;
    const res = await this.fetchImpl(`${this.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: this.buildHeaders({ priority, route, extra: { Accept: "text/event-stream" } }),
      body: JSON.stringify({ model: req.model ?? "local", stream: true, ...payload }),
    });
    if (!res.ok || !res.body) {
      throw new SandRunesError(`HTTP ${res.status} on POST /v1/chat/completions`, res.status, await res.text());
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") return;
        yield JSON.parse(data) as Record<string, unknown>;
      }
    }
  }

  responses(payload: Record<string, unknown>) {
    return this.requestJson("POST", "/v1/responses", { model: "local", ...payload });
  }

  anthropicMessages(payload: Record<string, unknown>, priority?: SandRunesPriority) {
    return this.requestJson("POST", "/v1/messages", payload, {
      priority,
      extra: { "anthropic-version": "2023-06-01" },
    });
  }

  embeddings(input: string | string[], model = "local") {
    return this.requestJson("POST", "/v1/embeddings", { model, input });
  }

  rerank(query: string, documents: string[], model = "local", top_n?: number) {
    return this.requestJson("POST", "/v1/rerank", { model, query, documents, ...(top_n ? { top_n } : {}) });
  }
}
