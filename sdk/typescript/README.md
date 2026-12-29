# `@sandrunes/sdk` (TypeScript / ESM SDK)

Zero-dependency TypeScript/ESM client for SandRunes local and Fleet Mesh inference servers.

> Status: `@sandrunes/sdk` is built from source in this repository. Tagged release publishing via npm OIDC Trusted Publishing is wired in `.github/workflows/sandrune-sdk-publish.yml` and runs once the `SANDRUNES_NPM_ENABLED` repository variable is set to `true`.

## Requirements

- Node.js `>= 18.0.0` (Node 22 recommended for development and publishing)

## Build, Test, and Dry-Run Pack

`sdk/typescript` intentionally has no lockfile, so install dependencies directly from `package.json`:

```bash
cd sdk/typescript
npm install --no-audit --no-fund
npm run build
npm test
npm pack --dry-run
```

## Quick Start

After running `npm run build`, import from `./dist/index.js` (or link locally with `npm link`):

```ts
import { SandRunesClient, SandRunesError } from "@sandrunes/sdk";

const client = new SandRunesClient({
  baseUrl: "http://127.0.0.1:8080",
  defaultPriority: "interactive",
});

try {
  const reply = await client.chat({
    model: "local",
    messages: [{ role: "user", content: "Hello!" }],
  });
  console.log(reply);
} catch (err) {
  if (err instanceof SandRunesError) {
    console.error(err.message, err.status, err.body);
  }
  throw err;
}
```

## Streaming Chat

```ts
for await (const chunk of client.streamChat({
  model: "local",
  messages: [{ role: "user", content: "Stream a short reply." }],
})) {
  process.stdout.write(JSON.stringify(chunk) + "\n");
}
```

## Explicit Control Origin (Split-Port Setups)

Control endpoints (`/v1/mesh/*` and `/v1/sandrune/*`) route to `controlUrl` when set, and otherwise to `baseUrl`. The SDK never infers a control origin from HTTP 404 or replays a request to a different port.

```ts
const client = new SandRunesClient({
  baseUrl: "http://127.0.0.1:8080",
  controlUrl: "http://127.0.0.1:8088",
  apiKey: process.env.SANDRUNES_API_KEY,
});

const status = await client.meshStatus();
```

The equivalent Python SDK option is `control_url` (see [../python/README.md](../python/README.md)).

## Exports

All public exports live in `src/index.ts`:

- Classes:
  - `SandRunesClient`
  - `SandRunesError` (readonly `status?: number`, `body?: unknown`)
- Types and interfaces:
  - `SandRunesPriority` (`"interactive" | "normal" | "batch" | "P0" | "P1" | "P2"`)
  - `SandRunesClientOptions` (`baseUrl?`, `controlUrl?`, `apiKey?`, `defaultPriority?`, `defaultRoute?`, `fetchImpl?`)
  - `ChatMessage` (`role`, `content`, `name?`, `tool_call_id?`)
  - `ChatRequest` (`model?`, `draft_model?`, `messages`, `temperature?`, `max_tokens?`, `response_format?`, `tools?`, `priority?`, `route?`)

## `SandRunesClient` Methods

| Method | HTTP Route | Origin |
| :--- | :--- | :--- |
| `health()` | `GET /health` | `baseUrl` |
| `models()` | `GET /v1/models` | `baseUrl` |
| `chat(req)` | `POST /v1/chat/completions` (`stream: false`) | `baseUrl` |
| `streamChat(req)` | `POST /v1/chat/completions` (`stream: true`, SSE) | `baseUrl` |
| `responses(payload)` | `POST /v1/responses` | `baseUrl` |
| `anthropicMessages(payload, priority?)` | `POST /v1/messages` (`anthropic-version: 2023-06-01`) | `baseUrl` |
| `embeddings(input, model?)` | `POST /v1/embeddings` | `baseUrl` |
| `rerank(query, documents, model?, top_n?)` | `POST /v1/rerank` | `baseUrl` |
| `meshStatus()` | `GET /v1/mesh/status` | `controlUrl ?? baseUrl` |
| `discover(source?, sanitized?)` | `GET /v1/sandrune/discover` | `controlUrl ?? baseUrl` |
| `optimizeStatus()` | `GET /v1/sandrune/optimize/status` | `controlUrl ?? baseUrl` |
| `constrainedPlan(spec?)` | `GET` or `POST /v1/sandrune/constrained-plan` | `controlUrl ?? baseUrl` |
| `fleetPlan(spec?)` | `GET` or `POST /v1/sandrune/fleet/plan` | `controlUrl ?? baseUrl` |
| `fleetFailoverDrill(spec)` | `POST /v1/sandrune/fleet/failover-drill` | `controlUrl ?? baseUrl` |

`baseUrl` and `controlUrl` must start with `http://` or `https://` (default `baseUrl`: `http://127.0.0.1:8080`). `apiKey` sets `Authorization: Bearer <apiKey>`. `priority` and `route` set `X-Sandrune-Priority` and `X-Sandrune-Route`.

## Release Publishing

`.github/workflows/sandrune-sdk-publish.yml` validates both SDK packages on pull requests touching `sdk/**` or the workflow itself. On version tags (or manual `workflow_dispatch` with `publish: true`), it publishes `@sandrunes/sdk` using npm OIDC Trusted Publishing (`--provenance --access public`) when `vars.SANDRUNES_NPM_ENABLED == 'true'`.
