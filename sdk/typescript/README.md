# `@sandrunes/sdk` (TypeScript / ESM SDK)

Zero-dependency TypeScript/ESM client for SandRunes local and Fleet Mesh servers (`/v1/chat/completions`, `/v1/messages`, `/v1/embeddings`, `/v1/mesh/status`, and trusted control-origin enforcement).

> Note: `@sandrunes/sdk` is built from source in this repository and is not yet published to npm.

## Build & Test Locally

Requires Node.js `>= 18.0.0`.

```bash
cd sdk/typescript
npm ci
npm run build
npm test
```

## Local Usage

After running `npm run build`, import from `./dist/index.js` or link the workspace package locally (`npm link`).
