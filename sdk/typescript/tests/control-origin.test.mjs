import test from "node:test";
import assert from "node:assert/strict";
// The package test uses built output; isolated source validation can opt into Node's type stripping.
const { SandRunesClient, SandRunesError } = await import(
  process.env.SANDRUNES_SDK_TEST_SOURCE === "1" ? "../src/index.ts" : "../dist/index.js"
);

test("a 404 never retries an inferred control origin", async () => {
  for (const apiKey of [undefined, "synthetic-key"]) {
    for (const method of ["GET", "POST"]) {
      const calls = [];
      const client = new SandRunesClient({
        baseUrl: "http://127.0.0.1:8080", apiKey,
        fetchImpl: async (url, options) => {
          calls.push({ url, options });
          return new Response("{}", { status: 404 });
        },
      });
      await assert.rejects(
        method === "GET" ? client.meshStatus() : client.fleetPlan({ synthetic: true }),
        (err) => err instanceof SandRunesError && err.status === 404,
      );
      assert.equal(calls.length, 1);
      assert.equal(new URL(calls[0].url).port, "8080");
    }
  }
});

test("explicit control endpoint remains separate from inference", async () => {
  const calls = [];
  const client = new SandRunesClient({
    baseUrl: "http://127.0.0.1:8080",
    controlUrl: "http://127.0.0.1:9099",
    apiKey: "synthetic-key",
    fetchImpl: async (url, options) => {
      calls.push({ url, options });
      return new Response('{"ok":true}');
    },
  });
  assert.deepEqual(await client.fleetPlan({ synthetic: true }), { ok: true });
  assert.equal(new URL(calls[0].url).port, "9099");
  assert.equal(calls[0].options.headers.Authorization, "Bearer synthetic-key");
  assert.deepEqual(JSON.parse(calls[0].options.body), { synthetic: true });
  await client.models();
  assert.equal(new URL(calls[1].url).port, "8080");
});
