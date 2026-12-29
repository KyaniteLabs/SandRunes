# Security Policy

 - [**Reporting a vulnerability**](#reporting-a-vulnerability)
 - [**Requirements**](#requirements)
 - [**Covered Topics**](#covered-topics)
 - [**Using SandRunes securely**](#using-sandrunes-securely)
   - [Untrusted models](#untrusted-models)
   - [Untrusted inputs](#untrusted-inputs)
   - [Data privacy](#data-privacy)
   - [Untrusted environments or networks](#untrusted-environments-or-networks)
   - [Multi-Tenant environments](#multi-tenant-environments)

## Reporting a vulnerability

If you have discovered a security vulnerability in **SandRunes** (`KyaniteLabs/SandRunes`) that falls inside the [covered topics](#covered-topics), please report it privately. **Do not disclose it as a public issue.** This gives us time to work with you on a fix before public exposure.

Please disclose it as a private [GitHub security advisory](https://github.com/KyaniteLabs/SandRunes/security/advisories/new) on `KyaniteLabs/SandRunes`.

If the vulnerability affects upstream `llama.cpp` core code rather than SandRunes-specific changes, please still report it to `KyaniteLabs/SandRunes` so we can patch SandRunes promptly and coordinate upstream disclosure as appropriate.

Please allow up to 90 days for remediation before public disclosure.

### Requirements

Before submitting your report, ensure you meet the following requirements:

- You have read this policy and checked existing advisories/issues for duplicates.
- Your report includes a clear impact summary and a working Proof-of-Concept (script, payload, or minimal reproduction steps).
- Reports generated purely by automated scanners without reproduction or triage may be closed.

### Covered Topics

Vulnerabilities in the following components of `KyaniteLabs/SandRunes` are in scope:

- `src/**/*`
- `ggml/**/*`
- `gguf-py/**/*`
- `tools/sandrune/**/*` (CLI, Web GUI server, Fleet Mesh router/node, MCP bridge, Code Mode sandbox, installers, and runtime bootstrapper)
- `tools/server/*`, **excluding** the following topics:
    - Features explicitly marked experimental
    - Deployment misconfigurations described under [Using SandRunes securely](#using-sandrunes-securely)
    - Pure resource-exhaustion Denial-of-Service bugs without memory corruption or privilege escalation (evaluated case-by-case)

For vulnerabilities inside `vendor/`, please also report them directly to the upstream third-party project.

## Using SandRunes securely

### Untrusted models

Be careful when running untrusted models (GGUF weights, `.kloop` adapters, `.keng` tables, or `FITQ 2.0` containers from unknown sources). *Always execute untrusted models inside an isolated environment* (containers, VMs, or SandRunes's fail-closed sandbox).

### Untrusted inputs

Models accept text, image, and audio inputs through multiple parsers and templates. Isolate inference processes, keep SandRunes and system libraries updated, and treat model outputs as untrusted data before passing them to shells, browsers, or external tools.

### Data privacy

Keep inference bound to loopback (`127.0.0.1`) unless explicitly sharing over a trusted private network (such as a Tailnet with authentication). SandRunes keeps `--cors-origins localhost` active on loopback binds so DNS-rebinding (`Host`) and CSRF (`Origin`) guards remain enabled.

### Untrusted environments or networks

If you cannot run SandRunes in an isolated environment or must expose a service across a network:
- Do not expose unauthenticated `ggml-rpc` (`rpc-server`) or `llama-server` ports to untrusted networks.
- Verify the SHA-256 checksum and SLSA provenance (`gh attestation verify`) of downloaded release archives and model artifacts.
- Encrypt traffic over TLS or a private WireGuard/Tailnet tunnel when serving across hosts.

### Multi-Tenant environments

If you run multiple models or users on one host, isolate processes, memory, and KV caches per tenant so untrusted requests cannot observe or influence another tenant's data.
