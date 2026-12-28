#!/usr/bin/env bash
# Executed in each Docker builder, before native CMake configuration.
set -euo pipefail
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
version="${SANDRUNES_BUILD_VERSION:-}"
source_sha="${SANDRUNES_SOURCE_COMMIT:-}"
identity_args=()
if [[ -n "$version" ]]; then
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$ ]] || fail "invalid SandRunes engine version"
    identity_args+=("-DSANDRUNES_BUILD_VERSION=$version")
fi
if [[ -n "$source_sha" ]]; then
    [[ "$source_sha" =~ ^[0-9a-f]{40}$ ]] || fail "invalid OCI source commit"
    actual="$(git rev-parse --verify 'HEAD^{commit}')" || fail "OCI source checkout has no Git commit"
    [[ "$actual" == "$source_sha" ]] || fail "OCI build context commit differs from requested source"
    identity_args+=("-DLLAMA_BUILD_COMMIT=$source_sha")
fi
# No positional override may silently supersede the externally pinned values.
for arg in "$@"; do
    case "$arg" in
        -DSANDRUNES_BUILD_VERSION*|-DLLAMA_BUILD_COMMIT*|SANDRUNES_BUILD_VERSION*|LLAMA_BUILD_COMMIT*) fail "identity flags must be supplied through build args" ;;
    esac
done
exec cmake "$@" "${identity_args[@]}"
