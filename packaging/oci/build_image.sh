#!/usr/bin/env bash
# Build and verify locally only; pushing remains the protected workflow job.
set -euo pipefail
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ "$#" == 4 ]] || fail "usage: build_image.sh TARGET IMAGE_TAG ENGINE_VERSION SOURCE_SHA"
target="$1"; tag="$2"; version="$3"; source_sha="$4"
case "$target" in cpu|vulkan|cuda|rocm) ;; *) fail "invalid OCI target" ;; esac
[[ "$tag" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]*$ ]] || fail "invalid OCI image tag"
[[ "$source_sha" =~ ^[0-9a-f]{40}$ ]] || fail "invalid OCI source commit"
[[ "$(git rev-parse --verify 'HEAD^{commit}')" == "$source_sha" ]] || fail "OCI checkout differs from resolved source"
git diff-index --quiet HEAD -- || fail "OCI checkout has uncommitted tracked changes"
# GitHub checkout is clean; refusing untracked files guards COPY . . from
# picking up accidental source additions in an attested CI build context.
[[ -z "$(git ls-files --others --exclude-standard)" ]] || fail "OCI checkout contains untracked files"
image="ghcr.io/kyanitelabs/sandrunes:$tag-$target"
args=(--target "$target" -t "$image"
    --build-arg "SANDRUNES_SOURCE_COMMIT=$source_sha"
    --label "org.opencontainers.image.revision=$source_sha")
if [[ -n "$version" ]]; then
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$ ]] || fail "invalid SandRunes engine version"
    args+=(--build-arg "SANDRUNES_BUILD_VERSION=$version"
           --label "org.opencontainers.image.version=$version")
fi
docker build "${args[@]}" .
[[ "$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$image")" == "$source_sha" ]] ||
    fail "OCI image revision label mismatch"
if [[ -n "$version" ]]; then
    [[ "$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.version" }}' "$image")" == "$version" ]] ||
        fail "OCI image engine-version label mismatch"
    fast_run_args=(--rm --entrypoint /opt/sandrunes/bin/sandrunes-fast)
    if [[ "$target" == "cuda" ]]; then
        fast_run_args+=(-e "LD_LIBRARY_PATH=/opt/sandrunes/bin:/usr/local/cuda/lib64:/opt/sandrunes/cuda-stubs")
    fi
    [[ "$(docker run "${fast_run_args[@]}" "$image" --version)" == "sandrunes $version" ]] ||
        fail "OCI native executable product version mismatch"
fi
docker run --rm --entrypoint python3 "$image" /opt/sandrunes/tools/sandrune/sandrune --help >/dev/null
server_run_args=(--rm --entrypoint /opt/sandrunes/bin/llama-server)
if [[ "$target" == "cuda" ]]; then
    server_run_args+=(-e "LD_LIBRARY_PATH=/opt/sandrunes/bin:/usr/local/cuda/lib64:/opt/sandrunes/cuda-stubs")
fi
server_version="$(docker run "${server_run_args[@]}" "$image" --version 2>&1)"
[[ "$server_version" == *"commit $source_sha"* ]] || fail "OCI native server source commit mismatch"
printf 'OCI_VERIFIED_LOCAL=%s\n' "$image"
