#!/usr/bin/env bash
# Release source/tag binding. No tag writes or release operations.
set -euo pipefail

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
validate_tag() {
    [[ "$1" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[A-Za-z0-9]+(\.[A-Za-z0-9]+)*)?$ ]] ||
        fail "invalid SandRunes release version tag"
}
validate_sha() {
    [[ "$1" =~ ^[0-9a-f]{40}$ ]] || fail "invalid release source SHA"
}
head_commit() { git rev-parse --verify 'HEAD^{commit}'; }
assert_remote_tag() {
    local tag="$1" expected="$2" actual
    validate_tag "$tag"
    validate_sha "$expected"
    # Fetch only to FETCH_HEAD, never create/update a local or remote tag.
    git fetch --no-tags origin "refs/tags/$tag"
    actual="$(git rev-parse --verify 'FETCH_HEAD^{commit}')" ||
        fail "release tag does not peel to a commit"
    [[ "$actual" == "$expected" ]] ||
        fail "release tag commit differs from immutable source commit"
}
case "${1:-}" in
resolve)
    event="${GITHUB_EVENT_NAME:?}"
    event_ref="${GITHUB_REF:?}"
    event_sha="${GITHUB_SHA:?}"
    input_tag="${RELEASE_INPUT_TAG:-}"
    attach="${RELEASE_ATTACH:-false}"
    validate_sha "$event_sha"
    [[ "$attach" == true || "$attach" == false ]] || fail "invalid attach_release value"
    head="$(head_commit)"
    event_commit="$(git rev-parse --verify "${event_sha}^{commit}")" ||
        fail "event SHA does not peel to a commit"
    [[ "$head" == "$event_commit" ]] ||
        fail "checkout HEAD differs from event commit"
    publish=false
    case "$event_ref" in
    refs/tags/*)
        tag="${event_ref#refs/tags/}"
        validate_tag "$tag"
        [[ -z "$input_tag" || "$input_tag" == "$tag" ]] ||
            fail "manual tag input contradicts event tag"
        [[ "$event" == push || "$event" == workflow_dispatch ]] ||
            fail "unsupported release event"
        if [[ "$event" == push || "$attach" == true ]]; then publish=true; fi
        # Even a dry-run from a tag must reflect its actual event ref.
        assert_remote_tag "$tag" "$head"
        ;;
    refs/heads/*)
        [[ "$event" == workflow_dispatch ]] || fail "unsupported branch release event"
        if [[ "$attach" == true ]]; then
            [[ "$event_ref" == refs/heads/main ]] || fail "release attach requires main or a tag ref"
            [[ -n "$input_tag" ]] || fail "release attach requires an explicit existing tag"
            tag="$input_tag"
            publish=true
            assert_remote_tag "$tag" "$head"
        else
            # Branch dry-runs label a build without touching or requiring a tag.
            tag="${input_tag:-v0.10.3}"
            validate_tag "$tag"
        fi
        ;;
    *) fail "unsupported release ref" ;;
    esac
    {
        printf 'tag=%s\n' "$tag"
        printf 'source_sha=%s\n' "$head"
        printf 'publish=%s\n' "$publish"
    } >>"${GITHUB_OUTPUT:?}"
    ;;
verify)
    tag="${RELEASE_TAG:?}"
    sha="${RELEASE_SOURCE_SHA:?}"
    validate_sha "$sha"
    [[ "$(head_commit)" == "$sha" ]] || fail "publish checkout differs from immutable source commit"
    assert_remote_tag "$tag" "$sha"
    ;;
*) fail "usage: resolve_release_identity.sh resolve|verify" ;;
esac
