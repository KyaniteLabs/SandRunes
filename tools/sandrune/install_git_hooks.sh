#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
HOOKS_DIR="${REPO_ROOT}/.githooks"
REQUIRED_HOOKS=(pre-commit commit-msg pre-push)

CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then
    CHECK_ONLY=1
elif [ -n "${1:-}" ]; then
    echo "Usage: $0 [--check]" >&2
    exit 2
fi

if [ ! -d "${HOOKS_DIR}" ]; then
    echo "[FAIL] Missing ${HOOKS_DIR}" >&2
    exit 1
fi

for hook in "${REQUIRED_HOOKS[@]}"; do
    hook_path="${HOOKS_DIR}/${hook}"
    if [ ! -f "${hook_path}" ]; then
        echo "[FAIL] Missing hook: .githooks/${hook}" >&2
        exit 1
    fi
    if [ "${CHECK_ONLY}" -eq 0 ] && [ ! -x "${hook_path}" ]; then
        chmod +x "${hook_path}"
    fi
    if [ ! -x "${hook_path}" ]; then
        echo "[FAIL] Hook is not executable: .githooks/${hook}" >&2
        exit 1
    fi
done

if [ "${CHECK_ONLY}" -eq 1 ]; then
    CURRENT="$(git -C "${REPO_ROOT}" config --get core.hooksPath || true)"
    if [ "${CURRENT}" != ".githooks" ]; then
        echo "[FAIL] git core.hooksPath is '${CURRENT:-<unset>}' (expected '.githooks'). Run: bash tools/sandrune/install_git_hooks.sh" >&2
        exit 1
    fi
    echo "[PASS] git core.hooksPath=.githooks and hooks (${REQUIRED_HOOKS[*]}) are executable."
    exit 0
fi

git -C "${REPO_ROOT}" config core.hooksPath .githooks
echo "[PASS] Configured core.hooksPath=.githooks (${REQUIRED_HOOKS[*]} active)."
