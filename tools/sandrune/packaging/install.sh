#!/usr/bin/env bash
# SandRunes one-line installer for macOS (Apple Silicon) and Linux (x86_64 / arm64).
# Usage: curl -fsSL https://raw.githubusercontent.com/KyaniteLabs/SandRunes/main/tools/sandrune/packaging/install.sh | bash
set -euo pipefail

REPO="${SANDRUNES_REPO:-KyaniteLabs/SandRunes}"
VERSION="${SANDRUNES_VERSION:-latest}"
PREFIX="${SANDRUNES_PREFIX:-$HOME/.local}"
BACKEND="${SANDRUNES_BACKEND:-auto}"

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "ERROR: required tool not found: $1" >&2
        exit 1
    }
}

need_cmd curl
need_cmd tar
need_cmd python3

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
    darwin:arm64|darwin:aarch64)
        TARGET="macos-arm64-metal"
        ;;
    linux:x86_64|linux:amd64)
        if [[ "${BACKEND}" == "cuda" ]] || { [[ "${BACKEND}" == "auto" ]] && command -v nvidia-smi >/dev/null 2>&1; }; then
            TARGET="linux-x86_64-cuda"
        else
            TARGET="linux-x86_64-vulkan"
        fi
        ;;
    linux:aarch64|linux:arm64)
        TARGET="linux-arm64-vulkan"
        ;;
    *)
        echo "ERROR: unsupported OS/arch ${OS}/${ARCH}. Build from source with CMake." >&2
        exit 1
        ;;
esac

if [[ "${VERSION}" == "latest" ]]; then
    TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')"
else
    TAG="${VERSION}"
fi

ARCHIVE="sandrunes-${TAG}-${TARGET}.tar.gz"
SHA_FILE="${ARCHIVE}.sha256"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_WORK}"' EXIT

echo "Downloading SandRunes ${TAG} (${TARGET})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR_WORK}/${ARCHIVE}"
curl -fsSL "${BASE_URL}/${SHA_FILE}" -o "${TMPDIR_WORK}/${SHA_FILE}"

echo "Verifying SHA-256 checksum..."
if command -v sha256sum >/dev/null 2>&1; then
    (cd "${TMPDIR_WORK}" && sha256sum -c "${SHA_FILE}")
elif command -v shasum >/dev/null 2>&1; then
    (cd "${TMPDIR_WORK}" && shasum -a 256 -c "${SHA_FILE}")
else
    echo "ERROR: neither sha256sum nor shasum found for verification" >&2
    exit 1
fi

INSTALL_ROOT="${PREFIX}/lib/sandrunes"
BIN_DIR="${PREFIX}/bin"
mkdir -p "${INSTALL_ROOT}" "${BIN_DIR}"

tar -xzf "${TMPDIR_WORK}/${ARCHIVE}" -C "${TMPDIR_WORK}"
STAGE="${TMPDIR_WORK}/sandrunes-${TAG}-${TARGET}"
if [[ ! -x "${STAGE}/bin/llama-server" || ! -f "${STAGE}/tools/sandrune/sandrune" ]]; then
    echo "ERROR: extracted archive is missing required SandRunes binaries" >&2
    exit 1
fi
# Verify staged binary executes cleanly before touching any existing installation.
LD_LIBRARY_PATH="${STAGE}/bin${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" "${STAGE}/bin/llama-cli" --version >/dev/null

NEXT_DIR="${INSTALL_ROOT}/next.$$"
PREV_DIR="${INSTALL_ROOT}/previous"
rm -rf "${NEXT_DIR}"
mv "${STAGE}" "${NEXT_DIR}"
rm -rf "${PREV_DIR}"
if [[ -d "${INSTALL_ROOT}/current" ]]; then
    mv "${INSTALL_ROOT}/current" "${PREV_DIR}"
fi
if ! mv "${NEXT_DIR}" "${INSTALL_ROOT}/current"; then
    if [[ -d "${PREV_DIR}" ]]; then
        mv "${PREV_DIR}" "${INSTALL_ROOT}/current" || true
    fi
    echo "ERROR: atomic install swap failed; previous installation restored" >&2
    exit 1
fi
rm -rf "${PREV_DIR}"

cat > "${BIN_DIR}/sandrunes" <<EOF
#!/usr/bin/env bash
export SANDRUNES_BIN_DIR="${INSTALL_ROOT}/current/bin"
exec python3 "${INSTALL_ROOT}/current/tools/sandrune/sandrune" "\$@"
EOF
chmod 0755 "${BIN_DIR}/sandrunes"
ln -sf "sandrunes" "${BIN_DIR}/sandrune"

cat > "${BIN_DIR}/sandrunes-tui" <<EOF
#!/usr/bin/env bash
export SANDRUNES_BIN_DIR="${INSTALL_ROOT}/current/bin"
exec python3 "${INSTALL_ROOT}/current/tools/sandrune/sandrune-tui" "\$@"
EOF
chmod 0755 "${BIN_DIR}/sandrunes-tui"
ln -sf "sandrunes-tui" "${BIN_DIR}/sandrune-tui"

echo ""
echo "Installed SandRunes ${TAG} (${TARGET}) to ${INSTALL_ROOT}/current"
echo "Wrappers installed at ${BIN_DIR}/sandrunes and ${BIN_DIR}/sandrunes-tui"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    echo "Add to PATH: export PATH=\"${BIN_DIR}:\$PATH\""
fi
echo "Quick start: sandrunes doctor && sandrunes run qwen3:4b"
