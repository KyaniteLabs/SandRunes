#!/usr/bin/env bash
# SandRunes installer (macOS & Linux / Asahi Linux)
# Installs into ~/.local/opt/sandrunes and symlinks ~/.local/bin/sandrune.
# Zero sudo required. Never modifies /usr. Verifies SHA-256 fail-closed.
set -eu
(set -o pipefail) 2>/dev/null && set -o pipefail

REPO="KyaniteLabs/SandRunes"
VERSION="latest"
DRY_RUN=0
PREFIX="${SANDRUNE_INSTALL_PREFIX:-${HOME}/.local/opt/sandrunes}"
BIN_DIR="${SANDRUNE_BIN_DIR_INSTALL:-${HOME}/.local/bin}"

usage() {
  cat <<'EOF'
SandRunes Installer

Usage:
  install.sh [--version <tag>] [--prefix <dir>] [--bin-dir <dir>] [--dry-run] [--help]

Options:
  --version <tag>   Release tag to install (default: latest), e.g. v0.9.0
  --prefix <dir>    Install directory (default: ~/.local/opt/sandrunes)
  --bin-dir <dir>   Symlink directory (default: ~/.local/bin)
  --dry-run         Print planned download, verification, and symlink steps only
  --help            Show this help message
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

validate_version() {
  case "$1" in
    latest) return 0 ;;
    *)
      printf '%s\n' "$1" | grep -Eq '^v?[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$' \
        || die "invalid version tag: $1"
      ;;
  esac
}

validate_path() {
  case "$1" in
    ''|'/'|*'/../'*|*'..')
      die "unsafe install path: $1"
      ;;
    *)
      # Reject control characters / newlines
      if printf '%s' "$1" | LC_ALL=C grep -q '[[:cntrl:]]'; then
        die "control character in path"
      fi
      ;;
  esac
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires an argument"
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --prefix)
      [ "$#" -ge 2 ] || die "--prefix requires an argument"
      PREFIX="$2"
      shift 2
      ;;
    --prefix=*)
      PREFIX="${1#*=}"
      shift
      ;;
    --bin-dir)
      [ "$#" -ge 2 ] || die "--bin-dir requires an argument"
      BIN_DIR="$2"
      shift 2
      ;;
    --bin-dir=*)
      BIN_DIR="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (try --help)"
      ;;
  esac
done

validate_version "$VERSION"
validate_path "$PREFIX"
validate_path "$BIN_DIR"

detect_platform() {
  os_raw="$(uname -s)"
  arch_raw="$(uname -m)"

  case "$os_raw" in
    Linux)  os="linux" ;;
    Darwin) os="darwin" ;;
    *) die "unsupported operating system: $os_raw (use install.ps1 on Windows or build from source)" ;;
  esac

  case "$arch_raw" in
    x86_64|amd64)   arch="x86_64" ;;
    aarch64|arm64)  arch="arm64" ;;
    *) die "unsupported architecture: $arch_raw (build from source with CMake)" ;;
  esac

  printf '%s-%s' "$os" "$arch"
}

fetch_text() {
  url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsSL -H 'Accept: application/vnd.github+json' "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only -qO- --header='Accept: application/vnd.github+json' "$url"
  else
    die "neither curl nor wget found"
  fi
}

fetch_file() {
  url="$1"
  out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -fsSL -o "$out" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only -qO "$out" "$url"
  else
    die "neither curl nor wget found"
  fi
}

sha256_file() {
  file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  else
    die "no SHA-256 tool found (install sha256sum or shasum); refusing unverified install"
  fi
}

resolve_latest_tag() {
  api_url="https://api.github.com/repos/${REPO}/releases/latest"
  json="$(fetch_text "$api_url")" || die "failed to query latest release from ${api_url}"
  tag="$(printf '%s' "$json" | tr ',' '\n' | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  [ -n "$tag" ] || die "could not parse tag_name from GitHub Releases response"
  validate_version "$tag"
  printf '%s' "$tag"
}

PLATFORM="$(detect_platform)"

if [ "$VERSION" = "latest" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    VERSION="<latest-release-tag>"
  else
    VERSION="$(resolve_latest_tag)"
  fi
fi

ASSET="sandrunes-${VERSION}-${PLATFORM}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
ARCHIVE_URL="${BASE_URL}/${ASSET}"
SUMS_URL="${BASE_URL}/SHA256SUMS"

if [ "$DRY_RUN" -eq 1 ]; then
  printf 'SandRunes dry-run plan\n'
  printf '  platform:     %s\n' "$PLATFORM"
  printf '  version:      %s\n' "$VERSION"
  printf '  archive:      %s\n' "$ARCHIVE_URL"
  printf '  checksums:    %s\n' "$SUMS_URL"
  printf '  install dir:  %s/versions/%s\n' "$PREFIX" "$VERSION"
  printf '  active link:  %s/current\n' "$PREFIX"
  printf '  bin symlink:  %s/sandrune -> %s/current/bin/sandrune\n' "$BIN_DIR" "$PREFIX"
  printf '  verification: mandatory SHA-256 match (fail-closed)\n'
  printf '  privileges:   user-local only (zero sudo, never modifies /usr)\n'
  exit 0
fi

command -v tar >/dev/null 2>&1 || die "tar is required"

TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT INT TERM

ARCHIVE_PATH="${TMPDIR_WORK}/${ASSET}"
SUMS_PATH="${TMPDIR_WORK}/SHA256SUMS"
EXTRACT_DIR="${TMPDIR_WORK}/extract"

printf 'Downloading %s ...\n' "$ARCHIVE_URL"
fetch_file "$ARCHIVE_URL" "$ARCHIVE_PATH" \
  || die "failed to download ${ARCHIVE_URL} (prebuilt release may not exist for ${PLATFORM}; build from source or try brew/yay)"

printf 'Downloading %s ...\n' "$SUMS_URL"
fetch_file "$SUMS_URL" "$SUMS_PATH" \
  || die "failed to download SHA256SUMS from ${SUMS_URL}; refusing unverified install"

EXPECTED_HASH="$(awk -v target="$ASSET" '
  {
    name = $2
    sub(/^\*/, "", name)
    if (name == target) { print tolower($1); exit }
  }
' "$SUMS_PATH")"

[ -n "$EXPECTED_HASH" ] || die "SHA256SUMS does not contain an entry for ${ASSET}; refusing unverified install"
printf '%s\n' "$EXPECTED_HASH" | grep -Eq '^[0-9a-f]{64}$' \
  || die "malformed SHA-256 digest for ${ASSET}"

ACTUAL_HASH="$(sha256_file "$ARCHIVE_PATH" | tr '[:upper:]' '[:lower:]')"
if [ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]; then
  die "SHA-256 mismatch for ${ASSET} (expected ${EXPECTED_HASH}, got ${ACTUAL_HASH})"
fi
printf 'Verified SHA-256: %s\n' "$ACTUAL_HASH"

mkdir -p "$EXTRACT_DIR" "${PREFIX}/versions" "$BIN_DIR"
tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR"

DEST="${PREFIX}/versions/${VERSION}"
rm -rf "$DEST"

# Handle archive with either a single top-level directory or flat bin/ layout
ENTRY_COUNT="$(find "$EXTRACT_DIR" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')"
if [ "$ENTRY_COUNT" -eq 1 ] && [ -d "$(find "$EXTRACT_DIR" -mindepth 1 -maxdepth 1)" ]; then
  INNER="$(find "$EXTRACT_DIR" -mindepth 1 -maxdepth 1)"
  mv "$INNER" "$DEST"
else
  mv "$EXTRACT_DIR" "$DEST"
fi

ln -sfn "$DEST" "${PREFIX}/current"

for cmd in sandrune sandrunes sandrune-tui sandrunes-tui llama-cli llama-bench llama-server; do
  if [ -x "${PREFIX}/current/bin/${cmd}" ]; then
    ln -sfn "${PREFIX}/current/bin/${cmd}" "${BIN_DIR}/${cmd}"
  elif [ -x "${PREFIX}/current/${cmd}" ]; then
    ln -sfn "${PREFIX}/current/${cmd}" "${BIN_DIR}/${cmd}"
  fi
done

printf 'Installed SandRunes %s to %s\n' "$VERSION" "$DEST"
printf 'Symlinked binaries into %s\n' "$BIN_DIR"

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    printf '\nAdd %s to your PATH:\n' "$BIN_DIR"
    printf '  export PATH="%s:$PATH"\n' "$BIN_DIR"
    ;;
esac

printf '\nVerify your GPU with:\n  sandrune doctor\n'
