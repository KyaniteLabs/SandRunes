#!/bin/sh
# SandRunes installer (macOS & Linux / Asahi Linux)
# Pure POSIX sh. Installs into ~/.local/opt/sandrunes and symlinks ~/.local/bin/sandrune.
# Zero sudo required. Never modifies system directories. Verifies SHA-256 fail-closed.
set -eu
umask 022

REPO="KyaniteLabs/SandRunes"
VERSION="latest"
DRY_RUN=0
PINNED_SHA256="${SANDRUNE_INSTALL_SHA256:-}"
PREFIX="${SANDRUNE_INSTALL_PREFIX:-${HOME:-}/.local/opt/sandrunes}"
BIN_DIR="${SANDRUNE_BIN_DIR_INSTALL:-${HOME:-}/.local/bin}"

usage() {
  cat <<'EOF'
SandRunes Installer

Usage:
  install.sh [--version <tag>] [--prefix <dir>] [--bin-dir <dir>] [--sha256 <hex>] [--dry-run] [--help]

Options:
  --version <tag>   Release tag to install (default: latest), e.g. v0.10.0
  --prefix <dir>    Absolute user-local install directory (default: ~/.local/opt/sandrunes)
  --bin-dir <dir>   Absolute user-local symlink directory (default: ~/.local/bin)
  --sha256 <hex>    Optional pinned 64-hex SHA-256 digest (overrides SHA256SUMS lookup)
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
      printf '%s\n' "$1" | LC_ALL=C grep -Eq '^v?[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$' \
        || die "invalid version tag: $1"
      ;;
  esac
}

validate_sha256() {
  printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[0-9A-Fa-f]{64}$' \
    || die "invalid SHA-256 digest (expected 64 hex chars): $1"
}

validate_path() {
  raw="$1"
  label="$2"
  [ -n "$raw" ] || die "empty ${label} path"

  # Reject control characters / newlines
  if printf '%s' "$raw" | LC_ALL=C grep -q '[[:cntrl:]]'; then
    die "control character in ${label} path"
  fi

  # Require absolute path so version/current symlinks remain valid
  case "$raw" in
    /*) ;;
    *) die "${label} must be an absolute path: $raw" ;;
  esac

  # Reject parent-directory traversal segments
  case "$raw" in
    '..' | '../'* | *'/../'* | *'/..')
      die "path traversal not allowed in ${label}: $raw"
      ;;
  esac

  # Strip trailing slashes (except root) before system-directory check
  norm="$raw"
  while [ "$norm" != "/" ]; do
    case "$norm" in
      */) norm="${norm%/}" ;;
      *) break ;;
    esac
  done

  case "$norm" in
    '/' \
    | '/usr' | '/usr/'* \
    | '/etc' | '/etc/'* \
    | '/bin' | '/bin/'* \
    | '/sbin' | '/sbin/'* \
    | '/lib' | '/lib/'* \
    | '/lib64' | '/lib64/'* \
    | '/boot' | '/boot/'* \
    | '/dev' | '/dev/'* \
    | '/proc' | '/proc/'* \
    | '/sys' | '/sys/'* \
    | '/var' | '/var/'* \
    | '/opt' | '/opt/'* \
    | '/System' | '/System/'* \
    | '/Library' | '/Library/'* \
    | '/Applications' | '/Applications/'*)
      die "refusing protected system path for ${label}: $raw"
      ;;
  esac
}

assert_https_url() {
  case "$1" in
    https://*) ;;
    *) die "refusing non-HTTPS URL: $1" ;;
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
    --sha256)
      [ "$#" -ge 2 ] || die "--sha256 requires an argument"
      PINNED_SHA256="$2"
      shift 2
      ;;
    --sha256=*)
      PINNED_SHA256="${1#*=}"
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
validate_path "$PREFIX" "--prefix"
validate_path "$BIN_DIR" "--bin-dir"
if [ -n "$PINNED_SHA256" ]; then
  validate_sha256 "$PINNED_SHA256"
  PINNED_SHA256="$(printf '%s' "$PINNED_SHA256" | tr '[:upper:]' '[:lower:]')"
fi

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
  assert_https_url "$url"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 \
      --max-redirs 5 --connect-timeout 15 --max-time 60 \
      -fsSL -H 'Accept: application/vnd.github+json' "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only --secure-protocol=TLSv1_2 \
      --max-redirect=5 --timeout=30 --tries=2 \
      -qO- --header='Accept: application/vnd.github+json' "$url"
  else
    die "neither curl nor wget found"
  fi
}

fetch_file() {
  url="$1"
  out="$2"
  assert_https_url "$url"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 \
      --max-redirs 5 --connect-timeout 15 --max-time 300 \
      -fsSL -o "$out" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget --https-only --secure-protocol=TLSv1_2 \
      --max-redirect=5 --timeout=30 --tries=2 \
      -qO "$out" "$url"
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

verify_tar_entries_safe() {
  archive="$1"
  list_file="$2"
  tar -tzf "$archive" >"$list_file" || die "failed to inspect tar archive entries"
  [ -s "$list_file" ] || die "tar archive is empty"

  while IFS= read -r member; do
    [ -n "$member" ] || continue
    if printf '%s' "$member" | LC_ALL=C grep -q '[[:cntrl:]]'; then
      die "unsafe control character in archive entry"
    fi
    case "$member" in
      /* | '..' | '../'* | *'/../'* | *'/..')
        die "unsafe archive entry (tar-slip blocked): $member"
        ;;
    esac
  done <"$list_file"
}

verify_extracted_tree_safe() {
  root="$1"
  links_file="$2"
  # Reject special device files or FIFOs
  if [ -n "$(find "$root" \( -type b -o -type c -o -type p \) -print 2>/dev/null)" ]; then
    die "archive contains special device or FIFO entries; aborting"
  fi
  # Reject escaping symlinks (absolute targets or .. traversal)
  find "$root" -type l -print >"$links_file" || die "failed to scan extracted symlinks"
  while IFS= read -r link_path; do
    [ -n "$link_path" ] || continue
    target="$(readlink "$link_path" || true)"
    case "$target" in
      '' | /* | '..' | '../'* | *'/../'* | *'/..')
        die "unsafe symlink target in archive: ${link_path} -> ${target}"
        ;;
    esac
  done <"$links_file"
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
  if [ -n "$PINNED_SHA256" ]; then
    printf '  checksum:     pinned %s\n' "$PINNED_SHA256"
  else
    printf '  checksums:    %s\n' "$SUMS_URL"
  fi
  printf '  install dir:  %s/versions/%s\n' "$PREFIX" "$VERSION"
  printf '  active link:  %s/current\n' "$PREFIX"
  printf '  bin symlink:  %s/sandrune -> %s/current/bin/sandrune\n' "$BIN_DIR" "$PREFIX"
  printf '  verification: mandatory SHA-256 + pre-extract tar-slip guard (fail-closed)\n'
  printf '  privileges:   user-local only (zero sudo, protected system paths blocked)\n'
  exit 0
fi

command -v tar >/dev/null 2>&1 || die "tar is required"

TMPDIR_WORK="$(mktemp -d)"
STAGE_DIR=""
cleanup() {
  if [ -n "$STAGE_DIR" ] && [ -e "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
  rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT INT TERM

ARCHIVE_PATH="${TMPDIR_WORK}/${ASSET}"
SUMS_PATH="${TMPDIR_WORK}/SHA256SUMS"
LIST_PATH="${TMPDIR_WORK}/tar.list"
LINKS_PATH="${TMPDIR_WORK}/links.list"
EXTRACT_DIR="${TMPDIR_WORK}/extract"

printf 'Downloading %s ...\n' "$ARCHIVE_URL"
fetch_file "$ARCHIVE_URL" "$ARCHIVE_PATH" \
  || die "failed to download ${ARCHIVE_URL} (prebuilt release may not exist for ${PLATFORM}; build from source or try brew/yay)"

if [ -n "$PINNED_SHA256" ]; then
  EXPECTED_HASH="$PINNED_SHA256"
else
  printf 'Downloading %s ...\n' "$SUMS_URL"
  fetch_file "$SUMS_URL" "$SUMS_PATH" \
    || die "failed to download SHA256SUMS from ${SUMS_URL}; refusing unverified install"

  MATCH_LINES="$(awk -v target="$ASSET" '
    /^[[:space:]]*$/ { next }
    /^[[:space:]]*#/ { next }
    {
      digest = tolower($1)
      name = $2
      sub(/^\*/, "", name)
      sub(/^\.\//, "", name)
      if (name == target) {
        print digest
      }
    }
  ' "$SUMS_PATH")"

  MATCH_COUNT="$(printf '%s\n' "$MATCH_LINES" | awk 'NF { c++ } END { print c + 0 }')"
  [ "$MATCH_COUNT" -eq 1 ] || die "expected exactly 1 SHA256SUMS entry for ${ASSET}, found ${MATCH_COUNT}; refusing unverified install"
  EXPECTED_HASH="$(printf '%s\n' "$MATCH_LINES" | head -n 1)"
  validate_sha256 "$EXPECTED_HASH"
fi

ACTUAL_HASH="$(sha256_file "$ARCHIVE_PATH" | tr '[:upper:]' '[:lower:]')"
if [ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]; then
  die "SHA-256 mismatch for ${ASSET} (expected ${EXPECTED_HASH}, got ${ACTUAL_HASH})"
fi
printf 'Verified SHA-256: %s\n' "$ACTUAL_HASH"

verify_tar_entries_safe "$ARCHIVE_PATH" "$LIST_PATH"

mkdir -p "$EXTRACT_DIR" "${PREFIX}/versions" "$BIN_DIR"
tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR"
verify_extracted_tree_safe "$EXTRACT_DIR" "$LINKS_PATH"

# Handle archive with either a single top-level directory or flat bin/ layout
entry_count=0
single_dir=""
for entry in "$EXTRACT_DIR"/* "$EXTRACT_DIR"/.[!.]* "$EXTRACT_DIR"/..?*; do
  [ -e "$entry" ] || [ -L "$entry" ] || continue
  entry_count=$((entry_count + 1))
  if [ "$entry_count" -eq 1 ] && [ -d "$entry" ] && [ ! -L "$entry" ]; then
    single_dir="$entry"
  else
    single_dir=""
  fi
done

[ "$entry_count" -gt 0 ] || die "archive extracted no files"
if [ "$entry_count" -eq 1 ] && [ -n "$single_dir" ]; then
  PAYLOAD_ROOT="$single_dir"
else
  PAYLOAD_ROOT="$EXTRACT_DIR"
fi

# Verify payload contains at least one expected SandRunes binary before touching DEST
found_bin=0
for cmd in sandrune sandrunes sandrune-tui sandrunes-tui llama-cli llama-bench llama-server; do
  if [ -f "${PAYLOAD_ROOT}/bin/${cmd}" ] || [ -f "${PAYLOAD_ROOT}/${cmd}" ]; then
    found_bin=1
    break
  fi
done
[ "$found_bin" -eq 1 ] || die "archive does not contain expected SandRunes binaries; aborting before modifying ${PREFIX}"

# Atomic stage and swap into ${PREFIX}/versions/${VERSION}
DEST="${PREFIX}/versions/${VERSION}"
STAGE_DIR="${PREFIX}/versions/.stage-${VERSION}.$$"
BACKUP_DIR="${PREFIX}/versions/.backup-${VERSION}.$$"

rm -rf "$STAGE_DIR" "$BACKUP_DIR"
mv "$PAYLOAD_ROOT" "$STAGE_DIR"

if [ -e "$DEST" ]; then
  mv "$DEST" "$BACKUP_DIR"
fi
if mv "$STAGE_DIR" "$DEST"; then
  STAGE_DIR=""
  rm -rf "$BACKUP_DIR"
else
  if [ -e "$BACKUP_DIR" ] && [ ! -e "$DEST" ]; then
    mv "$BACKUP_DIR" "$DEST" || true
  fi
  die "failed to move staged release into ${DEST}"
fi

ln -sfn "$DEST" "${PREFIX}/current"

linked_count=0
for cmd in sandrune sandrunes sandrune-tui sandrunes-tui llama-cli llama-bench llama-server; do
  if [ -x "${PREFIX}/current/bin/${cmd}" ]; then
    ln -sfn "${PREFIX}/current/bin/${cmd}" "${BIN_DIR}/${cmd}"
    linked_count=$((linked_count + 1))
  elif [ -x "${PREFIX}/current/${cmd}" ]; then
    ln -sfn "${PREFIX}/current/${cmd}" "${BIN_DIR}/${cmd}"
    linked_count=$((linked_count + 1))
  fi
done
[ "$linked_count" -gt 0 ] || die "no executable binaries found in ${DEST}"

printf 'Installed SandRunes %s to %s\n' "$VERSION" "$DEST"
printf 'Symlinked %s binaries into %s\n' "$linked_count" "$BIN_DIR"

case ":${PATH:-}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    printf '\nAdd %s to your PATH:\n' "$BIN_DIR"
    printf '  export PATH="%s:%s"\n' "$BIN_DIR" "\$PATH"
    ;;
esac

printf '\nVerify your GPU with:\n  sandrune doctor\n'
