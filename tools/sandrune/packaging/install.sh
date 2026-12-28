#!/bin/sh
# SandRunes installer (macOS & Linux / Asahi Linux).
# Pure POSIX sh. Auto-detects Metal, CUDA, ROCm, Vulkan, or portable CPU.
# Installs into ~/.local/opt/sandrunes and symlinks ~/.local/bin/sandrunes.
# Zero sudo required. Never modifies system directories. Verifies SHA-256 fail-closed.
set -eu
umask 022

REPO="${SANDRUNES_REPO:-KyaniteLabs/SandRunes}"
VERSION="${SANDRUNES_VERSION:-latest}"
BACKEND="${SANDRUNES_BACKEND:-auto}"
PREFIX="${SANDRUNES_PREFIX:-${SANDRUNE_INSTALL_PREFIX:-${HOME:-}/.local/opt/sandrunes}}"
BIN_DIR="${SANDRUNES_BIN_DIR_INSTALL:-${SANDRUNE_BIN_DIR_INSTALL:-${HOME:-}/.local/bin}}"
PINNED_SHA256="${SANDRUNES_INSTALL_SHA256:-${SANDRUNE_INSTALL_SHA256:-}}"
SYSROOT="${SANDRUNES_SYSROOT:-}"
DRY_RUN=0

usage() {
  cat <<'EOF'
SandRunes Installer

Usage:
  install.sh [--version <tag>] [--backend <auto|cuda|rocm|vulkan|metal|cpu>]
             [--prefix <dir>] [--bin-dir <dir>] [--sha256 <hex>] [--dry-run] [--help]

Options:
  --version <tag>   Release tag to install (default: latest), e.g. v0.10.3
  --backend <name>  Force backend: auto, cuda, rocm, vulkan, metal, cpu (default: auto)
  --prefix <dir>    Absolute user-local install dir (default: ~/.local/opt/sandrunes)
  --bin-dir <dir>   Absolute user-local symlink dir (default: ~/.local/bin)
  --sha256 <hex>    Optional pinned 64-hex SHA-256 digest (overrides checksum lookup)
  --dry-run         Print planned target, URL, checksum source, and install paths only
  --help            Show this help message
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

validate_repo() {
  printf '%s\n' "$1" | LC_ALL=C grep -Eq '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$' \
    || die "invalid repository slug: $1"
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

validate_backend() {
  case "$1" in
    auto|cuda|rocm|vulkan|metal|cpu) return 0 ;;
    *) die "invalid backend: $1 (expected auto, cuda, rocm, vulkan, metal, or cpu)" ;;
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

  if printf '%s' "$raw" | LC_ALL=C grep -q '[[:cntrl:]]'; then
    die "control character in ${label} path"
  fi

  case "$raw" in
    /*) ;;
    *) die "${label} must be an absolute path: $raw" ;;
  esac

  case "$raw" in
    '..' | '../'* | *'/../'* | *'/..')
      die "path traversal not allowed in ${label}: $raw"
      ;;
  esac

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
    --backend)
      [ "$#" -ge 2 ] || die "--backend requires an argument"
      BACKEND="$2"
      shift 2
      ;;
    --backend=*)
      BACKEND="${1#*=}"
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

validate_repo "$REPO"
validate_version "$VERSION"
validate_backend "$BACKEND"
validate_path "$PREFIX" "--prefix"
validate_path "$BIN_DIR" "--bin-dir"
if [ -n "$PINNED_SHA256" ]; then
  validate_sha256 "$PINNED_SHA256"
  PINNED_SHA256="$(printf '%s' "$PINNED_SHA256" | tr '[:upper:]' '[:lower:]')"
fi

has_cuda() {
  command -v nvidia-smi >/dev/null 2>&1 || [ -e "${SYSROOT}/dev/nvidiactl" ]
}

has_rocm() {
  if [ -e "${SYSROOT}/dev/kfd" ]; then
    if command -v rocminfo >/dev/null 2>&1 || command -v hipconfig >/dev/null 2>&1 || [ -d "${SYSROOT}/opt/rocm" ]; then
      return 0
    fi
  fi
  if command -v rocminfo >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

has_vulkan() {
  v_arch="$1"
  if command -v vulkaninfo >/dev/null 2>&1; then
    return 0
  fi
  if [ -z "$SYSROOT" ] && command -v ldconfig >/dev/null 2>&1; then
    if ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1'; then
      return 0
    fi
  fi
  for cand in \
    "${SYSROOT}/usr/lib/libvulkan.so.1" \
    "${SYSROOT}/usr/lib64/libvulkan.so.1"; do
    if [ -e "$cand" ]; then
      return 0
    fi
  done
  if [ "$v_arch" = "x86_64" ] && [ -e "${SYSROOT}/usr/lib/x86_64-linux-gnu/libvulkan.so.1" ]; then
    return 0
  fi
  if [ "$v_arch" = "arm64" ] && [ -e "${SYSROOT}/usr/lib/aarch64-linux-gnu/libvulkan.so.1" ]; then
    return 0
  fi
  return 1
}

detect_target() {
  os_raw="$(uname -s)"
  arch_raw="$(uname -m)"

  case "$os_raw" in
    Darwin) os="darwin" ;;
    Linux)  os="linux" ;;
    *) die "unsupported OS: $os_raw (use install.ps1 on Windows or build from source)" ;;
  esac

  case "$arch_raw" in
    x86_64|amd64)   arch="x86_64" ;;
    aarch64|arm64)  arch="arm64" ;;
    *) die "unsupported architecture: $arch_raw (build from source with CMake)" ;;
  esac

  case "${os}:${arch}:${BACKEND}" in
    darwin:arm64:auto|darwin:arm64:metal)
      printf 'macos-arm64-metal'
      ;;
    darwin:arm64:*)
      die "backend '${BACKEND}' is not packaged for macOS arm64 (use 'metal' or brew install kyanitelabs/tap/sandrunes)"
      ;;
    darwin:x86_64:*)
      die "Intel macOS prebuilt archives are not published; build from source with CMake"
      ;;
    linux:x86_64:cuda)
      printf 'linux-x86_64-cuda'
      ;;
    linux:x86_64:rocm)
      printf 'linux-x86_64-rocm'
      ;;
    linux:x86_64:vulkan)
      printf 'linux-x86_64-vulkan'
      ;;
    linux:x86_64:cpu)
      printf 'linux-x86_64-cpu'
      ;;
    linux:x86_64:auto)
      if has_cuda; then
        printf 'linux-x86_64-cuda'
      elif has_rocm; then
        printf 'linux-x86_64-rocm'
      elif has_vulkan "$arch"; then
        printf 'linux-x86_64-vulkan'
      else
        printf 'linux-x86_64-cpu'
      fi
      ;;
    linux:arm64:vulkan)
      printf 'linux-arm64-vulkan'
      ;;
    linux:arm64:cpu)
      printf 'linux-arm64-cpu'
      ;;
    linux:arm64:auto)
      if has_vulkan "$arch"; then
        printf 'linux-arm64-vulkan'
      else
        printf 'linux-arm64-cpu'
      fi
      ;;
    linux:arm64:*)
      die "backend '${BACKEND}' is not packaged for Linux arm64 (use 'vulkan' or 'cpu')"
      ;;
    *)
      die "unsupported target combination: ${os}/${arch}/${BACKEND}"
      ;;
  esac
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
      --max-redirs 5 --connect-timeout 15 --max-time 600 \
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

lookup_checksum() {
  sums_file="$1"
  archive_name="$2"
  awk -v want="$archive_name" '
    {
      fname = $2
      sub(/^\*/, "", fname)
      sub(/^\.\//, "", fname)
      if (fname == want) { print tolower($1); exit }
    }
  ' "$sums_file"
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
  if [ -n "$(find "$root" \( -type b -o -type c -o -type p \) -print 2>/dev/null)" ]; then
    die "archive contains special device or FIFO entries; aborting"
  fi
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

TARGET="$(detect_target)"

if [ "$VERSION" = "latest" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    TAG="<latest-release-tag>"
  else
    TAG="$(resolve_latest_tag)"
  fi
else
  TAG="$VERSION"
fi

ARCHIVE="sandrunes-${TAG}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
SUMS_URL="${BASE_URL}/SHA256SUMS.txt"
SIDE_SHA_URL="${BASE_URL}/${ARCHIVE}.sha256"

if [ "$DRY_RUN" -eq 1 ]; then
  printf 'SandRunes dry-run plan\n'
  printf '  target:       %s\n' "$TARGET"
  printf '  backend:      %s\n' "$BACKEND"
  printf '  version:      %s\n' "$TAG"
  printf '  archive:      %s\n' "$ARCHIVE_URL"
  if [ -n "$PINNED_SHA256" ]; then
    printf '  checksum:     pinned %s\n' "$PINNED_SHA256"
  else
    printf '  checksums:    %s (fallback: %s)\n' "$SUMS_URL" "$SIDE_SHA_URL"
  fi
  printf '  install dir:  %s/versions/%s\n' "$PREFIX" "$TAG"
  printf '  active link:  %s/current\n' "$PREFIX"
  printf '  bin links:    %s/sandrunes, %s/sandrune, %s/sandrunes-tui, %s/sandrune-tui\n' \
    "$BIN_DIR" "$BIN_DIR" "$BIN_DIR" "$BIN_DIR"
  exit 0
fi

command -v tar >/dev/null 2>&1 || die "required tool not found: tar"
command -v python3 >/dev/null 2>&1 || die "required tool not found: python3 (on macOS, prefer: brew install kyanitelabs/tap/sandrunes)"

if [ "$TARGET" = "macos-arm64-metal" ]; then
  if [ ! -e /opt/homebrew/opt/openssl@4/lib/libssl.4.dylib ]; then
    die "macOS Metal archive links Homebrew openssl@4; install with: brew install kyanitelabs/tap/sandrunes"
  fi
fi

TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT INT TERM

ARCHIVE_PATH="${TMPDIR_WORK}/${ARCHIVE}"
SUMS_PATH="${TMPDIR_WORK}/SHA256SUMS.txt"
SIDE_SHA_PATH="${TMPDIR_WORK}/${ARCHIVE}.sha256"
LIST_PATH="${TMPDIR_WORK}/tar-list.txt"
LINKS_PATH="${TMPDIR_WORK}/symlinks.txt"
EXTRACT_DIR="${TMPDIR_WORK}/extracted"

printf 'Downloading SandRunes %s (%s)...\n' "$TAG" "$TARGET"
fetch_file "$ARCHIVE_URL" "$ARCHIVE_PATH"

if [ -n "$PINNED_SHA256" ]; then
  EXPECTED_SHA="$PINNED_SHA256"
elif fetch_file "$SUMS_URL" "$SUMS_PATH" 2>/dev/null; then
  EXPECTED_SHA="$(lookup_checksum "$SUMS_PATH" "$ARCHIVE")"
else
  EXPECTED_SHA=""
fi

if [ -z "$EXPECTED_SHA" ]; then
  fetch_file "$SIDE_SHA_URL" "$SIDE_SHA_PATH" || die "failed to fetch checksum for ${ARCHIVE}"
  EXPECTED_SHA="$(awk '{print tolower($1); exit}' "$SIDE_SHA_PATH")"
fi

validate_sha256 "$EXPECTED_SHA"
ACTUAL_SHA="$(sha256_file "$ARCHIVE_PATH" | tr '[:upper:]' '[:lower:]')"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  die "SHA-256 mismatch for ${ARCHIVE}: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}"
fi
printf 'Verified SHA-256: %s\n' "$ACTUAL_SHA"

verify_tar_entries_safe "$ARCHIVE_PATH" "$LIST_PATH"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$ARCHIVE_PATH" -C "$EXTRACT_DIR"
verify_extracted_tree_safe "$EXTRACT_DIR" "$LINKS_PATH"

STAGE="${EXTRACT_DIR}/sandrunes-${TAG}-${TARGET}"
if [ ! -x "${STAGE}/bin/llama-server" ] || [ ! -f "${STAGE}/tools/sandrune/sandrune" ]; then
  die "extracted archive is missing required SandRunes binaries"
fi

# Smoke-test staged binary before touching any existing installation.
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
  LD_LIBRARY_PATH="${STAGE}/bin:${LD_LIBRARY_PATH}" "${STAGE}/bin/llama-cli" --version >/dev/null
else
  LD_LIBRARY_PATH="${STAGE}/bin" "${STAGE}/bin/llama-cli" --version >/dev/null
fi

VERSIONS_ROOT="${PREFIX}/versions"
DEST="${VERSIONS_ROOT}/${TAG}"
NEXT_DIR="${VERSIONS_ROOT}/.next.$$"
PREV_DIR="${VERSIONS_ROOT}/.prev.$$"
CURRENT_LINK="${PREFIX}/current"
NEXT_LINK="${PREFIX}/.current.$$"

mkdir -p "$VERSIONS_ROOT" "$BIN_DIR"
rm -rf "$NEXT_DIR" "$PREV_DIR" "$NEXT_LINK"
mv "$STAGE" "$NEXT_DIR"

if [ -d "$DEST" ]; then
  mv "$DEST" "$PREV_DIR"
fi
if ! mv "$NEXT_DIR" "$DEST"; then
  if [ -d "$PREV_DIR" ]; then
    mv "$PREV_DIR" "$DEST" || true
  fi
  die "atomic install swap failed; previous installation restored"
fi
rm -rf "$PREV_DIR"

ln -s "$DEST" "$NEXT_LINK"
# Rename the symlink itself, never move it into its directory target.
if command -v python3 >/dev/null 2>&1; then
  python3 -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "$NEXT_LINK" "$CURRENT_LINK"
else
  ln -sfn "$DEST" "$CURRENT_LINK"
  rm -f "$NEXT_LINK"
fi

cat > "${BIN_DIR}/sandrunes" <<EOF
#!/bin/sh
export SANDRUNES_BIN_DIR="${CURRENT_LINK}/bin"
if [ -x "${CURRENT_LINK}/bin/sandrunes-fast" ]; then
  exec "${CURRENT_LINK}/bin/sandrunes-fast" "\$@"
fi
exec python3 "${CURRENT_LINK}/tools/sandrune/sandrune" "\$@"
EOF
chmod 0755 "${BIN_DIR}/sandrunes"
ln -sf "sandrunes" "${BIN_DIR}/sandrune"

cat > "${BIN_DIR}/sandrunes-tui" <<EOF
#!/bin/sh
export SANDRUNES_BIN_DIR="${CURRENT_LINK}/bin"
exec python3 "${CURRENT_LINK}/tools/sandrune/sandrune-tui" "\$@"
EOF
chmod 0755 "${BIN_DIR}/sandrunes-tui"
ln -sf "sandrunes-tui" "${BIN_DIR}/sandrune-tui"

printf '\nInstalled SandRunes %s (%s) to %s\n' "$TAG" "$TARGET" "$DEST"
# shellcheck disable=SC2016
case ":${PATH:-}:" in
  *":${BIN_DIR}:"*) ;;
  *) printf 'Add to PATH: export PATH="%s:$PATH"\n' "$BIN_DIR" ;;
esac
printf '\nNext steps:\n'
printf '  1. sandrunes doctor           # check GPU, driver, and memory\n'
printf '  2. sandrunes discover         # reuse Ollama / LM Studio / HF GGUFs\n'
printf '  3. sandrunes run qwen3:4b     # auto-sized chat\n'
printf '  4. sandrunes ui serve --open  # open local Web GUI\n'
