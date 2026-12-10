#!/bin/sh
# One-line installer for lipsync (Apple Silicon macOS)
# Usage:
#   curl -fsSL https://tyrchen.github.io/lipsync-rs/install.sh | sh
# Optional env vars:
#   LIPSYNC_VERSION=v0.1.0        Install a specific release tag (default: latest)
#   LIPSYNC_INSTALL_DIR=~/.local/bin  Destination directory (default: ~/.local/bin)

set -eu

REPO="tyrchen/lipsync-rs"
INSTALL_DIR="${LIPSYNC_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
  echo "error: lipsync requires Apple Silicon macOS (Darwin arm64), detected ${OS} ${ARCH}." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "warning: ffmpeg not found in PATH (required for VideoToolbox encoding). Install with: brew install ffmpeg" >&2
fi

if [ -n "${LIPSYNC_VERSION:-}" ]; then
  TAG="$LIPSYNC_VERSION"
else
  TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [ -z "$TAG" ]; then
    echo "error: failed to resolve latest release tag from GitHub." >&2
    exit 1
  fi
fi

PKG="lipsync-${TAG}-aarch64-apple-darwin"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TAR_URL="${BASE_URL}/${PKG}.tar.gz"
SHA_URL="${BASE_URL}/${PKG}.tar.gz.sha256"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading lipsync ${TAG} (Apple Silicon, Developer ID signed)..."
curl -fL --progress-bar "$TAR_URL" -o "${TMP_DIR}/${PKG}.tar.gz"
curl -fsSL "$SHA_URL" -o "${TMP_DIR}/${PKG}.tar.gz.sha256"

echo "Verifying SHA-256 checksum..."
(cd "$TMP_DIR" && shasum -a 256 -c "${PKG}.tar.gz.sha256")

echo "Extracting to ${INSTALL_DIR}..."
mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${PKG}.tar.gz" -C "$TMP_DIR"

cp "${TMP_DIR}/${PKG}/lipsync" "${INSTALL_DIR}/lipsync"
cp "${TMP_DIR}/${PKG}/mlx.metallib" "${INSTALL_DIR}/mlx.metallib"
chmod +x "${INSTALL_DIR}/lipsync"

if command -v codesign >/dev/null 2>&1; then
  codesign --verify --deep --strict "${INSTALL_DIR}/lipsync" >/dev/null 2>&1 \
    && echo "Verified Apple Developer ID code signature." \
    || echo "note: signature verification skipped or unsigned build."
fi

echo ""
echo "Installed: $("${INSTALL_DIR}/lipsync" --version)"
echo "Location : ${INSTALL_DIR}/lipsync (with mlx.metallib)"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH if not already present:"
    echo "  # zsh / bash:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    echo "  # nushell:"
    echo "  \$env.PATH = (\$env.PATH | prepend \"${INSTALL_DIR}\")"
    ;;
esac

echo ""
echo "Get started with ONE command:"
echo "  lipsync"
echo "  (auto-downloads MuseTalk 1.5 FP16 on first run & opens Lipsync Studio at http://127.0.0.1:8787)"
