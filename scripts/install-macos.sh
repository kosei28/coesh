#!/usr/bin/env bash
set -euo pipefail

APP_NAME="coesh"
BUNDLE_ID="com.kosei28.coesh"
SIGN_IDENTITY="${COESH_SIGN_IDENTITY:-coesh Dev}"
INSTALL_DIR="${COESH_INSTALL_DIR:-/Applications}"
SKIP_BUILD=0
OPEN_AFTER_INSTALL=1

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Build, sign with a persistent local certificate, and install ${APP_NAME}.app so
macOS TCC permissions (Accessibility, Input Monitoring, Microphone) persist across reinstalls.

Options:
  --identity <name>     Code signing certificate common name (default: "${SIGN_IDENTITY}")
  --install-dir <dir>   Destination directory (default: "${INSTALL_DIR}")
  --skip-build          Skip 'pnpm tauri build' and re-sign/install the existing bundle
  --no-open             Do not launch ${APP_NAME}.app after installing
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --identity)
      SIGN_IDENTITY="$2"
      shift 2
      ;;
    --install-dir)
      INSTALL_DIR="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --no-open)
      OPEN_AFTER_INSTALL=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILT_APP="${ROOT_DIR}/src-tauri/target/release/bundle/macos/${APP_NAME}.app"
INSTALL_APP="${INSTALL_DIR}/${APP_NAME}.app"
LOGIN_KEYCHAIN="${HOME}/Library/Keychains/login.keychain-db"

find_identity_hash() {
  local name="$1"
  security find-identity -v -p codesigning 2>/dev/null \
    | awk -v target="\"${name}\"" 'index($0, target) { print $2; exit }'
}

ensure_signing_identity() {
  local hash
  hash="$(find_identity_hash "$SIGN_IDENTITY")"
  if [[ -n "$hash" ]]; then
    echo "==> Using code signing identity: ${SIGN_IDENTITY} (${hash})" >&2
    printf '%s\n' "$hash"
    return 0
  fi

  echo "==> Code signing identity '${SIGN_IDENTITY}' not found. Creating a local self-signed certificate..." >&2
  CERT_TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$CERT_TMP_DIR"' EXIT

  cat > "${CERT_TMP_DIR}/cert.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = codesign_ext
prompt = no

[dn]
CN = ${SIGN_IDENTITY}

[codesign_ext]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
EOF

  local p12_pass="coesh-local-import"
  /usr/bin/openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "${CERT_TMP_DIR}/key.pem" \
    -out "${CERT_TMP_DIR}/cert.pem" \
    -days 3650 \
    -config "${CERT_TMP_DIR}/cert.cnf" >/dev/null 2>&1

  /usr/bin/openssl pkcs12 -export \
    -inkey "${CERT_TMP_DIR}/key.pem" \
    -in "${CERT_TMP_DIR}/cert.pem" \
    -out "${CERT_TMP_DIR}/cert.p12" \
    -passout "pass:${p12_pass}" >/dev/null 2>&1

  security import "${CERT_TMP_DIR}/cert.p12" \
    -k "$LOGIN_KEYCHAIN" \
    -P "$p12_pass" \
    -T /usr/bin/codesign \
    -T /usr/bin/security >/dev/null

  echo "==> Trusting '${SIGN_IDENTITY}' for Code Signing in login keychain (macOS auth prompt may appear)..." >&2
  security add-trusted-cert -r trustRoot -p codeSign -k "$LOGIN_KEYCHAIN" "${CERT_TMP_DIR}/cert.pem"

  hash="$(find_identity_hash "$SIGN_IDENTITY")"
  if [[ -z "$hash" ]]; then
    echo "Error: '${SIGN_IDENTITY}' is still not recognized as a valid code signing identity." >&2
    echo "Check Keychain Access -> login -> '${SIGN_IDENTITY}' -> Trust -> Code Signing = Always Trust." >&2
    exit 1
  fi
  echo "==> Created and trusted code signing identity: ${SIGN_IDENTITY} (${hash})" >&2
  printf '%s\n' "$hash"
}

SIGN_HASH="$(ensure_signing_identity)"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "==> Building ${APP_NAME}.app (release)..."
  (cd "$ROOT_DIR" && pnpm tauri build --bundles app)
fi

if [[ ! -d "$BUILT_APP" ]]; then
  echo "Error: Built app not found at ${BUILT_APP}" >&2
  exit 1
fi

echo "==> Signing ${BUILT_APP} with ${SIGN_IDENTITY}..."
codesign --force --deep --sign "$SIGN_HASH" --identifier "$BUNDLE_ID" --timestamp=none "$BUILT_APP"
codesign --verify --deep --strict "$BUILT_APP"

REQ_OUT="$(codesign -dr - "$BUILT_APP" 2>&1)"
echo "    ${REQ_OUT}"
if [[ "$REQ_OUT" == *"cdhash"* ]]; then
  echo "Error: Designated requirement contains cdhash; TCC permissions would reset on reinstall." >&2
  exit 1
fi

if pgrep -x "$APP_NAME" >/dev/null 2>&1; then
  echo "==> Stopping running ${APP_NAME}..."
  osascript -e "tell application id \"${BUNDLE_ID}\" to quit" >/dev/null 2>&1 || true
  for _ in {1..20}; do
    pgrep -x "$APP_NAME" >/dev/null 2>&1 || break
    sleep 0.1
  done
  if pgrep -x "$APP_NAME" >/dev/null 2>&1; then
    pkill -x "$APP_NAME" || true
    sleep 0.2
  fi
fi

echo "==> Installing to ${INSTALL_APP}..."
STAGE_APP="${INSTALL_DIR}/.${APP_NAME}.app.staging.$$"
trap 'rm -rf "$STAGE_APP"' EXIT
rm -rf "$STAGE_APP"
ditto "$BUILT_APP" "$STAGE_APP"
rm -rf "$INSTALL_APP"
mv "$STAGE_APP" "$INSTALL_APP"
xattr -dr com.apple.quarantine "$INSTALL_APP" 2>/dev/null || true
codesign --verify --deep --strict "$INSTALL_APP"

echo "==> Installed ${INSTALL_APP} successfully."

if [[ "$OPEN_AFTER_INSTALL" -eq 1 ]]; then
  echo "==> Launching ${INSTALL_APP}..."
  open "$INSTALL_APP"
fi
