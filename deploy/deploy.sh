#!/usr/bin/env bash
set -euo pipefail

APP_NAME="${APP_NAME:-colab-model-studio}"
SERVICE_NAME="${SERVICE_NAME:-colab-model-studio.service}"
BASE_DIR="${BASE_DIR:-/opt/colab-model-studio}"
RELEASES_DIR="${BASE_DIR}/releases"
CURRENT_LINK="${BASE_DIR}/current"
ENV_FILE="${ENV_FILE:-/etc/colab-model-studio/env}"
DB_PATH="${DB_PATH:-/var/lib/colab-model-studio/studio.db}"
BACKUP_DIR="${BACKUP_DIR:-/var/lib/colab-model-studio/backups}"
PORT="${PORT:-39180}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${PORT}/healthz}"
KEEP_RELEASES=5
MIN_FREE_KB=$((5 * 1024 * 1024))

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SKIP_FRONTEND=false

usage() {
  cat <<'EOF'
Usage: deploy.sh [--source <dir>] [--skip-frontend] [-h|--help]

Options:
  --source <dir>     Source repository directory (default: repo root)
  --skip-frontend    Skip rebuilding frontend assets (reuse existing backend/static/ if present)
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source)
      [[ $# -ge 2 ]] || { echo "ERROR: --source requires an argument" >&2; exit 2; }
      SOURCE_DIR="$(cd "$2" && pwd)"
      shift 2
      ;;
    --skip-frontend)
      SKIP_FRONTEND=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

# --- Preflight checks ---
log "Running preflight checks..."

for cmd in uv systemctl ss curl tar; do
  command -v "$cmd" >/dev/null 2>&1 || die "Required command not found: $cmd"
done
if ! command -v sqlite3 >/dev/null 2>&1 && ! command -v python3 >/dev/null 2>&1; then
  die "Neither sqlite3 nor python3 found for database backup"
fi

[[ -d "$SOURCE_DIR" ]] || die "Source directory does not exist: $SOURCE_DIR"

# Verify /etc/colab-model-studio/env exists and has 0600 permissions
[[ -f "$ENV_FILE" ]] || die "Environment file missing: $ENV_FILE"
ENV_PERMS="$(stat -c '%a' "$ENV_FILE")"
[[ "$ENV_PERMS" == "600" || "$ENV_PERMS" == "0600" ]] || \
  die "Environment file $ENV_FILE must have 0600 permissions (found: $ENV_PERMS)"

# Verify free disk space on /opt (or /) > 5GB
DISK_TARGET="$BASE_DIR"
while [[ ! -d "$DISK_TARGET" && "$DISK_TARGET" != "/" ]]; do
  DISK_TARGET="$(dirname "$DISK_TARGET")"
done
AVAIL_KB="$(df -Pk "$DISK_TARGET" | awk 'NR==2 {print $4}')"
[[ -n "$AVAIL_KB" ]] || die "Unable to determine free disk space for $DISK_TARGET"
if (( AVAIL_KB <= MIN_FREE_KB )); then
  die "Insufficient free disk space on $DISK_TARGET: ${AVAIL_KB}KB available, require > ${MIN_FREE_KB}KB (5GB)"
fi

# Verify port 39180 is free OR owned by colab-model-studio.service
PORT_LISTENERS="$(ss -tlnp "sport = :${PORT}" 2>/dev/null | tail -n +2 || true)"
if [[ -n "$PORT_LISTENERS" ]]; then
  MAIN_PID="$(systemctl show -p MainPID --value "$SERVICE_NAME" 2>/dev/null || echo 0)"
  if [[ -z "$MAIN_PID" || "$MAIN_PID" -eq 0 ]]; then
    die "Port ${PORT} is already in use, and ${SERVICE_NAME} has no active MainPID"
  fi
  if ! grep -qE "pid=${MAIN_PID}([,)]|\b)" <<<"$PORT_LISTENERS"; then
    die "Port ${PORT} is held by another process (expected ${SERVICE_NAME} MainPID=${MAIN_PID}): ${PORT_LISTENERS}"
  fi
  log "Port ${PORT} is currently owned by ${SERVICE_NAME} (PID ${MAIN_PID})"
else
  log "Port ${PORT} is free"
fi

# --- Frontend build (default unless --skip-frontend) ---
if [[ "$SKIP_FRONTEND" == false ]]; then
  if command -v npm >/dev/null 2>&1 && [[ -d "${SOURCE_DIR}/frontend" ]]; then
    log "Building frontend in ${SOURCE_DIR}/frontend..."
    (
      cd "${SOURCE_DIR}/frontend"
      if [[ -f package-lock.json ]]; then
        npm ci
      else
        npm install
      fi
      npm run build
    )
  else
    log "Skipping frontend build (npm or frontend/ directory unavailable)"
  fi
else
  log "Skipping frontend build (--skip-frontend specified)"
fi

# --- Prepare release directory & timestamp ---
UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -e "${RELEASES_DIR}/${UTC_TS}" ]]; then
  sleep 1
  UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
fi
NEW_RELEASE="${RELEASES_DIR}/${UTC_TS}"

mkdir -p "$RELEASES_DIR" "$NEW_RELEASE"

# --- Back up SQLite WAL database safely ---
if [[ -f "$DB_PATH" ]]; then
  mkdir -p "$BACKUP_DIR"
  DB_BACKUP_FILE="${BACKUP_DIR}/studio-${UTC_TS}.db"
  log "Backing up SQLite database ${DB_PATH} -> ${DB_BACKUP_FILE}"
  if command -v sqlite3 >/dev/null 2>&1; then
    sqlite3 "$DB_PATH" ".backup '${DB_BACKUP_FILE}'"
  else
    python3 -c "import sqlite3, sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()" "$DB_PATH" "$DB_BACKUP_FILE"
  fi
  if [[ "$(id -u)" -eq 0 ]] && id -u colabstudio >/dev/null 2>&1; then
    chown colabstudio:colabstudio "$BACKUP_DIR" "$DB_BACKUP_FILE"
  fi
fi

# --- Copy release tree ---
log "Copying release tree from ${SOURCE_DIR} to ${NEW_RELEASE}..."
tar -C "$SOURCE_DIR" \
  --exclude='.git' \
  --exclude='.tmp' \
  --exclude='node_modules' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  -cf - . | tar -C "$NEW_RELEASE" -xf -

# --- Sync Python environment ---
log "Running uv sync --frozen --no-dev --extra linux-runtime..."
export UV_PYTHON_INSTALL_DIR="${BASE_DIR}/uv-python"
mkdir -p "$UV_PYTHON_INSTALL_DIR"
(
  cd "$NEW_RELEASE"
  uv sync --frozen --no-dev --extra linux-runtime
)
chmod -R a+rX "$UV_PYTHON_INSTALL_DIR"

if [[ "$(id -u)" -eq 0 ]] && id -u colabstudio >/dev/null 2>&1; then
  chown -R colabstudio:colabstudio "$NEW_RELEASE" "$UV_PYTHON_INSTALL_DIR"
fi

# --- Save previous symlink target and swap atomically ---
PREV_RELEASE=""
if [[ -L "$CURRENT_LINK" ]]; then
  PREV_RELEASE="$(readlink -f "$CURRENT_LINK" || true)"
fi

log "Swapping ${CURRENT_LINK} -> ${NEW_RELEASE}"
ln -sfn "$NEW_RELEASE" "$CURRENT_LINK"
if [[ "$(id -u)" -eq 0 ]] && id -u colabstudio >/dev/null 2>&1; then
  chown -h colabstudio:colabstudio "$CURRENT_LINK"
fi

# --- Restart service & healthcheck ---
log "Restarting ${SERVICE_NAME}..."
systemctl restart "$SERVICE_NAME"

HEALTHY=false
for _ in $(seq 1 15); do
  if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    HEALTHY=true
    break
  fi
  sleep 1
done

if [[ "$HEALTHY" != true ]]; then
  echo "ERROR: Healthcheck failed at ${HEALTH_URL} after 15s" >&2
  if [[ -n "$PREV_RELEASE" && -d "$PREV_RELEASE" ]]; then
    echo "Rolling back ${CURRENT_LINK} -> ${PREV_RELEASE}" >&2
    ln -sfn "$PREV_RELEASE" "$CURRENT_LINK"
    if [[ "$(id -u)" -eq 0 ]] && id -u colabstudio >/dev/null 2>&1; then
      chown -h colabstudio:colabstudio "$CURRENT_LINK"
    fi
    systemctl restart "$SERVICE_NAME" || true
  fi
  exit 1
fi

log "Healthcheck passed at ${HEALTH_URL}"

# --- Prune old releases (keep last 5) ---
mapfile -t ALL_RELEASES < <(find "$RELEASES_DIR" -mindepth 1 -maxdepth 1 -type d | sort -r)
if (( ${#ALL_RELEASES[@]} > KEEP_RELEASES )); then
  for old_rel in "${ALL_RELEASES[@]:KEEP_RELEASES}"; do
    if [[ "$old_rel" != "$NEW_RELEASE" ]]; then
      log "Pruning old release: ${old_rel}"
      rm -rf "$old_rel"
    fi
  done
fi

log "Deploy ${UTC_TS} completed successfully."
