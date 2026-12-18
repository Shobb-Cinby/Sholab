#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="${SERVICE_NAME:-colab-model-studio.service}"
BASE_DIR="${BASE_DIR:-/opt/colab-model-studio}"
RELEASES_DIR="${BASE_DIR}/releases"
CURRENT_LINK="${BASE_DIR}/current"
DB_PATH="${DB_PATH:-/var/lib/colab-model-studio/studio.db}"
BACKUP_DIR="${BACKUP_DIR:-/var/lib/colab-model-studio/backups}"
PORT="${PORT:-39180}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${PORT}/healthz}"

TARGET_TS=""
RESTORE_DB=""

usage() {
  cat <<'EOF'
Usage: rollback.sh [--release <UTC_TS>] [--restore-db <backup_path|latest>] [-h|--help]

Options:
  --release <UTC_TS>                 Target release timestamp directory under /opt/colab-model-studio/releases
  --restore-db <backup_path|latest>  Stop service, back up current DB, and restore specified or latest backup
  -h, --help                         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --release)
      [[ $# -ge 2 ]] || { echo "ERROR: --release requires an argument" >&2; exit 2; }
      TARGET_TS="$2"
      shift 2
      ;;
    --restore-db)
      [[ $# -ge 2 ]] || { echo "ERROR: --restore-db requires an argument" >&2; exit 2; }
      RESTORE_DB="$2"
      shift 2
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

for cmd in systemctl sqlite3 curl; do
  command -v "$cmd" >/dev/null 2>&1 || die "Required command not found: $cmd"
done

CURRENT_TARGET=""
if [[ -L "$CURRENT_LINK" ]]; then
  CURRENT_TARGET="$(readlink -f "$CURRENT_LINK" || true)"
fi

if [[ -n "$TARGET_TS" ]]; then
  TARGET_RELEASE="${RELEASES_DIR}/${TARGET_TS}"
else
  TARGET_RELEASE=""
  while IFS= read -r candidate; do
    if [[ "$candidate" != "$CURRENT_TARGET" ]]; then
      TARGET_RELEASE="$candidate"
      break
    fi
  done < <(find "$RELEASES_DIR" -mindepth 1 -maxdepth 1 -type d | sort -r)
fi

[[ -n "$TARGET_RELEASE" && -d "$TARGET_RELEASE" ]] || \
  die "No valid rollback release found (checked: ${TARGET_RELEASE:-<auto>})"

if [[ -n "$RESTORE_DB" ]]; then
  if [[ "$RESTORE_DB" == "latest" ]]; then
    RESTORE_FILE="$(find "$BACKUP_DIR" -maxdepth 1 -type f -name 'studio-*.db' | sort -r | head -n 1 || true)"
    [[ -n "$RESTORE_FILE" ]] || die "No database backups found in ${BACKUP_DIR}"
  else
    RESTORE_FILE="$RESTORE_DB"
  fi
  [[ -f "$RESTORE_FILE" && -s "$RESTORE_FILE" ]] || die "Backup file missing or empty: $RESTORE_FILE"

  log "Stopping ${SERVICE_NAME} for database restore..."
  systemctl stop "$SERVICE_NAME"

  UTC_TS="$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$BACKUP_DIR" "$(dirname "$DB_PATH")"

  if [[ -f "$DB_PATH" ]]; then
    PRE_ROLLBACK_BACKUP="${BACKUP_DIR}/pre-rollback-${UTC_TS}.db"
    log "Backing up current database ${DB_PATH} -> ${PRE_ROLLBACK_BACKUP}"
    sqlite3 "$DB_PATH" ".backup '${PRE_ROLLBACK_BACKUP}'"
  fi

  log "Restoring database from ${RESTORE_FILE} -> ${DB_PATH}"
  TMP_RESTORE="${DB_PATH}.restoring.${UTC_TS}"
  sqlite3 "$RESTORE_FILE" ".backup '${TMP_RESTORE}'"
  rm -f "${DB_PATH}-wal" "${DB_PATH}-shm"
  mv -f "$TMP_RESTORE" "$DB_PATH"

  if [[ "$(id -u)" -eq 0 ]] && id -u colabstudio >/dev/null 2>&1; then
    chown colabstudio:colabstudio "$DB_PATH" "$BACKUP_DIR"
    [[ -n "${PRE_ROLLBACK_BACKUP:-}" && -f "${PRE_ROLLBACK_BACKUP}" ]] && \
      chown colabstudio:colabstudio "$PRE_ROLLBACK_BACKUP"
  fi
fi

log "Swapping ${CURRENT_LINK} -> ${TARGET_RELEASE}"
ln -sfn "$TARGET_RELEASE" "$CURRENT_LINK"
if [[ "$(id -u)" -eq 0 ]] && id -u colabstudio >/dev/null 2>&1; then
  chown -h colabstudio:colabstudio "$CURRENT_LINK"
fi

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
  die "Healthcheck failed at ${HEALTH_URL} after rollback to ${TARGET_RELEASE}"
fi

log "Rollback to ${TARGET_RELEASE} succeeded."
