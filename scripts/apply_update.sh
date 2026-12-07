#!/usr/bin/env bash
# =============================================================================
# RIPPLE in-place updater, second stage. Started by the app after it has
# installed the new source files (git fast-forward or GitHub ZIP download).
# Waits for the Java process to exit, rebuilds with quickstart, then relaunches.
#
# Usage: apply_update.sh <RIPPLE PID or "">
# Keep this argument stable: the running (older) RIPPLE starts the newly
# installed copy of this script. Versions that had a GPU mode also pass
# "cpu" or "gpu" as a second argument; it is ignored.
# =============================================================================
set -e

PID="${1:-}"

WAIT_SECONDS="${RIPPLE_UPDATE_WAIT_SECONDS:-120}"
SKIP_QUICKSTART="${RIPPLE_UPDATE_SKIP_QUICKSTART:-0}"
SKIP_RELAUNCH="${RIPPLE_UPDATE_SKIP_RELAUNCH:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "${REPO_ROOT}/tools"

log() {
    echo "$@"
}

log "=== RIPPLE update $(date) ==="
log "Install: ${REPO_ROOT}"

if [[ -n "$PID" ]]; then
    log "Waiting for RIPPLE (PID ${PID}) to exit..."
    waited=0
    while kill -0 "$PID" 2>/dev/null; do
        sleep 1
        waited=$((waited + 1))
        if [[ "$waited" -ge "$WAIT_SECONDS" ]]; then
            log "Timed out waiting for RIPPLE to exit."
            exit 1
        fi
    done
    log "RIPPLE exited."
fi

if [[ "$SKIP_QUICKSTART" != "1" ]]; then
    log "Rebuilding RIPPLE..."
    # The rebuild deletes target/ first. If it fails, the jar that worked is put
    # back, so RIPPLE still starts and the update can be tried again.
    PREVIOUS_JAR="${REPO_ROOT}/tools/ripple.jar.previous"
    if [[ -f "${REPO_ROOT}/target/ripple.jar" ]]; then
        mkdir -p "${REPO_ROOT}/tools" && cp -f "${REPO_ROOT}/target/ripple.jar" "${PREVIOUS_JAR}" 2>/dev/null || true
    fi
    if ! RIPPLE_FORCE_REBUILD=1 bash "${REPO_ROOT}/quickstart.sh" --yes --no-launch; then
        if [[ -f "${PREVIOUS_JAR}" && ! -f "${REPO_ROOT}/target/ripple.jar" ]]; then
            mkdir -p "${REPO_ROOT}/target" && mv -f "${PREVIOUS_JAR}" "${REPO_ROOT}/target/ripple.jar" 2>/dev/null || true
            log "Rebuild failed; the previous build was put back."
        fi
        log "Rebuild failed. Run quickstart.sh in ${REPO_ROOT} to see the error."
        exit 1
    fi
    rm -f "${PREVIOUS_JAR}" 2>/dev/null || true
else
    log "Skipping quickstart (RIPPLE_UPDATE_SKIP_QUICKSTART=1)."
fi

if [[ "$SKIP_RELAUNCH" == "1" ]]; then
    log "Skipping relaunch (RIPPLE_UPDATE_SKIP_RELAUNCH=1)."
    exit 0
fi

if [[ -x "${REPO_ROOT}/RIPPLE.sh" ]]; then
    log "Relaunching RIPPLE..."
    exec "${REPO_ROOT}/RIPPLE.sh"
fi

if [[ -f "${REPO_ROOT}/target/ripple.jar" ]]; then
    log "RIPPLE.sh missing; launching JAR directly."
    exec java -jar "${REPO_ROOT}/target/ripple.jar"
fi

log "Update finished but RIPPLE could not be relaunched. Start it with ./RIPPLE.sh"
exit 1
