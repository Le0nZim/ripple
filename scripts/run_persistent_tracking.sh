#!/usr/bin/env bash
# ==============================================================================
# RIPPLE tracking engine management (Linux/macOS)
# ==============================================================================
#
# Linux/macOS equivalent of run_persistent_tracking.bat
# Default transport: Unix socket (SOCKET_PATH), as RIPPLE uses on macOS and Linux
# TCP mode: set RIPPLE_TRANSPORT=tcp (SOCKET_HOST/SOCKET_PORT)
#
# Supported operations:
#   start              - Initialize persistent tracking server process
#   stop               - Terminate server with graceful shutdown sequence
#   status             - Query server operational state
#   restart            - Perform stop-start cycle with cleanup
#   compute_flow       - Compute optical flow for video
#   track_seed         - Track a single seed point
#   track_anchors      - Track with multiple anchor points
#   visualize_flow     - Generate flow visualization
#   load_flow          - Load cached flow into memory
#   compress_video     - Compress video for faster processing
#   clear_cache        - Clear server's flow cache
#   clear_memory       - Clear server's memory
#   optimize_tracks    - Optimize track positions
#   ping               - Test server connection
#
# Environment variables (override as needed):
#   CONDA_ENV        (default: ripple-env)
#   SERVER_SCRIPT    (default: <repo>/src/main/python/tracking_server.py)
#   SEND_CMD_SCRIPT  (default: <repo>/src/main/python/send_command.py)
#   LOG_FILE         (default: /tmp/ripple-env.log)
#   PID_FILE         (default: /tmp/ripple-env.pid)
#   SOCKET_PATH      (default: /tmp/ripple-env.sock)   [unix transport]
#   SOCKET_HOST      (default: 127.0.0.1)              [tcp transport]
#   SOCKET_PORT      (default: 9876)                   [tcp transport]
# ==============================================================================

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-ripple-env}"
SERVER_SCRIPT="${SERVER_SCRIPT:-${PROJECT_DIR}/src/main/python/tracking_server.py}"
SEND_CMD_SCRIPT="${SEND_CMD_SCRIPT:-${PROJECT_DIR}/src/main/python/send_command.py}"

LOG_FILE_DEFAULT="/tmp/ripple-env.log"
PID_FILE_DEFAULT="/tmp/ripple-env.pid"
SOCKET_PATH_DEFAULT="/tmp/ripple-env.sock"

if [[ -z "${LOG_FILE+x}" ]]; then LOG_FILE="${LOG_FILE_DEFAULT}"; fi
if [[ -z "${PID_FILE+x}" ]]; then PID_FILE="${PID_FILE_DEFAULT}"; fi
if [[ -z "${SOCKET_PATH+x}" ]]; then SOCKET_PATH="${SOCKET_PATH_DEFAULT}"; fi
SOCKET_HOST="${SOCKET_HOST:-127.0.0.1}"
SOCKET_PORT="${SOCKET_PORT:-9876}"

# Colours only on a terminal: RIPPLE reads this output and matches "[ERROR] ..." text.
if [[ -t 1 ]]; then
  info()    { echo -e "\033[36m[INFO]\033[0m $*"; }
  success() { echo -e "\033[32m[SUCCESS]\033[0m $*"; }
  warning() { echo -e "\033[33m[WARNING]\033[0m $*"; }
  error()   { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }
else
  info()    { echo "[INFO] $*"; }
  success() { echo "[SUCCESS] $*"; }
  warning() { echo "[WARNING] $*"; }
  error()   { echo "[ERROR] $*" >&2; }
fi

pick_runtime_dir() {
  local d testfile uid tmp
  uid="$(id -u 2>/dev/null || echo user)"
  tmp="${TMPDIR:-/tmp}"
  tmp="${tmp%/}"
  # A folder of this user only. In a shared /tmp (macOS has no XDG_RUNTIME_DIR) the
  # socket, PID file and log of one user would block the next user's engine.
  for d in "${XDG_RUNTIME_DIR:-}" "${tmp}/ripple-${uid}" "/tmp/ripple-${uid}" "$HOME/.cache/ripple"; do
    [[ -n "${d}" ]] || continue
    # A Unix socket address holds about 100 characters.
    (( ${#d} + 16 <= 100 )) || continue
    mkdir -p -m 700 "${d}" 2>/dev/null || continue
    [[ -O "${d}" && -w "${d}" ]] || continue
    testfile="${d}/.ripple_write_test.$$"
    if ( : >"${testfile}" ) 2>/dev/null; then
      rm -f "${testfile}" 2>/dev/null || true
      echo "${d}"
      return 0
    fi
  done

  echo "/tmp"
  return 0
}

# True when this process ID is a running tracking engine. A PID file can outlive
# its engine, and the system gives the number to another program later.
pid_is_engine() {
  local pid="$1" cmd
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" 2>/dev/null || return 1
  cmd="$(ps -p "${pid}" -o command= 2>/dev/null || true)"
  [[ "${cmd}" == *tracking_server* ]]
}

ensure_writable_append_file() {
  local path dir
  path="$1"
  dir="$(dirname "${path}")"
  mkdir -p "${dir}" 2>/dev/null || return 1
  [[ -w "${dir}" ]] || return 1
  if [[ -e "${path}" && ! -w "${path}" ]]; then
    return 1
  fi
  ( : >>"${path}" ) 2>/dev/null || return 1
  return 0
}

RUNTIME_DIR="$(pick_runtime_dir)"

if [[ "${LOG_FILE}" == "${LOG_FILE_DEFAULT}" ]]; then LOG_FILE="${RUNTIME_DIR}/ripple-env.log"; fi
if [[ "${PID_FILE}" == "${PID_FILE_DEFAULT}" ]]; then PID_FILE="${RUNTIME_DIR}/ripple-env.pid"; fi
if [[ "${SOCKET_PATH}" == "${SOCKET_PATH_DEFAULT}" ]]; then SOCKET_PATH="${RUNTIME_DIR}/ripple-env.sock"; fi

transport_is_tcp() {
  local t
  # Default to a Unix socket, the transport RIPPLE uses on macOS and Linux, so
  # commands run by hand reach the engine RIPPLE started. RIPPLE always sets
  # RIPPLE_TRANSPORT itself (tcp for the optional WSL engine on Windows).
  t="${RIPPLE_TRANSPORT:-unix}"
  t_lower=$(echo "$t" | tr '[:upper:]' '[:lower:]')
  [[ "${t_lower}" == "tcp" || "${t_lower}" == "inet" ]]
}

check_env_exists() {
  # Check if the conda environment exists.
  # Use --json for reliable parsing across conda versions,
  # falling back to text grep if json parse fails.
  local env_list
  env_list="$(conda env list 2>/dev/null)" || true
  if echo "${env_list}" | grep -qE "(^|[[:space:]])${CONDA_ENV}([[:space:]]|$)"; then
    return 0
  fi
  # Fallback: check if the env directory exists under conda's envs dir
  local conda_prefix
  conda_prefix="$(conda info --base 2>/dev/null)" || true
  if [[ -n "${conda_prefix}" && -d "${conda_prefix}/envs/${CONDA_ENV}" ]]; then
    return 0
  fi
  return 1
}

activate_conda() {
  # Installed RIPPLE (and anyone who sets RIPPLE_PYTHON) brings its own Python: no conda.
  if [[ -n "${RIPPLE_PYTHON:-}" ]]; then return 0; fi
  # Conda activation scripts can reference unset variables
  set +u

  # Same discovery as the installer: conda on PATH, CONDA_EXE, Miniconda,
  # Anaconda, Miniforge and Homebrew casks (Intel and Apple Silicon).
  local conda_found=false
  # shellcheck source=lib/bootstrap_tools.sh
  source "${SCRIPT_DIR}/lib/bootstrap_tools.sh"
  if ripple_init_conda_shell; then
    conda_found=true
  fi

  if [[ "$conda_found" != "true" ]]; then
    set -u
    error "conda not found. Install Miniconda/Anaconda or add 'conda' to PATH."
    echo ""
    echo "  Common installation paths checked:"
    echo "    - \$HOME/miniconda3"
    echo "    - \$HOME/miniforge3"
    echo "    - \$HOME/anaconda3"
    echo "    - /opt/homebrew/Caskroom/miniconda/*/base (Apple Silicon)"
    echo "    - /usr/local/Caskroom/miniconda/*/base (Intel Mac)"
    echo ""
    echo "  If conda is installed elsewhere, add it to your PATH or set CONDA_EXE."
    exit 1
  fi

  # Check if the environment exists before trying to activate
  if ! check_env_exists; then
    set -u
    error "Conda environment '${CONDA_ENV}' does not exist."
    echo ""
    echo "  To create it, run the quickstart script from the project directory:"
    echo ""
    echo "    cd \"${PROJECT_DIR}\" && bash quickstart.sh"
    echo ""
    echo "  Or create it manually:"
    echo ""
    echo "    conda env create -f \"${PROJECT_DIR}/conda/environment.yml\" -n ${CONDA_ENV}"
    echo ""
    exit 1
  fi

  conda activate "${CONDA_ENV}" >/dev/null 2>&1 || {
    set -u
    error "Failed to activate conda env: ${CONDA_ENV}"
    echo ""
    echo "  The environment exists but activation failed."
    echo "  Try running: conda activate ${CONDA_ENV}"
    echo "  Or re-create the environment: conda env remove -n ${CONDA_ENV} && bash quickstart.sh"
    exit 1
  }
  set -u
}

python_exec() {
  if [[ -n "${RIPPLE_PYTHON:-}" ]]; then
    echo "${RIPPLE_PYTHON}"
  # Prefer the activated env python if available
  elif command -v python >/dev/null 2>&1; then
    echo "python"
  elif command -v python3 >/dev/null 2>&1; then
    echo "python3"
  else
    error "Python not found in PATH (after conda activation)."
    exit 1
  fi
}

python_exec_client() {
  # send_command.py uses only Python stdlib; avoid conda activation cost.
  if [[ -n "${RIPPLE_PYTHON:-}" ]]; then
    echo "${RIPPLE_PYTHON}"
  elif command -v python3 >/dev/null 2>&1; then
    echo "python3"
  elif command -v python >/dev/null 2>&1; then
    echo "python"
  else
    # Fallback: use conda env python if system python is unavailable.
    activate_conda
    python_exec
  fi
}

tcp_can_connect() {
  local py
  py="$(python_exec)"
  "${py}" - <<PY >/dev/null 2>&1
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.25)
try:
    s.connect(("${SOCKET_HOST}", int("${SOCKET_PORT}")))
    print("ok")
finally:
    s.close()
PY
}

unix_can_connect() {
  local py
  py="$(python_exec)"
  "${py}" - "${SOCKET_PATH}" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(0.5)
try:
    s.connect(sys.argv[1])
finally:
    s.close()
PY
}

is_server_running() {
  if transport_is_tcp; then
    tcp_can_connect
    return $?
  fi

  # Unix socket mode. A server killed by the OS (for example when it runs out
  # of memory) leaves its socket file behind, so the file alone proves nothing.
  [[ -S "${SOCKET_PATH}" ]] || return 1
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if pid_is_engine "${pid}"; then
      return 0
    fi
    # A PID file left by an engine that is gone (RIPPLE stops it over the socket,
    # and the number may belong to another program by now).
    rm -f "${PID_FILE}" 2>/dev/null || true
  fi
  # No usable PID file: ask the socket.
  unix_can_connect
}

# Print what the server wrote to its log since byte offset $1, so the real
# Python error (a missing package, for example) reaches the RIPPLE window.
print_log_since() {
  local offset="${1:-0}"
  [[ -f "${LOG_FILE}" ]] || return 0
  echo "---- last lines of ${LOG_FILE} ----"
  tail -c +"$((offset + 1))" "${LOG_FILE}" 2>/dev/null | tail -n 40
  echo "----"
}

start_server() {
  if is_server_running; then
    info "Server is already running"
    return 0
  fi

  activate_conda

  if ! ensure_writable_append_file "${LOG_FILE}"; then
    local fallback
    fallback="${RUNTIME_DIR}/ripple-env-$(id -u).log"
    warning "Log file not writable: ${LOG_FILE}"
    warning "Falling back to: ${fallback}"
    LOG_FILE="${fallback}"
    ensure_writable_append_file "${LOG_FILE}" || {
      error "Fallback log file still not writable: ${LOG_FILE}"
      return 1
    }
  fi

  mkdir -p "$(dirname "${LOG_FILE}")" 2>/dev/null || true
  rm -f "${PID_FILE}" 2>/dev/null || true
  if ! transport_is_tcp; then
    rm -f "${SOCKET_PATH}" 2>/dev/null || true
  fi

  local py
  py="$(python_exec)"

  info "Starting persistent tracking server..."
  if [[ -n "${RIPPLE_PYTHON:-}" ]]; then
    info "Using Python: ${py} (bundled with RIPPLE)"
  else
    info "Using Python: ${py} (conda env: ${CONDA_ENV})"
  fi
  info "Script: ${SERVER_SCRIPT}"

  local args
  if transport_is_tcp; then
    args=("--tcp-host" "${SOCKET_HOST}" "--tcp-port" "${SOCKET_PORT}")
  else
    args=("--socket" "${SOCKET_PATH}")
  fi

  local log_offset
  log_offset="$( (wc -c <"${LOG_FILE}") 2>/dev/null | tr -d '[:space:]' || true)"
  [[ "${log_offset}" =~ ^[0-9]+$ ]] || log_offset=0

  # Start detached
  nohup "${py}" "${SERVER_SCRIPT}" "${args[@]}" >>"${LOG_FILE}" 2>&1 &
  local server_pid=$!

  echo "${server_pid}" >"${PID_FILE}" 2>/dev/null || true

  # The first start after an install or reboot can take a minute or more while
  # NumPy and OpenCV load (and macOS Gatekeeper or antivirus scans them).
  # Wait patiently, but stop at once if the Python process has exited.
  local limit="${RIPPLE_SERVER_START_TIMEOUT:-180}"
  local waited=0
  info "Waiting for server to start..."
  while (( waited < limit )); do
    if is_server_running; then
      success "Server started"
      if transport_is_tcp; then
        echo "  Host: ${SOCKET_HOST}:${SOCKET_PORT}"
      else
        echo "  Socket: ${SOCKET_PATH}"
      fi
      echo "  Logs: ${LOG_FILE}"
      return 0
    fi
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      print_log_since "${log_offset}"
      error "Server failed to start: the tracking engine exited during startup (see the log lines above)"
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
    if (( waited % 20 == 0 )); then
      info "Still starting (${waited}s). The first start can take a minute while libraries load."
    fi
  done

  print_log_since "${log_offset}"
  error "Server failed to start within ${limit} seconds"
  error "Check log file: ${LOG_FILE}"
  return 1
}

stop_server() {
  info "Stopping server..."

  # Try graceful shutdown first
  if is_server_running; then
    local py
    py="$(python_exec_client)"

    # Force transport selection for send_command.py
    if transport_is_tcp; then
      RIPPLE_TRANSPORT=tcp SOCKET_HOST="${SOCKET_HOST}" SOCKET_PORT="${SOCKET_PORT}" \
        "${py}" "${SEND_CMD_SCRIPT}" stop >/dev/null 2>&1 || true
    else
      RIPPLE_TRANSPORT=unix SOCKET_PATH="${SOCKET_PATH}" \
        "${py}" "${SEND_CMD_SCRIPT}" stop >/dev/null 2>&1 || true
    fi
    sleep 1
  fi

  # Kill lingering process if we have a PID
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    if pid_is_engine "${pid}"; then
      kill -TERM "${pid}" 2>/dev/null || true
      sleep 1
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  fi

  rm -f "${PID_FILE}" 2>/dev/null || true
  if ! transport_is_tcp; then
    rm -f "${SOCKET_PATH}" 2>/dev/null || true
  fi

  success "Server stopped"
}

check_status() {
  if is_server_running; then
    success "Server is RUNNING"
    if transport_is_tcp; then
      echo "  Host: ${SOCKET_HOST}:${SOCKET_PORT}"
    else
      echo "  Socket: ${SOCKET_PATH}"
    fi

    local py
    py="$(python_exec_client)"
    if transport_is_tcp; then
      if RIPPLE_TRANSPORT=tcp SOCKET_HOST="${SOCKET_HOST}" SOCKET_PORT="${SOCKET_PORT}" \
        "${py}" "${SEND_CMD_SCRIPT}" ping >/dev/null 2>&1; then
        echo "  Status: Responding to ping"
      else
        echo "  Status: Not responding to ping"
      fi
    else
      if RIPPLE_TRANSPORT=unix SOCKET_PATH="${SOCKET_PATH}" \
        "${py}" "${SEND_CMD_SCRIPT}" ping >/dev/null 2>&1; then
        echo "  Status: Responding to ping"
      else
        echo "  Status: Not responding to ping"
      fi
    fi
    return 0
  fi

  warning "Server is NOT RUNNING"
  echo "  Use '$0 start' to start the server"
  return 1
}

status_json() {
  if is_server_running; then
    local py
    py="$(python_exec_client)"
    if transport_is_tcp; then
      RIPPLE_TRANSPORT=tcp SOCKET_HOST="${SOCKET_HOST}" SOCKET_PORT="${SOCKET_PORT}" \
        "${py}" "${SEND_CMD_SCRIPT}" status
    else
      RIPPLE_TRANSPORT=unix SOCKET_PATH="${SOCKET_PATH}" \
        "${py}" "${SEND_CMD_SCRIPT}" status
    fi
    return $?
  fi

  echo '{"status":"error","message":"Server not running","busy":false}'
  return 1
}

restart_server() {
  stop_server || true
  start_server
}

usage() {
  cat <<EOF
Usage: $(basename "$0") <command> [args...]

Lifecycle:
  start | stop | status | status_json | restart

All other commands are forwarded to send_command.py (same as Windows):
  compute_flow, track_seed, track_anchors, visualize_flow, load_flow,
  compress_video, clear_cache, clear_memory, optimize_tracks, ping, etc.

Transport:
  Default: Unix socket (SOCKET_PATH), as RIPPLE uses on macOS and Linux
  TCP: set RIPPLE_TRANSPORT=tcp (SOCKET_HOST/SOCKET_PORT)
EOF
}

main() {
  if [[ $# -lt 1 ]]; then
    usage
    exit 1
  fi

  local cmd
  cmd="$1"
  shift || true

  case "${cmd}" in
    start) start_server; exit $? ;;
    stop) stop_server; exit $? ;;
    status) check_status; exit $? ;;
    status_json) status_json; exit $? ;;
    restart) restart_server; exit $? ;;
    *)
      # Windows parity: ensure server is running then forward command.
      if ! is_server_running; then
        info "Server not running, starting it now..."
        start_server || { error "Failed to start server"; exit 1; }
      fi

      local py
      py="$(python_exec_client)"

      if transport_is_tcp; then
        RIPPLE_TRANSPORT=tcp SOCKET_HOST="${SOCKET_HOST}" SOCKET_PORT="${SOCKET_PORT}" \
          "${py}" "${SEND_CMD_SCRIPT}" "${cmd}" "$@"
      else
        RIPPLE_TRANSPORT=unix SOCKET_PATH="${SOCKET_PATH}" \
          "${py}" "${SEND_CMD_SCRIPT}" "${cmd}" "$@"
      fi
      exit $?
      ;;
  esac
}

main "$@"
