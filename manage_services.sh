#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="/Users/a0000/Documents/文本信息处理/SentimentAnalysis"
OPENZEP_DIR="$ROOT_DIR/openzep"
MIROFISH_DIR="$ROOT_DIR/MiroFish"
MIROFISH_BACKEND_DIR="$MIROFISH_DIR/backend"
MIROFISH_FRONTEND_DIR="$MIROFISH_DIR/frontend"

PID_DIR="$ROOT_DIR/.service_pids"
LOG_DIR="$ROOT_DIR/service_logs"

mkdir -p "$PID_DIR" "$LOG_DIR"

CONDA_BASE="$(conda info --base)"
OPENZEP_PYTHON="$CONDA_BASE/envs/openzep-py312/bin/python"
MIROFISH_PYTHON="$CONDA_BASE/envs/mirofish-py311/bin/python"
NPM_BIN="$(command -v npm || true)"

if [[ ! -x "$OPENZEP_PYTHON" ]]; then
  echo "OpenZep python not found: $OPENZEP_PYTHON" >&2
  exit 1
fi

if [[ ! -x "$MIROFISH_PYTHON" ]]; then
  echo "MiroFish python not found: $MIROFISH_PYTHON" >&2
  exit 1
fi

if [[ -z "$NPM_BIN" ]]; then
  echo "npm not found in PATH" >&2
  exit 1
fi

OPENZEP_NAME="openzep"
MIROFISH_BACKEND_NAME="mirofish-backend"
MIROFISH_FRONTEND_NAME="mirofish-frontend"

OPENZEP_PORT=8000
MIROFISH_BACKEND_PORT=5001
MIROFISH_FRONTEND_PORT=3000

OPENZEP_ENV="openzep-py312"
MIROFISH_ENV="mirofish-py311"

usage() {
  cat <<'EOF'
Usage:
  bash manage_services.sh <start|stop|restart|status> [all|openzep|mirofish|mirofish-backend|mirofish-frontend]

Examples:
  bash manage_services.sh status
  bash manage_services.sh start all
  bash manage_services.sh stop openzep
  bash manage_services.sh restart mirofish
EOF
}

spawn_detached() {
  local log_file="$1"
  local workdir="$2"
  shift 2

  python3 - "$log_file" "$workdir" "$@" <<'PY'
import os
import subprocess
import sys

log_file = sys.argv[1]
workdir = sys.argv[2]
cmd = sys.argv[3:]

with open(log_file, "ab", buffering=0) as log:
    proc = subprocess.Popen(
        cmd,
        cwd=workdir,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print(proc.pid)
PY
}

pid_file_for() {
  echo "$PID_DIR/$1.pid"
}

log_file_for() {
  echo "$LOG_DIR/$1.log"
}

port_for() {
  case "$1" in
    "$OPENZEP_NAME") echo "$OPENZEP_PORT" ;;
    "$MIROFISH_BACKEND_NAME") echo "$MIROFISH_BACKEND_PORT" ;;
    "$MIROFISH_FRONTEND_NAME") echo "$MIROFISH_FRONTEND_PORT" ;;
    *)
      echo "unknown service: $1" >&2
      exit 1
      ;;
  esac
}

is_port_listening() {
  local port="$1"
  lsof -iTCP:"$port" -sTCP:LISTEN -n -P >/dev/null 2>&1
}

pid_is_running() {
  local pid="$1"
  ps -p "$pid" >/dev/null 2>&1
}

cleanup_pidfile_if_stale() {
  local service="$1"
  local pid_file
  pid_file="$(pid_file_for "$service")"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    if ! pid_is_running "$pid"; then
      rm -f "$pid_file"
    fi
  fi
}

service_status() {
  local service="$1"
  local port pid_file pid state
  port="$(port_for "$service")"
  pid_file="$(pid_file_for "$service")"
  cleanup_pidfile_if_stale "$service"

  state="stopped"
  pid="-"
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
  fi

  if is_port_listening "$port"; then
    state="running"
  fi

  printf "%-18s %-8s port=%-5s pid=%s\n" "$service" "$state" "$port" "$pid"
}

start_openzep() {
  local service="$OPENZEP_NAME"
  local pid_file log_file
  pid_file="$(pid_file_for "$service")"
  log_file="$(log_file_for "$service")"

  if is_port_listening "$OPENZEP_PORT"; then
    echo "$service already running on port $OPENZEP_PORT"
    return 0
  fi

  spawn_detached \
    "$log_file" \
    "$OPENZEP_DIR" \
    env PYTHONUNBUFFERED=1 NEO4J_URI=bolt://localhost:7687 \
    "$OPENZEP_PYTHON" -m uvicorn main:app --host 0.0.0.0 --port "$OPENZEP_PORT" \
    >"$pid_file"
  sleep 2
  service_status "$service"
}

start_mirofish_backend() {
  local service="$MIROFISH_BACKEND_NAME"
  local pid_file log_file
  pid_file="$(pid_file_for "$service")"
  log_file="$(log_file_for "$service")"

  if is_port_listening "$MIROFISH_BACKEND_PORT"; then
    echo "$service already running on port $MIROFISH_BACKEND_PORT"
    return 0
  fi

  spawn_detached \
    "$log_file" \
    "$MIROFISH_BACKEND_DIR" \
    env FLASK_DEBUG=false \
    "$MIROFISH_PYTHON" run.py \
    >"$pid_file"
  sleep 2
  service_status "$service"
}

start_mirofish_frontend() {
  local service="$MIROFISH_FRONTEND_NAME"
  local pid_file log_file
  pid_file="$(pid_file_for "$service")"
  log_file="$(log_file_for "$service")"

  if is_port_listening "$MIROFISH_FRONTEND_PORT"; then
    echo "$service already running on port $MIROFISH_FRONTEND_PORT"
    return 0
  fi

  spawn_detached \
    "$log_file" \
    "$MIROFISH_FRONTEND_DIR" \
    "$NPM_BIN" run dev -- --host \
    >"$pid_file"
  sleep 2
  service_status "$service"
}

stop_service() {
  local service="$1"
  local port pid_file pid
  port="$(port_for "$service")"
  pid_file="$(pid_file_for "$service")"

  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    if pid_is_running "$pid"; then
      kill "$pid" >/dev/null 2>&1 || true
      sleep 2
      if pid_is_running "$pid"; then
        kill -9 "$pid" >/dev/null 2>&1 || true
      fi
    fi
    rm -f "$pid_file"
  fi

  if is_port_listening "$port"; then
    local pids
    pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN -n -P || true)"
    if [[ -n "$pids" ]]; then
      kill $pids >/dev/null 2>&1 || true
      sleep 2
      if is_port_listening "$port"; then
        kill -9 $pids >/dev/null 2>&1 || true
      fi
    fi
  fi

  service_status "$service"
}

start_target() {
  case "$1" in
    all)
      start_openzep
      start_mirofish_backend
      start_mirofish_frontend
      ;;
    openzep) start_openzep ;;
    mirofish)
      start_mirofish_backend
      start_mirofish_frontend
      ;;
    mirofish-backend) start_mirofish_backend ;;
    mirofish-frontend) start_mirofish_frontend ;;
    *)
      echo "unknown target: $1" >&2
      usage
      exit 1
      ;;
  esac
}

stop_target() {
  case "$1" in
    all)
      stop_service "$MIROFISH_FRONTEND_NAME"
      stop_service "$MIROFISH_BACKEND_NAME"
      stop_service "$OPENZEP_NAME"
      ;;
    openzep) stop_service "$OPENZEP_NAME" ;;
    mirofish)
      stop_service "$MIROFISH_FRONTEND_NAME"
      stop_service "$MIROFISH_BACKEND_NAME"
      ;;
    mirofish-backend) stop_service "$MIROFISH_BACKEND_NAME" ;;
    mirofish-frontend) stop_service "$MIROFISH_FRONTEND_NAME" ;;
    *)
      echo "unknown target: $1" >&2
      usage
      exit 1
      ;;
  esac
}

status_target() {
  case "$1" in
    all)
      service_status "$OPENZEP_NAME"
      service_status "$MIROFISH_BACKEND_NAME"
      service_status "$MIROFISH_FRONTEND_NAME"
      ;;
    openzep) service_status "$OPENZEP_NAME" ;;
    mirofish)
      service_status "$MIROFISH_BACKEND_NAME"
      service_status "$MIROFISH_FRONTEND_NAME"
      ;;
    mirofish-backend) service_status "$MIROFISH_BACKEND_NAME" ;;
    mirofish-frontend) service_status "$MIROFISH_FRONTEND_NAME" ;;
    *)
      echo "unknown target: $1" >&2
      usage
      exit 1
      ;;
  esac
}

ACTION="${1:-}"
TARGET="${2:-all}"

if [[ -z "$ACTION" ]]; then
  usage
  exit 1
fi

case "$ACTION" in
  start) start_target "$TARGET" ;;
  stop) stop_target "$TARGET" ;;
  restart)
    stop_target "$TARGET"
    start_target "$TARGET"
    ;;
  status) status_target "$TARGET" ;;
  *)
    echo "unknown action: $ACTION" >&2
    usage
    exit 1
    ;;
esac
