#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB_DIR="$ROOT_DIR/apps/web"
SERVER_DIR="$ROOT_DIR/apps/server"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT_DIR/.uv-cache}"

run_step() {
  printf '\n==> %s\n' "$1"
  shift
  "$@"
}

if [[ -f "$SERVER_DIR/pyproject.toml" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    printf '\nERROR: uv is required for backend checks but was not found on PATH.\n' >&2
    exit 1
  fi

  run_step "server: ruff check" bash -lc "cd \"$SERVER_DIR\" && uv run ruff check app tests"
  run_step "server: ruff format --check" bash -lc "cd \"$SERVER_DIR\" && uv run ruff format --check app tests"
  run_step "server: pytest" bash -lc "cd \"$SERVER_DIR\" && uv run pytest"
fi

if [[ -f "$WEB_DIR/package.json" ]]; then
  if grep -q '"lint"' "$WEB_DIR/package.json"; then
    run_step "web: lint" npm --prefix "$WEB_DIR" run lint
  fi

  if grep -q '"test:run"' "$WEB_DIR/package.json"; then
    run_step "web: test:run" npm --prefix "$WEB_DIR" run test:run
  fi

  if grep -q '"build"' "$WEB_DIR/package.json"; then
    run_step "web: build" npm --prefix "$WEB_DIR" run build
  fi
fi

printf '\nChecks complete.\n'
