#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s DB_ROOT\nInstall into the current Python environment and cache pinned DINOv2-S weights.\nSet PYTHON to select a Python executable.\n' "${0##*/}"
}
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if [[ $# -ne 1 || -z "${1//[[:space:]]/}" ]]; then
    usage >&2
    exit 2
fi
DB_ROOT="$1"
PYTHON_BIN="${PYTHON:-python3}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
"$PYTHON_BIN" -c 'import sys; print("Python:", sys.executable, flush=True)'
"$PYTHON_BIN" -m pip install -e "$REPO_ROOT[preprocess]"
exec "$PYTHON_BIN" -m aligned_data setup-teacher --db-root "$DB_ROOT"
