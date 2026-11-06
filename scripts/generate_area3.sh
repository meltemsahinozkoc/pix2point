#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s DB_ROOT [--device cuda:0]\nGenerate and verify every Area 3 cache. Set PYTHON to select a Python executable.\n' "${0##*/}"
}
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi
if [[ $# -lt 1 || -z "${1//[[:space:]]/}" ]]; then
    usage >&2
    exit 2
fi
DB_ROOT="$1"
shift
PYTHON_BIN="${PYTHON:-python3}"
exec "$PYTHON_BIN" -m aligned_data area3 --db-root "$DB_ROOT" "$@"
