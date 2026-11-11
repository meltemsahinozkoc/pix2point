#!/usr/bin/env bash
# Configuration is trusted Bash; all pipeline checks/commands use the stdlib helper.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
usage() {
  cat <<'EOF'
Usage: run_cached_pipeline.sh STAGE [--config FILE] [--dry-run] [--resume]
Stages: all, setup, prepare, cache, split, train, distill, finetune, scratch, evaluate
prepare/split require the full_s3dis.env.example preset.
Default config: pipeline.env in this checkout. Copy/edit the supplied example.
--resume is valid only for one distill, finetune, or scratch stage.
--dry-run prints commands without creating environments, caches, or run outputs.
EOF
}
if [[ $# -eq 0 ]]; then usage >&2; exit 2; fi
if [[ "$1" == --help || "$1" == -h ]]; then usage; exit 0; fi
stage=$1
shift
case "$stage" in all|setup|prepare|cache|split|train|distill|finetune|scratch|evaluate) ;; *) usage >&2; exit 2 ;; esac
config="$repo_root/pipeline.env"
flags=()
while (($#)); do
  case "$1" in
    --config) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; config=$2; shift 2 ;;
    --dry-run|--resume) flags+=("$1"); shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -f "$config" ]] || { printf 'Config does not exist: %s\n' "$config" >&2; exit 2; }
config=$(cd -- "$(dirname -- "$config")" && printf '%s/%s\n' "$PWD" "$(basename -- "$config")")
set -a
# shellcheck disable=SC1090
source "$config"
set +a
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
SYSTEM_PYTHON="${SYSTEM_PYTHON:-python3.11}"
command -v "$SYSTEM_PYTHON" >/dev/null || { printf 'Launcher requires SYSTEM_PYTHON (Python >= 3.11): %s\n' "$SYSTEM_PYTHON" >&2; exit 2; }
exec "$SYSTEM_PYTHON" "$repo_root/scripts/cached_pipeline_guard.py" "$stage" \
  --repo-root "$repo_root" --config "$config" "${flags[@]}"
