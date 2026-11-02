#!/usr/bin/env bash
# Check the selected upstream environment; install only with explicit --install.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ditr_root="${DITR_ROOT:-}"
python_bin=""
install=0
usage() {
  cat <<'EOF'
Usage: setup_cached_dgcnn.sh --ditr-root PATH --python PYTHON [--install]

Use a pinned official DITR environment prepared as described in
  docs/cached_dgcnn_baseline.md
Default: check only. --install installs this adapter (no dependency upgrades)
into the explicitly selected interpreter. No data or teacher is downloaded.
EOF
}
while (($#)); do
  case "$1" in
    --ditr-root|--python)
      if (($# < 2)); then usage >&2; exit 2; fi
      if [[ "$1" == --ditr-root ]]; then ditr_root="$2"; else python_bin="$2"; fi
      shift 2 ;;
    --install) install=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
if [[ -z "$ditr_root" || -z "$python_bin" ]]; then usage >&2; exit 2; fi
# Check source pin before any installation. Bootstrap imports only stdlib.
PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" - "$ditr_root" <<'PYCODE'
import sys
from ditr_dgcnn.runtime import bootstrap
print("Official checkout:", bootstrap(sys.argv[1]))
print("Selected Python:", sys.executable)
PYCODE
if ((install)); then
  command -v uv >/dev/null || { printf 'Install uv to use --install.\n' >&2; exit 2; }
  uv pip install --python "$python_bin" --no-deps -e "$repo_root"
fi
PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" - "$ditr_root" <<'PYCODE'
import sys
from ditr_dgcnn.runtime import bootstrap
bootstrap(sys.argv[1])
from ditr_dgcnn import register
register()
import torch
print("Adapter and official Pointcept imports: PASS")
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    print("GPU training needs a visible CUDA GPU; imports alone passed.")
PYCODE
