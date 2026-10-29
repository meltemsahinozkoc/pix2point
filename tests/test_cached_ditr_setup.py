"""Portable setup must use the caller's interpreter and install only explicitly."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/setup_cached_dgcnn.sh"


def test_setup_requires_explicit_interpreter_and_help_is_standalone(tmp_path):
    result = subprocess.run(["bash", str(SCRIPT), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0 and "check only" in result.stdout
    result = subprocess.run(["bash", str(SCRIPT), "--ditr-root", str(tmp_path)], capture_output=True)
    assert result.returncode == 2


def test_setup_handles_spaces_and_does_not_install_in_check_mode(tmp_path):
    chosen = tmp_path / "selected environment"
    chosen.mkdir()
    log = tmp_path / "calls.jsonl"
    python = chosen / "python"
    python.write_text("#!/usr/bin/env python3\nimport json, os, sys\n"
                      "with open(os.environ['CALL_LOG'], 'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n"
                      "sys.stdin.read()\n")
    # Use a Python double to record exact argv without loading CUDA dependencies.
    python.chmod(0o755)
    uv = chosen / "uv"
    uv.write_text("#!/usr/bin/env bash\nprintf 'unexpected install' >&2\nexit 99\n")
    uv.chmod(0o755)
    upstream = tmp_path / "official source with spaces"
    env = dict(os.environ, CALL_LOG=str(log), PATH=str(chosen) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(["bash", str(SCRIPT), "--ditr-root", str(upstream), "--python", str(python)],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in log.read_text().splitlines()] == [["-", str(upstream)]] * 2
