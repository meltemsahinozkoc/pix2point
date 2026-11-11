"""Portable setup/CLI contracts without network, pip installs or a GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from aligned_data.__main__ import main
from aligned_data.config import MODEL_REPO, sha256
from aligned_data.teacher import setup_teacher


class TinyTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.patch_embed = SimpleNamespace(patch_size=(14, 14))
        self.embed_dim = 384
        self.output_shape = (1, 4, 384)

    def forward_features(self, value):
        assert value.device.type == "cpu" and value.shape == (1, 3, 28, 28)
        assert not torch.is_grad_enabled()
        return {"x_norm_patchtokens": torch.ones(self.output_shape)}


class TeacherSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="teacher-setup-")
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "DB with spaces"
        self.checkpoint = self.db / "torch_hub/checkpoints/dinov2_vits14_pretrain.pth"
        self.checkpoint.parent.mkdir(parents=True)
        self.checkpoint.write_bytes(b"synthetic checkpoint")
        self.teacher = TinyTeacher()
        mocked = patch("aligned_data.teacher.torch.hub.load", return_value=self.teacher)
        self.loader = mocked.start()
        self.addCleanup(mocked.stop)
        mocked = patch("aligned_data.teacher.torch.hub.set_dir")
        self.hub_dir = mocked.start()
        self.addCleanup(mocked.stop)

    def test_pinned_cpu_setup_and_cached_repeat(self):
        before = (self.checkpoint.read_bytes(), self.checkpoint.stat().st_mtime_ns)
        first = setup_teacher(self.db)
        self.loader.assert_called_once_with(MODEL_REPO, "dinov2_vits14", pretrained=True,
                                             trust_repo=True, skip_validation=True)
        self.hub_dir.assert_called_once_with(str(self.db / "torch_hub"))
        self.assertEqual(first["status"], "PASS")
        self.assertEqual(first["checkpoint_sha256"], sha256(self.checkpoint))
        self.assertEqual(first["repository"], MODEL_REPO)
        self.assertEqual(first["validation_token_shape"], [1, 4, 384])
        self.assertFalse(first["requires_grad"])
        self.assertTrue(first["eval_mode"])
        self.assertEqual(json.loads((self.db / "torch_hub/setup.json").read_text()), first)
        self.assertEqual(setup_teacher(self.db), first)
        self.assertEqual((self.checkpoint.read_bytes(), self.checkpoint.stat().st_mtime_ns), before)

    def test_wrong_patch_shape_or_tokens_do_not_publish_setup(self):
        for change in ("patch", "dimension", "tokens"):
            with self.subTest(change=change):
                self.teacher.patch_embed.patch_size = (16, 16) if change == "patch" else (14, 14)
                self.teacher.embed_dim = 768 if change == "dimension" else 384
                self.teacher.output_shape = (1, 1, 384) if change == "tokens" else (1, 4, 384)
                with self.assertRaises(ValueError):
                    setup_teacher(self.db)
                self.assertFalse((self.db / "torch_hub/setup.json").exists())

    def test_unfrozen_or_training_teacher_rejected(self):
        with patch("aligned_data.teacher.load_teacher", return_value=TinyTeacher()):
            with self.assertRaisesRegex(ValueError, "frozen model in eval"):
                setup_teacher(self.db)
        self.assertFalse((self.db / "torch_hub/setup.json").exists())

    def test_download_failure_has_no_success_report(self):
        self.loader.side_effect = RuntimeError("network unavailable")
        with self.assertRaisesRegex(RuntimeError, "network unavailable"):
            setup_teacher(self.db)
        self.assertFalse((self.db / "torch_hub/setup.json").exists())


class ShellAndCliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="aligned-shell-")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.checkout = self.base / "checkout with spaces"
        self.scripts = self.checkout / "scripts"
        self.scripts.mkdir(parents=True)
        real_scripts = Path(__file__).resolve().parents[2] / "scripts"
        for name in ("setup_aligned_data.sh", "generate_area3.sh"):
            shutil.copy2(real_scripts / name, self.scripts / name)
        self.cwd = self.base / "unrelated cwd"
        self.cwd.mkdir()
        self.log = self.base / "python-calls.jsonl"
        self.python = self.base / "selected python"
        self.python.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1:4] == ["-m", "pip", "install"]:
    sys.exit(int(os.environ.get("PIP_EXIT", "0")))
sys.exit(int(os.environ.get("PYTHON_EXIT", "0")))
''')
        self.python.chmod(0o755)
        self.env = dict(os.environ, PYTHON=str(self.python), CALLS=str(self.log))
        self.db = self.base / "DB with spaces"

    def run_script(self, name, *args, **environment):
        return subprocess.run(["bash", str(self.scripts / name), *map(str, args)],
            cwd=self.cwd, env=dict(self.env, **environment), capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_setup_uses_selected_python_and_checkout_from_other_cwd(self):
        result = self.run_script("setup_aligned_data.sh", self.db)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], ["-m", "pip", "install", "-e", str(self.checkout) + "[preprocess]"])
        self.assertEqual(calls[2], ["-m", "aligned_data", "setup-teacher", "--db-root", str(self.db)])

    def test_generate_forwards_root_device_and_exit_status(self):
        result = self.run_script("generate_area3.sh", self.db, "--device", "cuda:3", PYTHON_EXIT="7")
        self.assertEqual(result.returncode, 7)
        self.assertEqual(self.calls(), [["-m", "aligned_data", "area3", "--db-root", str(self.db), "--device", "cuda:3"]])

    def test_setup_stops_after_failed_install(self):
        result = self.run_script("setup_aligned_data.sh", self.db, PIP_EXIT="9")
        self.assertEqual(result.returncode, 9)
        self.assertEqual(len(self.calls()), 2)

    def test_missing_root_and_help_do_not_install(self):
        for name in ("setup_aligned_data.sh", "generate_area3.sh"):
            self.assertEqual(self.run_script(name).returncode, 2)
            self.assertEqual(self.run_script(name, "").returncode, 2)
            self.assertEqual(self.run_script(name, "--help").returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_cli_dispatches_setup_and_generation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with patch("aligned_data.teacher.setup_teacher", return_value={}) as setup:
                main(["setup-teacher", "--db-root", str(self.db)])
                setup.assert_called_once_with(str(self.db))
            with patch("aligned_data.batch.generate_area3", return_value={}) as batch:
                main(["area3", "--db-root", str(self.db), "--device", "cpu"])
                batch.assert_called_once_with(str(self.db), device="cpu")

    def test_cli_failure_is_nonzero_and_clear(self):
        with patch("aligned_data.batch.generate_area3", side_effect=ValueError("incomplete extraction")):
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    main(["area3", "--db-root", str(self.db)])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("incomplete extraction", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
