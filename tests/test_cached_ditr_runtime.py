import json, os, subprocess, sys, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from ditr_dgcnn.runtime import DITR_REVISION, bootstrap, main, validate_run_paths, validate_runtime_config
from ditr_dgcnn.metrics import summarize_predictions

class RuntimeMetricsTest(unittest.TestCase):
    def test_resume_requires_checkpoint_and_selects_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=NS(save_path=str(root),resume=True,weight=None)
            with self.assertRaises(FileNotFoundError):validate_run_paths("train",cfg)
            (root/"model").mkdir();checkpoint=root/"model/model_last.pth";checkpoint.write_bytes(b"placeholder")
            self.assertEqual(validate_run_paths("train",cfg)["weight"],str(checkpoint))
            cfg.resume=False
            with self.assertRaises(FileExistsError):validate_run_paths("train",cfg)
    def test_metrics_requires_actual_full_fragment_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"rooms/Area_3/test";source.mkdir(parents=True)
            labels=np.asarray([0,1,2],dtype=np.int64);np.save(source/"labels.npy",labels)
            (root/"result").mkdir();np.save(root/"result/room_pred.npy",labels)
            cfg=NS(save_path=str(root),weight="checkpoint",data=NS(names=[str(i) for i in range(13)],num_classes=13))
            class Data:
                room_ids=["Area_3/test"];room_cache_root=str(root);indices=np.asarray([0,1])
                def get_data_name(self,i):return "room"
                def __getitem__(self,i):return dict(segment=labels,fragment_list=[dict(index=self.indices)])
            data=Data()
            with self.assertRaises(ValueError):summarize_predictions(cfg,data)
            self.assertFalse((root/"metrics.json").exists())
            data.indices=np.asarray([0,1,1,2])
            with self.assertRaises(ValueError):summarize_predictions(cfg,data)
            data.indices=np.asarray([2,0,1]);result=summarize_predictions(cfg,data)
            self.assertEqual(result["evaluated_points"],3)
            self.assertEqual(result["overall_accuracy"],1.)
            self.assertEqual(result["miou_present"],1.)
            self.assertAlmostEqual(result["miou_13"],3/13)
            direct=root/"Area_3/test";direct.parent.mkdir()
            source.rename(direct)
            self.assertEqual(summarize_predictions(cfg,data)["evaluated_points"],3)

class RuntimeBootstrapTest(unittest.TestCase):
    def test_bootstrap_rejects_revision_drift_and_tracked_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer = root / "pointcept/engines/train.py"
            trainer.parent.mkdir(parents=True)
            trainer.write_text("# fake trainer for bootstrap contract")
            with patch("ditr_dgcnn.runtime.subprocess.check_output", return_value="wrong\n"):
                with self.assertRaisesRegex(ValueError, "Expected DITR revision"):
                    bootstrap(root)
            with patch("ditr_dgcnn.runtime.subprocess.check_output",
                       side_effect=[DITR_REVISION + "\n", " M pointcept/engines/train.py\n"]):
                with self.assertRaisesRegex(ValueError, "tracked edits"):
                    bootstrap(root)
            with patch.dict(os.environ), patch.object(sys, "path", sys.path.copy()), \
                 patch("ditr_dgcnn.runtime.subprocess.check_output",
                       side_effect=[DITR_REVISION + "\n", ""]):
                self.assertEqual(bootstrap(root), root.resolve())
                self.assertEqual(os.environ["DITR_ROOT"], str(root))
                self.assertEqual(sys.path[0], str(root))

    def test_help_works_without_official_checkout(self):
        env = dict(os.environ)
        env.pop("DITR_ROOT", None)
        with tempfile.TemporaryDirectory() as tmp:
            for arguments in (["--help"], ["train", "--help"], ["test", "--help"]):
                result = subprocess.run([sys.executable, "-m", "ditr_dgcnn", *arguments],
                                        env=env, cwd=tmp, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--config-file", result.stdout)
                self.assertIn("--ditr-root", result.stdout)

    def test_invalid_worker_count_and_epoch_ratio_fail_early(self):
        cfg = NS(num_worker=1, epoch=2, eval_epoch=2)
        validate_runtime_config(cfg)
        for value in (0, -1, False, 1.5):
            cfg.num_worker = value
            with self.assertRaisesRegex(ValueError, "num_worker"):
                validate_runtime_config(cfg)
        cfg.num_worker = None  # upstream chooses the CPU count
        validate_runtime_config(cfg)
        cfg.epoch = 3
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_runtime_config(cfg)
        cfg.epoch = 0
        with self.assertRaisesRegex(ValueError, "positive integers"):
            validate_runtime_config(cfg)

    def test_fresh_training_rejects_full_checkpoint_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = NS(save_path=tmp, resume=False, weight="other-model.pth")
            with self.assertRaisesRegex(ValueError, "Fresh training requires weight=None"):
                validate_run_paths("train", cfg)
            cfg.weight = None
            self.assertIsNone(validate_run_paths("train", cfg))

    def test_evaluation_refuses_stale_prediction_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = NS(save_path=tmp)
            self.assertIsNone(validate_run_paths("test", cfg))
            (Path(tmp) / "result").mkdir()
            with self.assertRaisesRegex(FileExistsError, "stale prediction"):
                validate_run_paths("test", cfg)


if __name__ == "__main__":
    unittest.main()
