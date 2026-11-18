"""CPU tests for paired diagnostics and checkpoint/data identity guards."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnose_graph_recompute as diagnostic
from baseline import common


class RecomputeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="graph-recompute-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(patch.stopall)
        patch.object(common, "NAS_ROOT", self.root).start()
        torch.manual_seed(7)
        self.original = diagnostic.DGCNNSeg(k=3, emb_dims=16).eval()
        self.model = diagnostic.DGCNNSegWithGraphPolicy(k=3, emb_dims=16).eval()
        self.model.load_state_dict(self.original.state_dict(), strict=True)
        rng = np.random.default_rng(2)
        self.features = rng.random((16, 6), dtype=np.float32)
        self.labels = np.arange(16) % 13

    def room(self, room_id="Area_1/office_1", n=35):
        directory = self.root / "cache" / "rooms" / room_id
        directory.mkdir(parents=True)
        rng = np.random.default_rng(3)
        arrays = {"xyz": rng.random((n, 3)).astype(np.float32),
                  "rgb": rng.integers(0, 256, (n, 3), dtype=np.uint8),
                  "labels": np.arange(n, dtype=np.int64) % 13, "instance": np.zeros(n, np.int32)}
        for name, array in arrays.items():
            np.save(directory / (name + ".npy"), array)
        meta = {"source": {"room_id": room_id, "source_root": str(self.root)}, "num_points": n,
                "objects": [], "remapped": {},
                "cache_sha256": {name + ".npy": diagnostic.sha256(directory / (name + ".npy")) for name in arrays}}
        diagnostic.write_json(directory / "metadata.json", meta)
        return directory

    def pilot(self):
        self.room()
        config = dict(kind="SYNTHETIC_SMOKE", data_root=str(self.root), cache_root=str(self.root / "cache"),
                      output_dir=str(self.root / "unused"), split_seed=0, seed=0, label_fraction=.25,
                      val_fraction=.2, num_points=16, block_size=1.5, voxel_size=0., batch_size=1,
                      epochs=1, steps_per_epoch=1, lr=.001, k=3, emb_dims=16, dropout=.5, device="cpu",
                      graph_mode="dynamic", geometry_k=4, rgb_noise_std=0., noise_seed=0, clean_graph_replay=False)
        diagnostic.write_json(self.root / "config.json", config)
        split = {key: config[key] for key in ("data_root", "kind", "split_seed", "val_fraction")}
        split.update(train_pool=["Area_1/office_2"], val=["Area_1/office_1"], test=["Area_5/office_1"])
        split_path = diagnostic.manifest_path(config)
        diagnostic.write_json(split_path, split)
        room = diagnostic.CachedRooms(self.root / "cache").get("Area_1/office_1")
        blocks = list(diagnostic.evaluation_blocks(room, 16, 1.5))
        selection = [{"room_id": "Area_1/office_1", "selected_blocks": 2,
                      "blocks": [{"evaluation_block_ordinal": i, "raw_point_indices": blocks[i][2].tolist()}
                                 for i in range(2)]}]
        diagnostic.write_json(self.root / "selection.json", selection)
        saved = {"model": self.original.state_dict(), "config": config, "epoch": 3,
                 "manifest_sha256": diagnostic.sha256(split_path), "kind": config["kind"]}
        torch.save(saved, self.root / "checkpoint.pt")
        args = diagnostic.parse_args(["--format", "pilot", "--checkpoint", str(self.root / "checkpoint.pt"),
                                      "--config", str(self.root / "config.json"), "--selection", str(self.root / "selection.json"),
                                      "--output", str(self.root / "result"), "--sigma", "0"])
        return args, saved

    def test_metrics_keep_both_denominators(self):
        confusion = np.zeros((13, 13), np.int64)
        confusion[0, 0], confusion[0, 1], confusion[1, 1] = 2, 1, 1
        result = diagnostic.metrics(confusion)
        self.assertEqual(result["point_accuracy"], .75)
        self.assertAlmostEqual(result["miou_present"], (2 / 3 + 1 / 2) / 2)
        self.assertAlmostEqual(result["miou13"], (2 / 3 + 1 / 2) / 13)
        self.assertEqual(result["miou_class_count"], 2)
        self.assertEqual(result["absent_classes"], list(range(2, 13)))

    def test_corruption_preserves_geometry_and_raw_id_noise(self):
        old = self.features.copy()
        noise = diagnostic.rgb_noise_for_room("Area_1/office_1", 16, 0)
        args = SimpleNamespace(corruption="gaussian", sigma=.1, brightness=1.)
        actual = diagnostic.corrupt_rgb(old, noise, args)
        ids = [9, 2, 15]
        partial = diagnostic.corrupt_rgb(old[ids], noise[ids], args)
        np.testing.assert_array_equal(actual[ids], partial)
        np.testing.assert_array_equal(actual[:, :3], old[:, :3])
        np.testing.assert_array_equal(self.features, old)
        np.testing.assert_array_equal(noise, diagnostic.rgb_noise_for_room("Area_1/office_1", 16, 0))
        args.corruption, args.brightness = "brightness", 1.4
        bright = diagnostic.corrupt_rgb(old, None, args)
        np.testing.assert_array_equal(bright[:, 3:], np.clip(old[:, 3:] * 1.4, 0., 1.))

    def test_noop_and_corrupted_invariants(self):
        x = diagnostic.to_model_input(self.features)
        for sigma in (0., .1):
            args = SimpleNamespace(corruption="gaussian", sigma=sigma)
            noisy = diagnostic.corrupt_rgb(self.features, np.random.default_rng(5).normal(size=(16, 3)), args)
            confusion, overlap, checks, transitions = diagnostic.diagnose_block(
                self.model, self.original, x, diagnostic.to_model_input(noisy), self.labels, atol=1e-6, rtol=1e-5)
            self.assertTrue(all(matrix.sum() == 16 for matrix in confusion.values()))
            self.assertEqual(overlap["clean_vs_noisy_layer1"], 1.)
            self.assertEqual(sum(transitions["all"].values()), 16)
            self.assertEqual(sum(transitions["g3_changed"].values()), transitions["g3_changed_points"])
            if sigma == 0:
                self.assertTrue(all(value == 0 for value in checks.values()))
                self.assertTrue(all(value == 1 for value in overlap.values()))
                self.assertTrue(all(np.array_equal(confusion["clean"], matrix) for matrix in confusion.values()))

    def test_original_model_mismatch_fails(self):
        with torch.no_grad():
            self.original.classifier.bias.add_(1.)
        x = diagnostic.to_model_input(self.features)
        with self.assertRaisesRegex(ValueError, "Logit invariant"):
            diagnostic.diagnose_block(self.model, self.original, x, x, self.labels, atol=1e-6, rtol=1e-5)

    def test_nonfinite_logits_fail(self):
        with torch.no_grad():
            self.model.classifier.bias.fill_(float("nan"))
        x = diagnostic.to_model_input(self.features)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            diagnostic.diagnose_block(self.model, self.original, x, x, self.labels, atol=1e-6, rtol=1e-5)

    def test_pilot_end_to_end_and_no_overwrite(self):
        args, _ = self.pilot()
        result = diagnostic.run(args)
        self.assertEqual(result["counted_points"], 32)
        self.assertEqual(result["rooms"], 1)
        self.assertEqual(len(result["blocks"]), 2)
        self.assertEqual(result["primary"]["delta"], 0.)
        for condition in diagnostic.CONDITIONS:
            reconstructed = sum(np.asarray(row["metrics"][condition]["confusion"]) for row in result["blocks"])
            np.testing.assert_array_equal(reconstructed, result["metrics"][condition]["confusion"])
        self.assertEqual(json.loads((args.output / "results.json").read_text()), result)
        with self.assertRaises(FileExistsError):
            diagnostic.run(args)

    def test_pilot_config_and_checkpoint_manifest_mismatch(self):
        args, saved = self.pilot()
        saved["manifest_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            diagnostic.pilot_inputs(args, saved)
        saved["manifest_sha256"] = diagnostic.sha256(diagnostic.manifest_path(saved["config"]))
        saved["config"] = {**saved["config"], "k": 4}
        with self.assertRaisesRegex(ValueError, "Checkpoint/config mismatch"):
            diagnostic.pilot_inputs(args, saved)

    def test_pilot_changed_selection_fails(self):
        args, saved = self.pilot()
        selection = json.loads(args.selection.read_text())
        selection[0]["blocks"][0]["raw_point_indices"][0] = -1
        diagnostic.write_json(args.selection, selection)
        with self.assertRaisesRegex(ValueError, "raw IDs"):
            list(diagnostic.pilot_inputs(args, saved)[2])

    def test_pilot_cache_hash_mismatch_fails_without_rebuilding(self):
        args, saved = self.pilot()
        path = self.root / "cache/rooms/Area_1/office_1/rgb.npy"
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            list(diagnostic.pilot_inputs(args, saved)[2])

    def test_pilot_rejects_padding(self):
        args, saved = self.pilot()
        room = diagnostic.CachedRooms(self.root / "cache").get("Area_1/office_1")
        blocks = list(diagnostic.evaluation_blocks(room, 16, 1.5))
        selection = [{"room_id": "Area_1/office_1", "selected_blocks": 1,
                      "blocks": [{"evaluation_block_ordinal": 2, "raw_point_indices": blocks[2][2].tolist()}]}]
        diagnostic.write_json(args.selection, selection)
        with self.assertRaisesRegex(ValueError, "full-block identity"):
            list(diagnostic.pilot_inputs(args, saved)[2])

    def test_checkpoint_load_is_strict(self):
        args, saved = self.pilot()
        saved["model"].pop("classifier.bias")
        torch.save(saved, args.checkpoint)
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            diagnostic.run(args)

    def test_format_inputs_cannot_mix(self):
        with self.assertRaises(SystemExit):
            diagnostic.parse_args(["--format", "pilot", "--checkpoint", "a", "--output", "b",
                                   "--config", "c", "--selection", "d", "--split", "e"])

    def test_ditr_loader_preserves_full_split_and_fragment_order(self):
        try:
            from ditr_dgcnn.data import S3DISRoomFragments
        except ImportError as error:
            self.skipTest(f"Official DITR runtime unavailable: {error}")
        self.room("Area_5/office_1")
        all_rooms = ["Area_5/office_1", "Area_5/office_2"]
        split_path = self.root / "ditr-split.json"
        diagnostic.write_json(split_path, {"train_pool": ["Area_1/office_1"], "val": ["Area_1/office_2"], "test": all_rooms})
        test = dict(type="S3DISRoomFragments", room_cache_root=str(self.root / "cache"), rooms=all_rooms,
                    split_path=str(split_path), max_points=16, seed=0, split="test")
        model = dict(type="CachedDGCNNSegmentor", in_channels=6, num_classes=13, k=3, emb_dims=16, dropout=.5)
        config_path = self.root / "config.py"
        config_path.write_text(f"data = {dict(test=test)!r}\nmodel = {model!r}\n")
        settings_path = self.root / "settings.json"
        settings = dict(stage="finetune", source_root=str(self.root / "cache"), split_path=str(split_path),
                        split_sha256=diagnostic.sha256(split_path), settings=dict(EVAL_MAX_POINTS=16, SEED=0))
        diagnostic.write_json(settings_path, settings)
        args = SimpleNamespace(training_config=config_path, settings=settings_path, source_root=self.root / "cache",
                               split=split_path, rooms=["Area_5/office_1"], blocks_per_room=2)
        saved = {"state_dict": {"student." + key: value for key, value in self.original.state_dict().items()}}
        with patch("ditr_dgcnn.data.S3DISRoomFragments", wraps=S3DISRoomFragments) as constructor:
            model_args, state, selected, _ = diagnostic.ditr_inputs(args, saved)
            blocks = list(selected)
        self.assertEqual(constructor.call_args.kwargs["rooms"], all_rooms)
        self.assertEqual(constructor.call_args.kwargs["split"], "test")
        self.assertEqual(len(blocks), 2)
        self.assertEqual([row[1] for row in blocks], [0, 1])
        self.assertEqual(set(state), set(self.original.state_dict()))
        self.assertEqual(model_args["k"], 3)
        direct = S3DISRoomFragments(**{key: value for key, value in test.items() if key != "type"})[0]
        for block, fragment in zip(blocks, direct["fragment_list"]):
            np.testing.assert_array_equal(block[2], fragment["feat"].numpy())
            np.testing.assert_array_equal(block[3], direct["segment"][fragment["index"].numpy()])
            np.testing.assert_array_equal(block[4], fragment["point_ids"].numpy())
        checkpoint = self.root / "ditr.pt"
        torch.save(saved, checkpoint)
        command = diagnostic.parse_args(["--format", "ditr", "--checkpoint", str(checkpoint),
                                         "--training-config", str(config_path), "--settings", str(settings_path),
                                         "--source-root", str(self.root / "cache"), "--split", str(split_path),
                                         "--rooms", "Area_5/office_1", "--output", str(self.root / "ditr-result"),
                                         "--sigma", "0"])
        result = diagnostic.run(command)
        self.assertEqual(result["counted_points"], 32)
        self.assertEqual(result["primary"]["delta"], 0.)
        args.blocks_per_room = 3
        with self.assertRaisesRegex(ValueError, "Too few full"):
            list(diagnostic.ditr_inputs(args, saved)[2])
        saved["state_dict"]["bad_prefix"] = torch.tensor(0)
        with self.assertRaisesRegex(ValueError, "only student"):
            diagnostic.ditr_inputs(args, saved)


if __name__ == "__main__":
    unittest.main()
