import hashlib
import json
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F
from ditr_dgcnn.model import CachedDGCNNDistiller, CachedDGCNNSegmentor
from ditr_dgcnn._vendor import models as vendor


class ModelAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        self.data = {"feat": torch.randn(16,6), "offset": torch.tensor([8,16]),
                     "teacher_features": torch.randn(16,384),
                     "valid_mask": torch.ones(16,dtype=torch.bool)}

    def test_masked_official_cosine_and_input_order(self):
        model=CachedDGCNNDistiller(k=4,emb_dims=32).eval()
        valid=self.data["valid_mask"]
        valid[::2]=False
        self.data["teacher_features"][~valid]=torch.nan
        output=model(self.data)
        x=self.data["feat"].reshape(2,8,6).transpose(1,2)
        prediction=model.student(x).transpose(1,2).reshape(16,384)
        expected=(1-F.cosine_similarity(prediction[valid],self.data["teacher_features"][valid],dim=1)).mean()
        torch.testing.assert_close(output["loss"],expected)
        self.assertEqual(output["valid_points"].item(),8)
        self.assertTrue(all(key.startswith("student.") for key in model.state_dict()))

    def test_zero_valid_returns_graph_connected_zero(self):
        model=CachedDGCNNDistiller(k=4,emb_dims=32)
        self.data["valid_mask"].zero_()
        self.data["teacher_features"].fill_(torch.nan)
        result=model(self.data)
        self.assertEqual(result["loss"].item(),0)
        result["loss"].backward()
        self.assertTrue(all(p.grad is not None and torch.count_nonzero(p.grad)==0 for p in model.parameters()))

    def test_bad_offsets_and_short_training_samples_rejected(self):
        model=CachedDGCNNSegmentor(k=4,emb_dims=32)
        for offset in [torch.tensor([6,16]),torch.tensor([8,15]),torch.tensor([8.,16.])]:
            with self.subTest(offset=offset),self.assertRaises(ValueError):
                model({"feat":self.data["feat"],"offset":offset})
        with self.assertRaisesRegex(ValueError,"N >= k"):
            model({"feat":torch.randn(2,6),"offset":torch.tensor([2])})

    def test_short_eval_fragment_returns_only_original_logits(self):
        model=CachedDGCNNSegmentor(k=4,emb_dims=32).eval()
        for n in (1,3,4,9):
            output=model({"feat":torch.randn(n,6),"offset":torch.tensor([n])})
            self.assertEqual(output["seg_logits"].shape,(n,13))
            self.assertTrue(torch.isfinite(output["seg_logits"]).all())
        self.assertEqual(model.student.encoder.k,4)

    def test_segmentation_loss_and_eval_contract(self):
        model=CachedDGCNNSegmentor(k=4,emb_dims=32)
        inputs={"feat":self.data["feat"],"offset":self.data["offset"],"segment":torch.arange(16)%13}
        result=model(inputs)
        self.assertEqual(set(result),{"loss"})
        self.assertTrue(torch.isfinite(result["loss"]))
        model.eval()
        result=model(inputs)
        self.assertEqual(set(result),{"loss","seg_logits"})
        inputs["segment"].fill_(-1)
        self.assertEqual(model(inputs)["loss"].item(),0)

    def test_vendor_files_match_manifest(self):
        root=Path(vendor.__file__).parent
        manifest=json.loads((root/"SOURCES.json").read_text())
        self.assertEqual(manifest["revision"],"259b741f3dc628ec3f57980e3d44384c064caebc")
        for item in manifest["files"]:
            self.assertEqual(hashlib.sha256((root/item["path"]).read_bytes()).hexdigest(),item["sha256"])


if __name__=="__main__":
    unittest.main()
