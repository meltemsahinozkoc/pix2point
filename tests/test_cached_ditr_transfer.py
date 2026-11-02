from pathlib import Path
import tempfile
import hashlib
import json
from types import SimpleNamespace
import unittest
import torch
from ditr_dgcnn.model import CachedDGCNNDistiller,CachedDGCNNSegmentor
from ditr_dgcnn.checkpoint import save_encoder_checkpoint,load_encoder_checkpoint,CachedEncoderLoader


class EncoderTransferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        self.temp=tempfile.TemporaryDirectory(prefix="dgcnn-encoder-")
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"encoder.pth"

    def test_exact_encoder_buffers_embeddings_and_unchanged_classifier(self):
        source=CachedDGCNNDistiller(k=4,emb_dims=32)
        x=torch.randn(2,6,8)
        source.student(x)  # update BatchNorm buffers before saving
        source.eval()
        save_encoder_checkpoint(source,self.path,stage="distill")
        target=CachedDGCNNSegmentor(k=4,emb_dims=32).eval()
        classifier={k:v.clone() for k,v in target.student.classifier.state_dict().items()}
        result=load_encoder_checkpoint(target,self.path)
        self.assertEqual(result["meta"]["stage"],"distill")
        for key,value in source.student.encoder.state_dict().items():
            self.assertTrue(torch.equal(value,target.student.encoder.state_dict()[key]),key)
        with torch.inference_mode():
            self.assertTrue(torch.equal(source.student.encoder(x),target.student.encoder(x)))
        for key,value in classifier.items():
            self.assertTrue(torch.equal(value,target.student.classifier.state_dict()[key]))
        self.assertFalse(Path(str(self.path)+".tmp").exists())

    def test_hook_records_verified_actual_transfer_and_checks_digest(self):
        source=CachedDGCNNDistiller(k=4,emb_dims=32)
        save_encoder_checkpoint(source,self.path)
        target=CachedDGCNNSegmentor(k=4,emb_dims=32)
        output=Path(self.temp.name)/"run"
        digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
        hook=CachedEncoderLoader(self.path,expected_sha256=digest)
        hook.trainer=SimpleNamespace(model=target,cfg=SimpleNamespace(resume=False,save_path=str(output)),
                                     logger=SimpleNamespace(info=lambda text:None))
        hook.before_train()
        receipt=json.loads((output/"encoder_transfer.json").read_text())
        self.assertEqual(receipt["status"],"PASS")
        self.assertEqual(receipt["checkpoint_sha256"],digest)
        self.assertEqual(receipt["encoder_state_tensors"],len(source.student.encoder.state_dict()))
        self.assertEqual(receipt["encoder_state_tensors"],receipt["encoder_parameter_tensors"]+receipt["encoder_buffer_tensors"])
        self.assertTrue(receipt["encoder_tensors_and_buffers_equal"])
        self.assertTrue(receipt["classifier_unchanged"])
        hook.expected_sha256="0"*64
        with self.assertRaisesRegex(ValueError,"SHA256"):
            hook.before_train()
        hook.path=None
        with self.assertRaises(FileNotFoundError):
            hook.before_train()
        hook.trainer.cfg.resume=True
        hook.before_train()  # resume does not require pretraining checkpoint

    def test_configuration_and_missing_encoder_key_rejected(self):
        source=CachedDGCNNDistiller(k=4,emb_dims=32)
        save_encoder_checkpoint(source,self.path)
        with self.assertRaisesRegex(ValueError,"config mismatch"):
            load_encoder_checkpoint(CachedDGCNNSegmentor(k=5,emb_dims=32),self.path)
        checkpoint=torch.load(self.path,weights_only=True)
        checkpoint["encoder"].pop(next(iter(checkpoint["encoder"])))
        torch.save(checkpoint,self.path)
        with self.assertRaises(RuntimeError):
            load_encoder_checkpoint(CachedDGCNNSegmentor(k=4,emb_dims=32),self.path)


if __name__=="__main__":
    unittest.main()
