from types import SimpleNamespace
import copy
import unittest
from unittest.mock import patch
import torch
from pointcept.engines.train import Trainer
from ditr_dgcnn.trainer import CachedTrainer


class CountingStudent(torch.nn.Module):
    is_distillation=True
    def __init__(self):
        super().__init__()
        self.bn=torch.nn.BatchNorm1d(6)
        self.calls=0
    def forward(self, data):
        self.calls+=1
        return {"loss":self.bn(data["feat"]).sum()}


class TrainerSkipTests(unittest.TestCase):
    def trainer(self, valid):
        trainer=object.__new__(CachedTrainer)
        trainer.model=CountingStudent()
        trainer.optimizer=torch.optim.AdamW(trainer.model.parameters(),lr=.1,weight_decay=.1)
        trainer.scheduler=torch.optim.lr_scheduler.StepLR(trainer.optimizer,step_size=1)
        trainer.skipped_batches=0
        trainer.comm_info={"input_dict":{"feat":torch.randn(4,6),"valid_mask":torch.full((4,),valid,dtype=torch.bool)}}
        return trainer

    def test_zero_valid_preserves_parameters_buffers_optimizer_scheduler(self):
        trainer=self.trainer(False)
        before={k:v.clone() for k,v in trainer.model.state_dict().items()}
        optimizer_before=copy.deepcopy(trainer.optimizer.state_dict())
        scheduler_before=copy.deepcopy(trainer.scheduler.state_dict())
        for p in trainer.model.parameters():
            p.grad=torch.ones_like(p)
        with patch.object(Trainer,"run_step",side_effect=AssertionError("must skip official step")):
            trainer.run_step()
        self.assertEqual(trainer.model.calls,0)
        self.assertEqual(trainer.skipped_batches,1)
        self.assertEqual(trainer.optimizer.state_dict(),optimizer_before)
        self.assertEqual(trainer.scheduler.state_dict(),scheduler_before)
        for key,value in trainer.model.state_dict().items():
            self.assertTrue(torch.equal(value,before[key]))
        self.assertTrue(all(p.grad is None for p in trainer.model.parameters()))
        self.assertEqual(trainer.comm_info["model_output_dict"]["skipped_batch"].item(),1)

    def test_valid_batch_delegates_to_official_trainer(self):
        trainer=self.trainer(True)
        def original(instance):
            instance.comm_info["model_output_dict"]={"loss":torch.tensor(1.)}
        with patch.object(Trainer,"run_step",autospec=True,side_effect=original) as call:
            trainer.run_step()
        call.assert_called_once_with(trainer)
        self.assertEqual(trainer.skipped_batches,0)
        self.assertEqual(trainer.comm_info["model_output_dict"]["skipped_batch"].item(),0)

    def test_segmentation_does_not_skip_points_without_teacher(self):
        trainer=self.trainer(False)
        trainer.model.is_distillation=False
        def original(instance):
            instance.comm_info["model_output_dict"]={"loss":torch.tensor(1.)}
        with patch.object(Trainer,"run_step",autospec=True,side_effect=original) as call:
            trainer.run_step()
        call.assert_called_once_with(trainer)
        self.assertEqual(trainer.skipped_batches,0)

    def test_multi_gpu_and_mix3d_rejected(self):
        with patch("ditr_dgcnn.trainer.comm.get_world_size",return_value=2):
            with self.assertRaisesRegex(ValueError,"one GPU"):
                CachedTrainer(SimpleNamespace(mix_prob=0))
        with patch("ditr_dgcnn.trainer.comm.get_world_size",return_value=1):
            with self.assertRaisesRegex(ValueError,"mix_prob=0"):
                CachedTrainer(SimpleNamespace(mix_prob=.5))


if __name__=="__main__":
    unittest.main()


def test_epoch_resume_preserves_shuffle_and_model_rng():
    from torch.utils.data import DataLoader, TensorDataset

    def make_trainer():
        instance = object.__new__(CachedTrainer)
        dataset = TensorDataset(torch.arange(12))
        dataset.deterministic_epoch = True
        instance.train_loader = DataLoader(dataset, batch_size=3, shuffle=True,
                                          num_workers=1, persistent_workers=True)
        instance.start_epoch = 1
        instance.cfg = SimpleNamespace(resume=True)
        return instance

    torch.manual_seed(7)
    uninterrupted = make_trainer()
    list(uninterrupted.train_loader)
    checkpoint_rng = torch.get_rng_state()
    expected = list(uninterrupted.train_loader)
    expected_model_rng = torch.rand(5)
    resumed = make_trainer()
    torch.set_rng_state(checkpoint_rng)
    with patch.object(Trainer, 'before_train'):
        resumed.before_train()
    actual = list(resumed.train_loader)
    actual_model_rng = torch.rand(5)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    torch.testing.assert_close(actual_model_rng, expected_model_rng, rtol=0, atol=0)
