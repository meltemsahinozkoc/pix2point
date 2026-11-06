"""Optional official PT-v3m1 adapter at runtime.DITR_REVISION.

Voxelize by deterministic XYZRGB means, run the actual decoder, gather through
its original voxel rows and our inverse map to every original sampled point.
"""
import importlib
import sys
import types
from pathlib import Path
import torch
from torch import nn
from .runtime import DITR_REVISION


class PTv3Encoder(nn.Module):
    out_dim = 256

    def __init__(self, grid_size=.02):
        super().__init__()
        import pointcept
        root = Path(pointcept.__file__).parent
        # Do not eagerly import unrelated image/language backbones.
        for name in ('point_transformer_v3', 'point_prompt_training'):
            full = 'pointcept.models.' + name
            if full not in sys.modules:
                package = types.ModuleType(full)
                package.__path__ = [str(root/'models'/name)]
                sys.modules[full] = package
        prompt = sys.modules['pointcept.models.point_prompt_training']
        prompt.PDNorm = importlib.import_module('pointcept.models.point_prompt_training.prompt_driven_normalization').PDNorm
        official = importlib.import_module('pointcept.models.point_transformer_v3.point_transformer_v3m1_base')
        self.backbone = official.PointTransformerV3(in_channels=6, cls_mode=False,
            order=('z','z-trans','hilbert','hilbert-trans'), shuffle_orders=False,
            enable_flash=False, enc_patch_size=(1024,)*5, dec_patch_size=(1024,)*4)
        self.projection = nn.Linear(64,256)
        self.grid_size = grid_size

    def config(self):
        return dict(backbone='official-PT-v3m1', revision=DITR_REVISION, grid_size=self.grid_size,
                    inputs='XYZRGB', out_dim=256, voxel_reduction='mean', flash=False, shuffle_orders=False)

    def forward(self, x):
        b,c,n = x.shape
        flat = x.transpose(1,2).reshape(-1,c)
        coord = flat[:,:3]
        grid = torch.floor((coord.reshape(b,n,3)-coord.reshape(b,n,3).amin(1,keepdim=True))/self.grid_size).long().reshape(-1,3)
        batch = torch.arange(b,device=x.device).repeat_interleave(n)
        keys = torch.cat([batch[:,None],grid],1)
        unique,inverse,counts = torch.unique(keys,dim=0,sorted=True,return_inverse=True,return_counts=True)
        features = flat.new_zeros(len(unique),6).index_add_(0,inverse,flat)/counts[:,None]
        offsets = torch.bincount(unique[:,0],minlength=b).cumsum(0).int()
        point = self.backbone(dict(coord=features[:,:3], feat=features, grid_coord=unique[:,1:].int(),offset=offsets))
        if point.feat.shape != (len(unique),64) or not torch.equal(point.grid_coord,unique[:,1:].int()):
            raise RuntimeError('PTv3 decoder did not restore original voxel order')
        return self.projection(point.feat)[inverse].reshape(b,n,256).transpose(1,2).contiguous()


class PTv3Student(nn.Module):
    def __init__(self, segmentation=False, dropout=.5):
        super().__init__()
        self.encoder = PTv3Encoder()
        if segmentation:
            self.classifier = nn.Sequential(nn.Dropout(dropout),nn.Conv1d(256,13,1))
        else:
            self.projector = nn.Conv1d(256,384,1)

    def forward(self,x,return_embedding=False):
        embedding = self.encoder(x)
        head = self.classifier if hasattr(self,'classifier') else self.projector
        output = head(embedding)
        return (output,embedding) if return_embedding else output
