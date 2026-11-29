"""Keep official predictions/metrics; avoid a stalled worker/pinned-memory pipe."""
import os
import sys
from torch.utils.data import DataLoader
from ditr_dgcnn.runtime import bootstrap,main

bootstrap(os.environ['DITR_ROOT'])
from pointcept.engines.test import TesterBase

original=TesterBase.build_test_loader


def synchronous_loader(self):
    loader=original(self)
    self.logger.info('Evaluation transport: synchronous CPU loader; unchanged room fragments, sampler, model and metrics')
    return DataLoader(loader.dataset,batch_size=loader.batch_size,sampler=loader.sampler,
                      collate_fn=loader.collate_fn,num_workers=0,pin_memory=False)


TesterBase.build_test_loader=synchronous_loader
if __name__=='__main__':main(sys.argv[1:])
