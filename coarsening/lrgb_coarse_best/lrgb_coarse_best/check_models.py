"""Workstation preflight: real saved coarse and original batches, all five models."""
import sys,json
from pathlib import Path
import torch
from torch_geometric.loader import DataLoader
from tuned_models import TunedNet
from rwse_helpers import GCNWithRWSE
plan=json.loads(Path(sys.argv[1]).read_text());method=sys.argv[2]
prepared=Path(sys.argv[1]).parent/method/'prepared'
torch.set_num_threads(2)
graphs=torch.load(prepared/'LRGB_graphs.pt',map_location='cpu',weights_only=False)['data']
rwgraphs=torch.load(prepared/'LRGB_rwse.pt',map_location='cpu',weights_only=False)['data']
for kind,c in plan['configs'].items():
    model=(GCNWithRWSE(c['hidden'],c['layers'],3,c['dropout'],outputs=10) if kind=='gcn_rwse' else TunedNet(kind,c['hidden'],c['layers'],c['dropout'],c['atom_encoding'],c['pool_mode'],outputs=10)).cuda()
    for split in ('train','val','test'):
        batch=next(iter(DataLoader((rwgraphs if kind=='gcn_rwse' else graphs)[split][:2],batch_size=2))).to('cuda:0')
        model.train(split=='train');model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(split=='train'):
            out=model(batch)
            if tuple(out.shape)!=(2,10) or not torch.isfinite(out).all():raise ValueError(f'{method}/{kind}/{split}: invalid logits')
            if split=='train':
                torch.nn.functional.binary_cross_entropy_with_logits(out,batch.y).backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
        print(f'PASS {method}/{kind}/{split}: shape=(2,10)',flush=True)
    del model;torch.cuda.empty_cache()
