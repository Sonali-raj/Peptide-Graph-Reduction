"""End-to-end CPU test of four reducers and sixteen model jobs."""
import subprocess,sys,tempfile
from pathlib import Path
import torch
from torch_geometric.data import Data
root=Path(tempfile.mkdtemp(prefix='camp_toy_'))
for split in ('train','val','test'):
    folder=root/'data'/split;folder.mkdir(parents=True)
    for i in range(8):
        n=4+i%3; src=torch.arange(n-1);dst=src+1
        edges=torch.stack([torch.cat([src,dst]),torch.cat([dst,src])])
        g=Data(x=torch.zeros(n,9,dtype=torch.long),edge_index=edges,edge_attr=torch.zeros(edges.size(1),3,dtype=torch.long),y=torch.tensor([float(i%2)]),prot_emb=torch.randn(1,1024))
        torch.save(g,folder/f'{i}.pt')
subprocess.run([sys.executable,str(Path(__file__).with_name('launch.py')),'--data-dir',str(root/'data'),'--out',str(root/'results'),'--cpu-test','--smoke-test'],check=True)
assert len(list((root/'results').glob('*/*/results.json')))==16
print('PASS: 4 condensation stages + 16 model jobs',root)
