import json,time
from pathlib import Path
import torch
from options import parser,set_seed
from lrgb_condensation.condense import run_condensation
from lrgb_condensation.train import train_one
p=parser(); p.add_argument('--phase',choices=['condense','train'],required=True); p.add_argument('--prepared',type=Path,required=True)
a=p.parse_args(); set_seed(a.seed); torch.set_num_threads(2)
splits=torch.load(a.prepared,map_location='cpu',weights_only=False)
out=a.out_root/a.method; out.mkdir(parents=True,exist_ok=True)
device=torch.device(a.device)
if a.phase=='condense':
    start=time.perf_counter()
    graphs,history,stats=run_condensation(a.method,splits['train'],a.ratio,a,device)
    stats.update(seconds=time.perf_counter()-start,ratio_definition='condensed training total nodes / original training total nodes',protocol='condensed train; original validation; original test',implementation='custom adaptation from uploaded LRGB suite; not official method reproduction')
    stats['worker_settings']={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    torch.save(graphs,out/'condensed.pt')
    (out/'manifest.json').write_text(json.dumps(stats,indent=2))
    (out/'condensation_history.json').write_text(json.dumps(history,indent=2))
else:
    for name in a.models:
        graphs=torch.load(out/'condensed.pt',map_location='cpu',weights_only=False)
        result=train_one(name,graphs,splits['val'],splits['test'],a,out/name,device)
        print('TEST',name,result['test'],flush=True)
