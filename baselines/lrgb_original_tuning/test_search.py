"""Test real search dispatch and validation-only winner selection without CUDA."""
import json,tempfile,sys,threading
from pathlib import Path
from unittest.mock import patch
import tune_lrgb as t
import tuned_core as core
seen=[];evaluated=[];active=0;peak=0;done=0;guard=threading.Lock();barrier=threading.Barrier(4)
def arg(command,key):return command[command.index(key)+1]
class Process:
    def __init__(self,command,**kwargs):
        global active,peak
        self.command=command;self.pid=12345
        with guard:
            seen.append(command);active+=1;peak=max(peak,active);self.first=len(seen)<=4
    def wait(self):
        global active,done
        if self.first:barrier.wait(timeout=5)
        command=self.command;out=Path(arg(command,'--out'));model=command[command.index('--fit')+2]
        assert '--validation-only' in command and '--evaluate-only' not in command
        name=out.name;score={'deep8':.6,'atom_bce6':.85,'atom_bce8':.9,'atom_sqrt6':.95}[name]
        f=out/'LRGB'/model;f.mkdir(parents=True,exist_ok=True)
        core.atomic_json(dict(best_val_AP=score,best_epoch=5,training_minutes=1),f/'results.json')
        with guard:active-=1;done+=1
        return 0
def evaluate(command,**kwargs):
    assert done==20,'Test evaluation began before search completed'
    out=Path(arg(command,'--out'));model=command[command.index('--fit')+2]
    assert '--evaluate-only' in command and out.name=='atom_sqrt6'
    evaluated.append(model)
    core.atomic_json(dict(best_epoch=5,training_minutes=1,test={'mAP':.7}),out/'LRGB'/model/'test_results.json')
    return 0
with tempfile.TemporaryDirectory() as d:
    root=Path(d);base=root/'base';prep=base/'prepared';prep.mkdir(parents=True)
    for name in ('LRGB.pt','LRGB_prot.pt','LRGB_rwse.pt'):(prep/name).touch()
    for model in core.MODELS:
        core.atomic_json(dict(best_val_AP=.8,best_epoch=1,training_minutes=1,test={'mAP':.72}),base/'LRGB'/model/'results.json')
    out=root/'tuning'
    with patch.object(sys,'argv',['tune_lrgb.py','--baseline',str(base),'--out',str(out)]),patch.object(core,'gpu_devices',return_value=[(i,f'GPU-fake-{i}') for i in range(4)]),patch.object(t.subprocess,'run'),patch.object(t.subprocess,'Popen',Process),patch.object(t.subprocess,'call',evaluate):t.main()
    assert len(seen)==20 and len(evaluated)==5 and peak==4
    winners=json.loads((out/'winners.json').read_text())
    assert all(w['trial']=='atom_sqrt6' for w in winners.values())
    # A worse validation trial must lose regardless of any reported test value.
    args=type('Args',(),dict(models=['gcn'],out=out,baseline=base))()
    for c in t.configs('gcn'):
        core.atomic_json(dict(best_val_AP=.7,test={'mAP':1.}),t.folder(args,'gcn',c)/'LRGB/gcn/results.json')
    assert t.select_winners(args)['gcn']['trial']=='existing_baseline'
print('PASS: 20 validation trials, 4 GPU slots, 5 winner tests, no test-based selection')
