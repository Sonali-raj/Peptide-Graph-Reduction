#!/usr/bin/env python3
"""One job per available GPU; all 16 evaluations queued after dependencies."""
import argparse,csv,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--data-dir',type=Path,required=True)
p.add_argument('--prott5-cache',type=Path)
p.add_argument('--gpus',default='auto',help='auto or comma-separated physical GPU indices')
p.add_argument('--out',type=Path,default=Path('runs/camp_r0p5_s42'))
p.add_argument('--ratio',type=float,default=.5)
p.add_argument('--models',nargs='+',choices=['GCN','GAT','GINE','ProtT5_GINE'],default=['GCN','GAT','GINE','ProtT5_GINE'])
p.add_argument('--smoke-test',action='store_true')
p.add_argument('--epochs',type=int,default=100)
p.add_argument('--batch-size',type=int,default=32)
p.add_argument('--condense-batch-size',type=int,default=8)
p.add_argument('--condense-steps',type=int,default=200)
p.add_argument('--cpu-test',action='store_true',help='For small verification only')
a=p.parse_args()
if not 0<a.ratio<1: p.error('ratio must be between 0 and 1')
a.data_dir=a.data_dir.resolve(); a.out=a.out.resolve()
if a.out.exists(): p.error(f'Output already exists: {a.out}. Use a new --out directory.')

def available_gpus():
    r=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
    good=[]
    for line in r.stdout.splitlines():
        try:
            i,mem,util=[int(x.strip()) for x in line.split(',')]
            if mem<800 and util<10: good.append(str(i))
        except ValueError: pass
    return good
if a.cpu_test: gpus=['cpu']
else:
    free=available_gpus()
    gpus=free if a.gpus=='auto' else a.gpus.split(',')
    if not gpus or any(g not in free for g in gpus): p.error(f'Available idle GPUs: {free}. Requested GPUs must be idle and healthy.')
    # Verify actual CUDA execution per physical device before preprocessing.
    for gpu in gpus:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
        subprocess.run([sys.executable,'-c','import torch; x=torch.ones(1,device="cuda"); print(x.item())'],env=env,check=True)
from camp_data import prepare
import torch
splits=prepare(a.data_dir,a.prott5_cache,'ProtT5_GINE' in a.models)
print('Full split sizes:',{k:len(v) for k,v in splits.items()},flush=True)
if a.smoke_test:
    for key,graphs in splits.items():
        splits[key]=[g for label in (0.,1.) for g in [x for x in graphs if x.y.item()==label][:4]]
a.out.mkdir(parents=True); (a.out/'logs').mkdir()
prepared=a.out/'prepared.pt'; torch.save(splits,prepared)
(a.out/'config.json').write_text(json.dumps({**vars(a),'data_dir':str(a.data_dir),'out':str(a.out),'prott5_cache':str(a.prott5_cache),'gpu_ids':gpus},indent=2))
methods=['doscond','kidd','sgdc','mirage']
queue=[(m,'condense',None) for m in methods]; running={}; failed=[]; completed=[]
script=Path(__file__).with_name('run_camp.py')
base=['--prepared',str(prepared),'--out-root',str(a.out),'--ratio',str(a.ratio),'--batch-size',str(a.batch_size),'--eval-batch-size',str(a.batch_size),'--condense-batch-size',str(a.condense_batch_size),'--kernel-synthetic-samples','16','--kernel-real-samples','64','--epochs',str(2 if a.smoke_test else a.epochs),'--condense-steps',str(2 if a.smoke_test else a.condense_steps),'--ssl-steps',str(2 if a.smoke_test else a.condense_steps)]
def summary():
    rows=[]
    for path in sorted(a.out.glob('*/*/results.json')):
        result=json.loads(path.read_text()); stat=json.loads((path.parent.parent/'manifest.json').read_text())
        rows.append({'method':path.parent.parent.name,'model':result['model'],'best_epoch':result['best_epoch'],'val_auprc':result['validation']['mean_auprc'],**{'test_'+k:v for k,v in result['test'].items()},'training_seconds':result['training_seconds'],'condensation_seconds':stat['seconds'],'achieved_node_ratio':stat['achieved_node_ratio']})
    if rows:
        with (a.out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
try:
    while queue or running:
        for gpu in gpus:
            if gpu in running or not queue: continue
            # Re-check externally occupied devices before starting each new job.
            if gpu!='cpu' and gpu not in available_gpus(): continue
            method,phase,model=queue.pop(0)
            tag=f'{method}_{phase}_{model or "build"}'
            log=(a.out/'logs'/f'{tag}.log').open('w')
            env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='' if gpu=='cpu' else gpu)
            cmd=[sys.executable,'-u',str(script),*base,'--method',method,'--phase',phase,'--device','cpu' if gpu=='cpu' else 'cuda:0']
            if model: cmd+=['--models',model]
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            running[gpu]=(proc,log,method,phase,model,tag)
            print(f'START GPU {gpu}: {tag}',flush=True)
        for gpu,item in list(running.items()):
            proc,log,method,phase,model,tag=item
            status=proc.poll()
            if status is None: continue
            log.close(); del running[gpu]
            if status:
                failed.append(tag); print(f'FAILED {tag}; see logs/{tag}.log',flush=True)
            else:
                completed.append(tag); print(f'DONE {tag}',flush=True)
                if phase=='condense': queue.extend((method,'train',name) for name in a.models)
                summary()
        time.sleep(2)
except KeyboardInterrupt:
    for proc,log,*_ in running.values(): proc.terminate(); log.close()
    raise
summary()
print(f'Completed {len(completed)} jobs; failed {failed}. Summary: {a.out}/summary.csv',flush=True)
sys.exit(1 if failed else 0)
