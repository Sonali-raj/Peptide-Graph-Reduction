#!/usr/bin/env python3
"""Four-GPU LRGB validation search; test only the validation winner per model."""
import argparse,csv,json,os,subprocess,sys,fcntl
from pathlib import Path
from queue import Queue,Empty
from concurrent.futures import ThreadPoolExecutor
import tuned_core as core
HERE=Path(__file__).resolve().parent
TRIALS=[
 dict(name='deep8',hidden=128,layers=8,dropout=.2,lr=.0005,weight_decay=.0002,atom_encoding='linear',pool_mode='both',loss_weight='full',schedule='constant'),
 dict(name='atom_bce6',hidden=192,layers=6,dropout=.1,lr=.001,weight_decay=.0001,atom_encoding='categorical',pool_mode='mean',loss_weight='none',schedule='cosine'),
 dict(name='atom_bce8',hidden=192,layers=8,dropout=.2,lr=.0005,weight_decay=.0001,atom_encoding='categorical',pool_mode='mean',loss_weight='none',schedule='cosine'),
 dict(name='atom_sqrt6',hidden=256,layers=6,dropout=.2,lr=.0005,weight_decay=.0002,atom_encoding='categorical',pool_mode='both',loss_weight='sqrt',schedule='cosine'),
]
def configs(model):
    result=[]
    for trial in TRIALS:
        t=dict(trial)
        if t['name']=='deep8' and model in ('gcn','gat','gcn_rwse'):t['hidden']=192;t['dropout']=.35
        if model=='gcn_rwse':t['pool_mode']='mean';t['atom_encoding']='categorical'
        result.append(t)
    return result

def folder(args,m,t):return args.out/'trials'/m/t['name']

def cmd(args,m,t):
    command=[sys.executable,'-u',str(HERE/'tuned_core.py'),'--out',str(folder(args,m,t)),
             '--datasets','LRGB','--models',m,'--epochs',str(args.epochs),'--patience',str(args.patience),
             '--batch-size',str(args.batch_size),'--seed',str(args.seed),'--cpu-threads','2']
    for k,v in t.items():
        if k!='name':command+=['--'+k.replace('_','-'),str(v)]
    return command

def link_prepared(source,destination):
    destination.mkdir(parents=True,exist_ok=True);target=destination/'prepared'
    if target.exists():
        if target.resolve()!=source.resolve():raise ValueError('Prepared cache path mismatch; choose fresh --out')
    else:target.symlink_to(source.resolve(),target_is_directory=True)

def select_winners(args):
    chosen={}
    for m in args.models:
        candidates=[]
        baseline=args.baseline/'LRGB'/m/'results.json'
        if baseline.exists():
            r=json.loads(baseline.read_text())
            candidates.append(dict(model=m,trial='existing_baseline',validation_mAP=r['best_val_AP'],result_path=str(baseline),config=None))
        for t in configs(m):
            p=folder(args,m,t)/'LRGB'/m/'results.json'
            if p.exists():
                r=json.loads(p.read_text())
                candidates.append(dict(model=m,trial=t['name'],validation_mAP=r['best_val_AP'],result_path=str(p),config=t))
        if candidates:chosen[m]=max(candidates,key=lambda c:c['validation_mAP'])
    return chosen

def summary(args):
    path=args.out/'winners.json'
    if not path.exists():print('Winner selection pending');return
    rows=[]
    for m,w in json.loads(path.read_text()).items():
        result=Path(w['result_path']) if w['trial']=='existing_baseline' else Path(w['result_path']).with_name('test_results.json')
        if not result.exists():print(m,w['trial'],'winner test pending');continue
        r=json.loads(result.read_text());row=dict(model=m,selected_trial=w['trial'],validation_mAP=w['validation_mAP'],best_epoch=r['best_epoch'],training_minutes=r['training_minutes'])
        row.update({k:v for k,v in r['test'].items() if not isinstance(v,(list,dict))})
        row['test_result_path']=str(result);rows.append(row)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));target=args.out/'best_results.csv'
    with target.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    print(target.read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=HERE.parent/'original_baselines/runs/original_seed42')
    p.add_argument('--out',type=Path,default=HERE/'runs/lrgb_tuning_seed42')
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3])
    p.add_argument('--models',nargs='+',choices=core.MODELS,default=['prott5_gine','gcn','gat','gine','gcn_rwse'])
    p.add_argument('--epochs',type=int,default=350);p.add_argument('--patience',type=int,default=70)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--status',action='store_true');p.add_argument('--summarize',action='store_true')
    args=p.parse_args();args.out=args.out.resolve();args.baseline=args.baseline.resolve()
    if args.summarize:summary(args);return
    if args.status:
        for m in args.models:
            for t in configs(m):
                f=folder(args,m,t)/'LRGB'/m
                print(m,t['name'],'VALIDATION COMPLETE' if (f/'results.json').exists() else 'FAILED' if (folder(args,m,t)/'failure.json').exists() else 'pending/running')
        summary(args);return
    if len(set(args.gpus))!=len(args.gpus) or len(set(args.models))!=len(args.models):p.error('GPU/model lists must be unique')
    args.out.mkdir(parents=True,exist_ok=True);lock=open(args.out/'launcher.lock','a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Tuning launcher/workers already running for this output folder')
    plan=dict(baseline=str(args.baseline),models=args.models,epochs=args.epochs,patience=args.patience,batch_size=args.batch_size,seed=args.seed,trials={m:configs(m) for m in args.models})
    old=args.out/'plan.json'
    if old.exists() and json.loads(old.read_text())!=plan:raise ValueError('Saved search settings differ; choose a fresh --out')
    core.atomic_json(plan,old)
    prepared=args.baseline/'prepared'
    needed=['LRGB.pt']+(['LRGB_prot.pt'] if 'prott5_gine' in args.models else [])+(['LRGB_rwse.pt'] if 'gcn_rwse' in args.models else [])
    for name in needed:
        if not (prepared/name).exists():raise FileNotFoundError(f'Complete original baseline preparation first; missing {prepared/name}')
    devices=core.gpu_devices(args.gpus)
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[0][1];env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    for m in args.models:
        for t in configs(m):
            link_prepared(prepared,folder(args,m,t))
            subprocess.run(cmd(args,m,t)+['--model-check'],env=env,check=True,pass_fds=(lock.fileno(),))
    jobs=Queue()
    for m in args.models:
        for t in configs(m):jobs.put((m,t))
    def consume(device):
        i,uuid=device;env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=uuid;env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        while True:
            try:m,t=jobs.get_nowait()
            except Empty:return
            f=folder(args,m,t);failure=f/'failure.json'
            if failure.exists():failure.unlink()
            with (f/'train.log').open('a') as log:
                proc=subprocess.Popen(cmd(args,m,t)+['--fit','LRGB',m,'--validation-only'],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                core.atomic_json(dict(gpu=i,pid=proc.pid),f/'worker.json');code=proc.wait()
            if code:core.atomic_json(dict(returncode=code),failure)
            print(m,t['name'],f'GPU {i}', 'VALIDATION COMPLETE' if code==0 else 'FAILED: check train.log',flush=True)
            jobs.task_done()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:list(pool.map(consume,devices))
    failed=list((args.out/'trials').glob('*/*/failure.json'))
    if failed:raise SystemExit(f'{len(failed)} failed trials. Results retained. Fix and rerun; completed trials skip. Test selection waits for complete search.')
    winners=select_winners(args);core.atomic_json(winners,args.out/'winners.json')
    print('VALIDATION WINNERS:',json.dumps(winners),flush=True)
    # Winner decision is saved before any new test evaluation.
    evaljobs=Queue()
    for m,w in winners.items():
        if w['trial']!='existing_baseline':evaljobs.put((m,w))
    def evaluate(device):
        i,uuid=device;env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=uuid;env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        while True:
            try:m,w=evaljobs.get_nowait()
            except Empty:return
            f=folder(args,m,w['config']);result=f/'LRGB'/m/'test_results.json'
            if result.exists():continue
            with (f/'test.log').open('a') as log:
                code=subprocess.call(cmd(args,m,w['config'])+['--fit','LRGB',m,'--evaluate-only'],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            if code:print(f'Winner test failed {m}; see {f}/test.log',flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:list(pool.map(evaluate,devices))
    summary(args)
    missing=[m for m,w in winners.items() if w['trial']!='existing_baseline' and not Path(w['result_path']).with_name('test_results.json').exists()]
    if missing:raise SystemExit('Winner tests incomplete: '+','.join(missing))
    print('TUNING AND WINNER TEST EVALUATION COMPLETE',flush=True)

if __name__=='__main__':main()
