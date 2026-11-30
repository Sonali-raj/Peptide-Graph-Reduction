#!/usr/bin/env python3
"""Existing LRGB coarsened training sets, original validation/test, four GPU queue."""
import argparse,csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from queue import Queue,Empty
from concurrent.futures import ThreadPoolExecutor
import tuned_core as core
from coarse_data import METHODS,find_candidates,prepare
HERE=Path(__file__).resolve().parent

def reports(out,status=False):
    rows=[]
    for m in METHODS:
        for model in core.MODELS:
            folder=out/m/'LRGB'/model;p=folder/'results.json'
            if p.exists():
                r=json.loads(p.read_text());row=dict(method=m,model=model,best_epoch=r['best_epoch'],validation_mAP=r['best_val_AP'],training_minutes=r['training_minutes'],train_node_retention_ratio=r['node_retention_ratio']);row.update({k:v for k,v in r['test'].items() if not isinstance(v,(list,dict))});rows.append(row)
                if status:print(m,model,'COMPLETE',f"test_mAP={r['test']['mAP']:.4f}")
            elif status:
                print(m,model,'FAILED' if (folder/'failure.json').exists() else 'pending/running')
    if rows:
        out.mkdir(parents=True,exist_ok=True)
        with (out/'all_results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        if not status:print((out/'all_results.csv').read_text())
    if status and (out/'queue_status.json').exists():print((out/'queue_status.json').read_text())

def config_check(winners):
    expected={'gcn':(8,192,.2,.0005),'gat':(6,192,.1,.001),'gine':(8,192,.2,.0005),'gcn_rwse':(6,256,.2,.0005),'prott5_gine':(8,192,.2,.0005)}
    result={}
    for model,values in expected.items():
        c=winners[model]['config']
        if not c or tuple(c[k] for k in ('layers','hidden','dropout','lr'))!=values:raise ValueError(f'Winner config differs from requested table for {model}')
        for k in ('weight_decay','atom_encoding','pool_mode','loss_weight','schedule'):
            if k not in c:raise ValueError(f'Missing original setting {model}/{k}')
        if c['atom_encoding']!='categorical':raise ValueError('These coarse adapters require categorical winner encoding')
        result[model]=c
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=HERE.parent/'original_baselines/runs/original_seed42')
    p.add_argument('--winners',type=Path,default=HERE.parent/'lrgb_original_tuning/runs/lrgb_tuning_seed42/winners.json')
    p.add_argument('--roots',nargs='+',type=Path,default=[Path('/home/sonali/coarsening_application'),Path('/home/sonali/my_conda_project/Application/Coarsening'),Path('/home/sonali/my_conda_project/Application/Condensation')])
    p.add_argument('--map',type=Path,help='JSON mapping each method to its saved coarsened_*_Fold1 directory')
    p.add_argument('--out',type=Path,default=HERE/'runs/coarse_best_seed42')
    p.add_argument('--gpus',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--epochs',type=int,default=350);p.add_argument('--patience',type=int,default=70);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--discover-only',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--status',action='store_true');p.add_argument('--summarize',action='store_true')
    a=p.parse_args();a.out=a.out.resolve()
    if a.status or a.summarize:reports(a.out,a.status);return
    if a.seed!=42:raise ValueError('Use seed 42 to match original comparison; use separate output for other seeds')
    if not a.gpus or len(a.gpus)!=len(set(a.gpus)):raise ValueError('Unique GPUs required')
    if min(a.epochs,a.patience,a.batch_size)<1:raise ValueError('Positive training parameters required')
    source=a.baseline.resolve()/'prepared'
    for name in ('LRGB.pt','LRGB_prot.pt'):
        if not (source/name).is_file():raise FileNotFoundError(f'Original cache missing: {source/name}; pass --baseline')
    import torch
    torch.set_num_threads(2)
    saved=torch.load(source/'LRGB.pt',map_location='cpu',weights_only=False)
    required=set()
    for g in saved['raw']['train']:
        fold,index=g['sample_id'].split('/')
        if fold!='Fold1':raise ValueError('Expected original LRGB Fold1 training identifiers')
        required.add(f'{fold}_{int(index):06d}.pt')
    del saved
    a.out.mkdir(parents=True,exist_ok=True)
    lock=open(a.out/'launcher.lock','a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another launcher already owns this output directory')
    if a.map:
        mapping={m:str(Path(path).expanduser().resolve()) for m,path in json.loads(a.map.read_text()).items()}
        if set(mapping)!=set(METHODS):raise ValueError('--map must contain exactly UGC, SCAL, NOPE, GW-KGC, GB-CGNN')
        for m,path in mapping.items():
            files={q.name for q in Path(path).glob('*.pt')}
            if not required<=files:raise ValueError(f'{m}: {len(required-files)} required training graph files missing')
    else:
        candidates=find_candidates(a.roots,required)
        core.atomic_json(candidates,a.out/'discovery.json')
        print(json.dumps(candidates,indent=2),flush=True)
        if a.discover_only:return
        complete={m:[c for c in cs if c['complete']] for m,cs in candidates.items()}
        ambiguous=[m for m,cs in complete.items() if len(cs)!=1]
        if ambiguous:
            raise RuntimeError('Missing/ambiguous saved variants: '+', '.join(ambiguous)+'. Review discovery.json; pass a JSON --map with the five intended saved Fold1 directories. No training or recoarsening has started.')
        mapping={m:cs[0]['path'] for m,cs in complete.items()}
    core.atomic_json(mapping,a.out/'selected_paths.json')
    configs=config_check(json.loads(a.winners.read_text()))
    plan=dict(method_paths=mapping,configs=configs,epochs=a.epochs,patience=a.patience,batch_size=a.batch_size,seed=a.seed,baseline=str(a.baseline.resolve()),original_winners=str(a.winners.resolve()),protocol='saved coarsened train / original validation / original test',test_selection=False)
    planpath=a.out/'experiment.json'
    if planpath.exists() and json.loads(planpath.read_text())!=plan:raise ValueError('Existing experiment differs; choose a fresh --out')
    core.atomic_json(plan,planpath)
    devices=core.gpu_devices(a.gpus)
    # Check all saved graph memberships/labels BEFORE starting any of the 25 jobs.
    for method in METHODS:
        folder=a.out/method;prepared=folder/'prepared'
        stamp=prepared/'ready.json'
        if stamp.exists():
            metadata=json.loads(stamp.read_text())
            if metadata['coarse_path']!=mapping[method] or metadata['baseline']!=str(source):raise ValueError('Prepared cache path mismatch')
            for name in ('LRGB.pt','LRGB_graphs.pt','LRGB_rwse.pt','LRGB_prot.pt','audit.json'):
                if not (prepared/name).exists():raise FileNotFoundError(prepared/name)
            print(f'{method}: prepared cache reused; use fresh --out if saved inputs changed',flush=True)
        else:
            audit=prepare(source,Path(mapping[method]),folder,method)
            core.atomic_json(dict(coarse_path=mapping[method],baseline=str(source)),stamp)
            print(f'{method} PREPARED: train retention={audit["train_node_retention_ratio"]:.4f}, val/test=original',flush=True)
    # Real coarse/original forward passes and coarse backward pass for each architecture.
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[0][1];env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    for method in METHODS:
        subprocess.run([sys.executable,'-u',str(HERE/'check_models.py'),str(planpath),method],env=env,check=True)
    if a.preflight_only:print('PREFLIGHT COMPLETE; training not started');return
    q=Queue()
    for method in METHODS:
        for model in core.MODELS:q.put((method,model))
    states={};failures=[]
    import threading
    guard=threading.Lock()
    def update(key,state):
        with guard:states[key]=state;core.atomic_json(states,a.out/'queue_status.json')
    def consume(device):
        gpu,uuid=device;env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=uuid;env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        env['OMP_NUM_THREADS']='2';env['MKL_NUM_THREADS']='2'
        while True:
            try:method,model=q.get_nowait()
            except Empty:return
            key=method+'/'+model;folder=a.out/method/'LRGB'/model;folder.mkdir(parents=True,exist_ok=True)
            command=[sys.executable,'-u',str(HERE/'tuned_core.py'),'--fit','LRGB',model,'--out',str(a.out/method),'--epochs',str(a.epochs),'--patience',str(a.patience),'--batch-size',str(a.batch_size),'--seed',str(a.seed),'--cpu-threads','2']
            for k,v in configs[model].items():
                if k!='name':command+=['--'+k.replace('_','-'),str(v)]
            with (folder/'train.log').open('a') as log:
                child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                update(key,dict(state='RUNNING',gpu=gpu,pid=child.pid,log=str(folder/'train.log')))
                code=child.wait()
            state='COMPLETE' if code==0 and (folder/'results.json').exists() else 'FAILED'
            update(key,dict(state=state,gpu=gpu,pid=child.pid,returncode=code,log=str(folder/'train.log')))
            if state=='FAILED':
                core.atomic_json(dict(returncode=code,log=str(folder/'train.log')),folder/'failure.json')
                with guard:failures.append(key)
            else:(folder/'failure.json').unlink(missing_ok=True)
            print(key,'GPU',gpu,state,flush=True);q.task_done()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:list(pool.map(consume,devices))
    reports(a.out)
    if failures:raise RuntimeError('Jobs failed (other jobs completed): '+', '.join(failures))
    print(f'ALL {len(METHODS)*len(core.MODELS)} COARSE-TRAIN / ORIGINAL-VAL / ORIGINAL-TEST JOBS COMPLETE',flush=True)
if __name__=='__main__':main()
