#!/usr/bin/env python3
"""Coarsen only original LRGB training graphs at UGC retention .5, then evaluate five winners."""
import argparse,fcntl,json,os,sys,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
TAG='UGC_r0p5_a0p5_p500_s42_norm'

def work(job):
    fine,path,digest=job
    import numpy as np,torch
    from ugc_r05_algorithm import coarsen_graph_ugc
    torch.set_num_threads(1)
    path=Path(path)
    if path.exists():
        g=torch.load(path,map_location='cpu',weights_only=False)
        if g.get('ugc_r05_source_digest')!=digest:raise ValueError(f'Existing input/config mismatch: {path}')
        return len(fine['node_feats']),len(g['node_feats'])
    r=coarsen_graph_ugc(fine['node_feats'],fine['edge_index'],retain_ratio=.5,alpha=.5,num_projectors=500,seed=42,normalize_hash_features=True)
    n=len(fine['node_feats']);k=r.actual_nodes
    mass=np.bincount(r.assignments,minlength=k).astype(np.float32)
    g=dict(node_feats=r.coarse_features,edge_index=r.coarse_edge_index,edge_weight=r.coarse_edge_weight,assignments=r.assignments,node_mass=mass[:,None],labels=fine['labels'],hash=fine.get('hash'),k=k,method='UGC',requested_retain_ratio=.5,actual_retain_ratio=k/n,alpha=.5,num_projectors=500,seed=42,normalize_hash_features=True,bin_width=r.bin_width,target_nodes=r.target_nodes,ugc_r05_source_digest=digest)
    tmp=path.with_suffix('.pt.tmp');torch.save(g,tmp);os.replace(tmp,path)
    return n,k

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=HERE.parent/'original_baselines/runs/original_seed42')
    p.add_argument('--winners',type=Path,default=HERE.parent/'lrgb_original_tuning/runs/lrgb_tuning_seed42/winners.json')
    p.add_argument('--data-dir',type=Path,default=Path('/home/sonali/coarsening_application/data_split'))
    p.add_argument('--out',type=Path,default=HERE/'runs/ugc_r0p5_best_seed42')
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3]);p.add_argument('--cpu-workers',type=int,default=4)
    p.add_argument('--status',action='store_true');p.add_argument('--summarize',action='store_true')
    p.add_argument('--coarsen-only',action='store_true');p.add_argument('--evaluate-stage',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args();a.out=a.out.resolve();a.baseline=a.baseline.resolve();a.winners=a.winners.resolve()
    if not (HERE/'run_coarse_best.py').exists():raise FileNotFoundError('Extract this addon into existing lrgb_coarse_best folder')
    if a.evaluate_stage or a.status or a.summarize:
        import run_coarse_best as runner
        runner.METHODS=('UGC',)
        cmd=[sys.argv[0],'--out',str(a.out),'--baseline',str(a.baseline),'--winners',str(a.winners),'--gpus',*[str(g) for g in a.gpus]]
        if a.status:cmd+=['--status']
        elif a.summarize:cmd+=['--summarize']
        else:cmd+=['--map',str(a.out/'ugc_r05_paths.json')]
        sys.argv=cmd;runner.main();return
    if a.cpu_workers<1:p.error('--cpu-workers must be positive')
    import torch
    import tuned_core as core
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    # A distinct output and graph tag preserve prior r0p1 jobs and other methods.
    lock=open(a.out/'ugc_pipeline.lock','a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('UGC .5 pipeline already running for this output')
    core.gpu_devices(a.gpus)
    source=a.baseline/'prepared'/'LRGB.pt'
    saved=torch.load(source,map_location='cpu',weights_only=False)
    folder=a.data_dir/f'coarsened_{TAG}_Fold1';folder.mkdir(parents=True,exist_ok=True)
    # Same selected original baseline samples; no validation/test coarsening.
    jobs=[]
    for g in saved['raw']['train']:
        fold,i=g['sample_id'].split('/')
        if fold!='Fold1':raise ValueError('Unexpected original training identifier')
        path=folder/f'{fold}_{int(i):06d}.pt'
        jobs.append((g,str(path),saved['digest']))
    manifest=a.data_dir/f'coarsened_{TAG}_manifest.json'
    configuration=dict(method='UGC',retain_ratio=.5,alpha=.5,num_projectors=500,seed=42,normalize_hash_features=True,source_digest=saved['digest'],train_count=len(jobs),protocol='coarsened train / original val / original test',train_sample_policy='same valid-sequence subset as original baseline')
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['configuration']!=configuration:raise ValueError('Existing UGC .5 manifest differs')
    core.atomic_json(dict(configuration=configuration,complete=False),manifest)
    n=k=0;ratios=[]
    print(f'UGC .5: {len(jobs)} training graphs; {a.cpu_workers} CPU workers; output={folder}',flush=True)
    with ProcessPoolExecutor(max_workers=a.cpu_workers) as executor:
        for count,(fine,coarse) in enumerate(executor.map(work,jobs,chunksize=4),1):
            n+=fine;k+=coarse;ratios.append(coarse/fine)
            if count%100==0 or count==len(jobs):print(f'UGC COARSEN {count}/{len(jobs)}: cumulative retention={k/n:.4f}',flush=True)
    audit=dict(configuration=configuration,complete=True,original_nodes=n,coarse_nodes=k,actual_global_retention=k/n,per_graph_min=min(ratios),per_graph_max=max(ratios),per_graph_mean=sum(ratios)/len(ratios))
    core.atomic_json(audit,manifest);core.atomic_json(audit,a.out/'coarsening_audit.json')
    print('UGC COARSENING COMPLETE:',json.dumps(audit),flush=True)
    if abs(k/n-.5)>.02:raise ValueError('Actual global retention is outside .48-.52; inspect audit before training. No forced non-UGC clusters are added.')
    core.atomic_json({'UGC':str(folder.resolve())},a.out/'ugc_r05_paths.json')
    if a.coarsen_only:return
    subprocess.run([sys.executable,'-u',str(HERE/'run_ugc_r05.py'),'--evaluate-stage','--out',str(a.out),'--baseline',str(a.baseline),'--winners',str(a.winners),'--gpus',*[str(g) for g in a.gpus]],check=True)
    print('UGC .5: ALL FIVE MODELS COMPLETE. See '+str(a.out/'all_results.csv'),flush=True)
if __name__=='__main__':main()
