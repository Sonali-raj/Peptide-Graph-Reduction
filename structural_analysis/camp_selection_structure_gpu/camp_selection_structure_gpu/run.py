#!/usr/bin/env python3
"""Audit the saved CAMP five-method node-selection experiment, without retraining."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,json,math,multiprocessing,platform,time
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from selection_metrics import numpy_graph,validate,audit_one

METHODS=('random','degree','pagerank','kcore','betweenness')
MODELS=('gcn','gat','gine','prott5_gine')
# Four-decimal fingerprints transcribed from the user's CAMP node-selection table.
TABLE={
'random':[(.7700,.8660,.3881),(.7695,.8629,.5161),(1.,1.,0.),(.9999,.9999,0.)],
'degree':[(1.,1.,0.),(.6859,.8317,.4080),(.9999,.9999,0.),(.9994,.9994,.9344)],
'pagerank':[(.9085,.9456,.4783),(.9991,.9991,0.),(.9995,.9994,0.),(.9363,.9587,.8614)],
'kcore':[(.9986,.9987,0.),(.9777,.9853,.0939),(.9999,.9999,0.),(1.,1.,0.)],
'betweenness':[(.9820,.9848,.0574),(.9983,.9985,.0849),(.9972,.9973,0.),(.9259,.9603,.9112)]}
VERSION='camp-node-selection-structure-gpu-v2'


def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load(path):
    import torch
    torch.set_num_threads(1)
    value=torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(value,list) or not value:raise ValueError('Expected a nonempty saved list: '+str(path))
    return [numpy_graph(g) for g in value]


def fingerprint(run):
    matched=0;files=[];problems=[]
    for method in METHODS:
        for model,expected in zip(MODELS,TABLE[method]):
            path=run/'results'/method/model/'results.json'
            if not path.exists():problems.append(str(path)+' missing');continue
            r=json.loads(path.read_text());t=r.get('test',{})
            actual=tuple(t.get(k) for k in ('ap','auroc','f1'))
            if all(isinstance(v,(int,float)) and abs(v-e)<.00005001 for v,e in zip(actual,expected)):
                matched+=1
            else:problems.append(f'{method}/{model}: {actual} != table {expected}')
            files.append(dict(path=str(path),sha256=sha(path)))
    return matched,files,problems


def candidates(roots):
    seen=set()
    prune={'.git','__pycache__','node_modules','.cache','.ipynb_checkpoints','data','datasets','repositories','upstream','records'}
    for root in roots:
        root=root.expanduser().resolve()
        if not root.exists():continue
        for directory,dirs,files in os.walk(root,followlinks=False):
            here=Path(directory)
            if len(here.relative_to(root).parts)>=9:dirs[:]=[]
            else:dirs[:]=[d for d in dirs if d not in prune]
            if here.name=='prepared' and 'manifest.json' in files:
                run=here.parent.resolve()
                if run in seen:continue
                seen.add(run)
                try:
                    info=json.loads((here/'manifest.json').read_text())
                    if info.get('ratio')!=.5 or set(info.get('methods',[]))!=set(METHODS):continue
                    if not all((here/f'{m}_train.pt').is_file() for m in METHODS):continue
                    count,_,_=fingerprint(run)
                    yield run,count,info
                except (ValueError,KeyError,TypeError):continue


def source_data(run):
    report=json.loads((run/'prepared/manifest.json').read_text())
    source=Path(report['source']).expanduser().resolve()
    if report.get('ratio')!=.5 or set(report.get('methods',[]))!=set(METHODS):
        raise ValueError('Expected all five selection methods at ratio 0.5')
    digest=hashlib.sha256(b'camp-original-node-selection-v1')
    raw={}
    for split in ('train','val','test'):
        raw[split]=load(source/f'{split}.pt')
        seen=set()
        for i,g in enumerate(raw[split]):
            g['sequence']=str(g.get('sequence','')).upper()
            g['hash']=str(g.get('hash') or hashlib.sha256(f'{split}/{i}/{g["sequence"]}'.encode()).hexdigest())
            if not g['sequence'] or g['sequence'] in seen:raise ValueError('Missing/duplicate source sequence')
            seen.add(g['sequence'])
            digest.update(f'{split}/{g["hash"]}/{g["sequence"]}'.encode())
            for key in ('node_feats','edge_index','edge_attr','labels'):
                value=np.asarray(g[key]);digest.update(str((value.shape,str(value.dtype))).encode());digest.update(value.tobytes())
        if len(raw[split])!=report['counts'][split]:raise ValueError('Prepared source count changed')
    if digest.hexdigest()!=report['digest']:raise ValueError('Original input digest differs from the recorded training run')
    if len(raw['train'])!=1600:raise ValueError('Expected the full 1600-graph CAMP training set')
    if len({g['hash'] for g in raw['train']})!=1600:raise ValueError('Duplicate training identity hashes')
    for s,t in [('train','val'),('train','test'),('val','test')]:
        if {g['sequence'] for g in raw[s]} & {g['sequence'] for g in raw[t]}:raise ValueError('Original source splits overlap')
    # Val/test were read for the training input checksum only; not used in metrics.
    selected={m:load(run/'prepared'/f'{m}_train.pt') for m in METHODS}
    for method,graphs in selected.items():
        if len(graphs)!=len(raw['train']):raise ValueError('Selected training count mismatch')
        for f,c in zip(raw['train'],graphs):validate(f,c,method,.5)
    return raw['train'],selected,report,source


def summarize(out,ids):
    rows=[]
    for i in ids:
        r=json.loads((out/'records'/f'{i:06d}.json').read_text())
        rows.extend(dict(graph_index=i,graph_hash=r['graph_hash'],**v) for v in r['rows'])
    names=sorted(set().union(*(r.keys() for r in rows)) - {'graph_index','graph_hash','method'})
    with (out/'per_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['graph_index','graph_hash','method']+names);w.writeheader();w.writerows(rows)
    summary=[];comparison=[]
    lookup={}
    for method in ('Original',)+METHODS:
        own=[r for r in rows if r['method']==method]
        for key in names:
            v=np.array([r[key] for r in own if r.get(key) is not None],dtype=float)
            if len(v) and not np.isfinite(v).all():raise ValueError('Nonfinite summary values')
            rec=dict(method=method,metric=key,total_graphs=len(own),valid_graphs=len(v),
                     valid_fraction=len(v)/len(own),mean=float(v.mean()) if len(v) else None,
                     std=float(v.std()) if len(v) else None,median=float(np.median(v)) if len(v) else None)
            summary.append(rec);lookup[method,key]=rec
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    original=[r for r in rows if r['method']=='Original']
    n0=sum(r['nodes'] for r in original);e0=sum(r['edges'] for r in original)
    metrics=[('Mean degree','mean_degree'),('Mean cycle rank','cycle_rank'),('Degree-distribution TVD','degree_distribution_TVD'),
             ('Mean-scaled degree Wasserstein','mean_scaled_degree_Wasserstein'),('Mapped-distance Spearman','mapped_distance_Spearman'),
             ('Normalized-Laplacian spectrum Wasserstein','normalized_spectrum_Wasserstein'),('RWSE MAE step 20','RWSE_MAE_step20'),
             ('REE common count','REE_common'),('REE matched top 100','REE_top100_matched'),('Hyperbolic error','HE'),('Relative reconstruction error','relative_RE'),
             ('Feature-energy epsilon','epsilon_feature_energy')]
    retention={}
    for method in ('Original',)+METHODS:
        own=[r for r in rows if r['method']==method]
        retention[method]=(100*sum(r['nodes'] for r in own)/n0,100*sum(r['edges'] for r in own)/e0 if e0 else None)
    for j,label in enumerate(('Nodes retained (%)','Edges retained (%)')):
        comparison.append(dict(property=label,**{m:retention[m][j] for m in retention}))
    for label,key in metrics:
        values={}
        for method in ('Original',)+METHODS:
            r=lookup[method,key]
            values[method]=f'{r["mean"]:.6f} +/- {r["std"]:.6f} [n={r["valid_graphs"]}]' if r['valid_graphs'] else 'not applicable / undefined'
        comparison.append(dict(property=label,**values))
    with (out/'comparison_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(comparison[0]));w.writeheader();w.writerows(comparison)
    numeric=[]
    for row in comparison:
        item={'property':row['property']}
        key=next((k for label,k in metrics if label==row['property']),None)
        for method in ('Original',)+METHODS:
            item[method]=lookup[method,key]['mean'] if key else row[method]
        numeric.append(item)
    with (out/'comparison_means.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(numeric[0]));w.writeheader();w.writerows(numeric)
    print('Comparison saved: '+str(out/'comparison_table.csv'),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,help='Completed CAMP selection run containing prepared/ and results/')
    p.add_argument('--roots',type=Path,nargs='+',default=[Path('/home/sonali/my_conda_project/Application'),Path('/home/sonali/coarsening_application')])
    p.add_argument('--discover-only',action='store_true')
    p.add_argument('--allow-different-results',action='store_true',help='Explicitly audit another run; mark table fingerprint mismatch')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--out',type=Path,default=Path('runs/camp_selection_structure_gpu_full'))
    p.add_argument('--limit',type=int)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--device',default='cpu',help='cpu or cuda:0 after setting CUDA_VISIBLE_DEVICES; CUDA requires --workers 1')
    p.add_argument('--distance-pairs',type=int,default=0,help='0 = all retained-node pairs (default); positive value enables deterministic sampling')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.device!='cpu' and (not a.device.startswith('cuda:') or a.workers!=1):p.error('Use --device cpu or cuda:N; CUDA requires --workers 1')
    if a.workers<1 or a.distance_pairs<0 or (a.limit is not None and a.limit<1):p.error('Workers/limit must be positive; distance-pairs must be nonnegative')
    if not a.run or a.discover_only:
        found=list(candidates(a.roots))
        for run,count,report in found:print(f'CANDIDATE: {run} | table scores matched {count}/20 | counts={report.get("counts")}',flush=True)
        if a.discover_only:return
        matches=[run for run,count,_ in found if count==20]
        if len(matches)!=1:raise ValueError('Need exactly one table-matching run; use --run PATH from the candidates, or --roots PATH to search the actual application location')
        a.run=matches[0]
    run=a.run.expanduser().resolve();count,result_files,problems=fingerprint(run)
    if count!=20 and not a.allow_different_results:raise ValueError('Run does not match all 20 table rows: '+str(problems[:3]))
    if count!=20:print('EXPLICIT DIFFERENT RUN: table-match count '+str(count)+'/20',flush=True)
    train,selected,report,source=source_data(run)
    print(f'PREFLIGHT OK: {len(train)} original graphs + 5 aligned selected datasets; original input digest verified; table matches {count}/20',flush=True)
    from gpu_engine import check_device
    device_info=check_device(a.device)
    print('COMPUTE: '+json.dumps(device_info),flush=True)
    if a.preflight_only:return
    ids=list(range(min(len(train),a.limit))) if a.limit else list(range(len(train)))
    ncol=np.asarray(train[0]['node_feats']).shape[1]
    vocab=[sorted(set().union(*(set(np.asarray(g['node_feats'])[:,j].tolist()) for g in train))) for j in range(ncol)]
    paths=[source/f'{s}.pt' for s in ('train','val','test')]+[run/'prepared'/f'{m}_train.pt' for m in METHODS]+[run/'prepared/manifest.json']
    import scipy,torch
    identity=dict(version=VERSION,run=str(run),files=[dict(path=str(p),sha256=sha(p)) for p in paths],
                  result_files=result_files,indices=ids,vocab=vocab,seed=a.seed,distance_pairs=a.distance_pairs,
                  device=device_info,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__))
    out=a.out.expanduser().resolve()
    if out==run or run in out.parents:raise ValueError('Use output outside the training run')
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'audit.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mp=out/'manifest.json'
    if mp.exists():
        if not a.resume or json.loads(mp.read_text())['identity']!=identity:raise ValueError('Output exists: use --resume with identical settings or choose a new --out')
    elif any(v.name!='audit.lock' for v in out.iterdir()):raise ValueError('Nonempty output without audit manifest')
    manifest=dict(identity=identity,status='running',training_graphs=len(ids),full_training_set=len(ids)==len(train),
                  table_scores_matched=count,original_training_input_digest_verified=True,
                  selected_graphs_validated='exact induced topology, retained IDs, atom/bond features, labels, graph identity',
                  historical_selected_cache_checksum_available=False,
                  conventions='unit-weight simple undirected loop-free Laplacians; saved directed edges/loops for RWSE; categorical one-hot features; selection R; lift=R.T Lselected R; HE/RE include removed nodes as zero-padded rows; distances/RWSE align only retained nodes; no node-size cutoff')
    atomic(mp,manifest);start=time.monotonic();done=0
    def task(i):
        path=out/'records'/f'{i:06d}.json'
        if path.exists():
            rec=json.loads(path.read_text())
            if rec['graph_hash']!=train[i]['hash'] or len(rec['rows'])!=6:raise ValueError('Resume record mismatch')
            return None
        return train[i],{m:selected[m][i] for m in METHODS},vocab,a.distance_pairs,a.seed,a.device
    def accept(i,rows):atomic(out/'records'/f'{i:06d}.json',dict(graph_hash=train[i]['hash'],rows=rows))
    def progress():
        if done%10==0 or done==len(ids):print(f'AUDITED {done}/{len(ids)} CAMP training graphs x Original + 5 selection methods; {(time.monotonic()-start)/60:.1f} min',flush=True)
    try:
        if a.workers==1:
            for i in ids:
                t=task(i)
                if t is not None:accept(i,audit_one(t))
                done+=1;progress()
        else:
            with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                pending=deque()
                for i in ids:
                    t=task(i)
                    if t is None:done+=1;progress();continue
                    pending.append((i,pool.submit(audit_one,t)))
                    if len(pending)>=2*a.workers:
                        j,future=pending.popleft();accept(j,future.result());done+=1;progress()
                while pending:
                    j,future=pending.popleft();accept(j,future.result());done+=1;progress()
        summarize(out,ids)
        manifest.update(status='complete' if len(ids)==len(train) else 'sample_complete',minutes=(time.monotonic()-start)/60)
        atomic(mp,manifest)
    except Exception as exc:manifest.update(status='failed',error=str(exc));atomic(mp,manifest);raise
    print(('FULL' if len(ids)==len(train) else 'SMOKE')+' CAMP STRUCTURAL AUDIT COMPLETE',flush=True)

if __name__=='__main__':main()
