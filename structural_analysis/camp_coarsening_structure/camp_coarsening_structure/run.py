#!/usr/bin/env python3
"""Read-only CAMP coarsening audit, using the inspected train_camp_all_models.py caches."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,json,multiprocessing,platform,time
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from coarse_metrics import original_graph,coarse_graph,audit_one

METHODS=('scal_vn','nope','gb_cgnn','gw_kgc')
NAMES={'Original':'Original','scal_vn':'SCAL-VN','nope':'NOPE','gb_cgnn':'GB-CGNN','gw_kgc':'GW-KGC'}
MODELS=('gcn','gat','gine','prott5_gine')
TABLE={
'scal_vn':[(.6859,.6066,.4207),(.6067,.5060,.5621),(.5329,.4180,.1858),(.9858,.9855,.9188)],
'nope':[(.6414,.5685,.5290),(.6602,.5590,.5545),(.5686,.4707,.4843),(.9860,.9856,.9188)],
'gb_cgnn':[(.6442,.5718,.4333),(.6474,.5699,.4706),(.5397,.4234,0.),(.9862,.9854,.9145)],
'gw_kgc':[(.7221,.6743,.4191),(.6568,.5829,.4124),(.7483,.7268,.6914),(.9858,.9854,.9209)]}
VERSION='camp-coarsening-structure-v1'
DEFAULT=Path('/home/sonali/my_conda_project/Application/Coarsening/molecular_benchmark')


def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False));temp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def load(path):
    import torch
    torch.set_num_threads(1)
    return torch.load(path,map_location='cpu',weights_only=False)


def score_match(bench):
    matched=0;found=[];missing=[]
    for method in METHODS:
        for model,expected in zip(MODELS,TABLE[method]):
            candidates=[bench/'runs/amp_camp_all_models'/method/'CAMP'/model/'result.json']
            if model=='gine':
                candidates += [bench/'runs/amp_camp_original_val'/method/'CAMP/result.json',
                               bench/'runs/amp_gw_camp_original_val'/method/'CAMP/result.json']
            good=None
            for path in candidates:
                if not path.is_file():continue
                result=json.loads(path.read_text());t=result.get('test',{})
                actual=[t.get(k) for k in ('ap','auroc','f1')]
                if all(isinstance(v,(int,float)) and abs(v-e)<.00005001 for v,e in zip(actual,expected)):
                    good=path;break
            if good is not None:
                matched+=1;found.append(dict(method=method,model=model,path=str(good),sha256=sha(good)))
            else:missing.append(method+'/'+model)
    return matched,found,missing


def cache_paths(bench,override=None):
    root=override.resolve() if override else bench/'runs/amp_two_dataset_methods'
    paths={}
    original=root/'input/CAMP/train.pt'
    for method in METHODS:
        directory=root/method/'CAMP';path=directory/'train_checkpoint.pt'
        if not path.is_file():path=directory/'coarsened_train_val.pt'
        if not path.is_file():raise FileNotFoundError(f'Missing saved CAMP coarse cache for {method}: {directory}. No coarsening will be run.')
        paths[method]=path
    if not original.is_file():raise FileNotFoundError(original)
    return root,original,paths


def discover(roots):
    seen=set();prune={'.git','__pycache__','node_modules','.cache','.ipynb_checkpoints','data','datasets','repositories','upstream','records'}
    for root in roots:
        root=root.expanduser().resolve()
        if not root.exists():continue
        for directory,dirs,files in os.walk(root,followlinks=False):
            here=Path(directory)
            dirs[:]=[d for d in dirs if d not in prune] if len(here.relative_to(root).parts)<8 else []
            if 'train_camp_all_models.py' not in files:continue
            if here in seen:continue
            seen.add(here)
            try:
                cache_paths(here);count,_,_=score_match(here)
                yield here,count
            except FileNotFoundError:print('Training script found, incomplete default caches: '+str(here),flush=True)


def source_data(original,paths):
    raw=load(original)
    if not isinstance(raw,list) or len(raw)!=1600:raise ValueError('Expected all 1600 original CAMP training graphs')
    fine=[original_graph(g) for g in raw]
    if len({str(g['hash']) for g in fine})!=1600:raise ValueError('Duplicate original training graph hashes')
    if {int(g['labels'].reshape(-1)[0]) for g in fine}!={0,1}:raise ValueError('Original CAMP training set must contain both labels')
    coarse={}
    for method,path in paths.items():
        value=load(path)
        # Exactly the same priority/schema as the inspected training runner.
        if path.name=='coarsened_train_val.pt':value=value['train']
        if not isinstance(value,list) or len(value)!=len(fine):raise ValueError('Wrong coarse training count: '+method)
        for f,c in zip(fine,value):coarse_graph(f,c)
        coarse[method]=value
    return fine,coarse


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(out,ids,ree_methods):
    rows=[]
    for i in ids:
        rec=json.loads((out/'records'/f'{i:06d}.json').read_text())
        rows.extend(dict(graph_index=i,graph_hash=rec['graph_hash'],**r) for r in rec['rows'])
    metrics=sorted(set().union(*(r.keys() for r in rows))-{'graph_index','graph_hash','method'})
    with (out/'per_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['graph_index','graph_hash','method']+metrics);w.writeheader();w.writerows(rows)
    summary=[];lookup={}
    for method in ('Original',)+METHODS:
        own=[r for r in rows if r['method']==method]
        for metric in metrics:
            v=np.array([r[metric] for r in own if r.get(metric) is not None],dtype=float)
            if len(v) and not np.isfinite(v).all():raise ValueError('Nonfinite metric values: '+metric)
            rec=dict(method=method,metric=metric,total_graphs=len(own),valid_graphs=len(v),
                     valid_fraction=len(v)/len(own),mean=float(v.mean()) if len(v) else None,
                     std=float(v.std()) if len(v) else None,median=float(np.median(v)) if len(v) else None)
            summary.append(rec);lookup[method,metric]=rec
    write_csv(out/'summary.csv',summary)
    n0=sum(r['nodes'] for r in rows if r['method']=='Original');e0=sum(r['edges'] for r in rows if r['method']=='Original')
    display=[]
    for label,key,total in [('Nodes retained (%)','nodes',n0),('Edges retained (%)','edges',e0)]:
        display.append(dict(property=label,**{NAMES[m]:f'{100*sum(r[key] for r in rows if r["method"]==m)/total:.4f}' if total else 'undefined' for m in ('Original',)+METHODS}))
    requested=[('Mean degree','mean_degree'),('Mean cycle rank','cycle_rank'),
               ('Degree-distribution TVD','degree_distribution_TVD'),('Mean-scaled degree Wasserstein','mean_scaled_degree_Wasserstein'),
               ('Mapped-distance Spearman','mapped_distance_Spearman'),('Normalized-Laplacian spectrum Wasserstein','normalized_spectrum_Wasserstein'),
               ('RWSE MAE step 20','rwse_lifted_MAE_step20'),('Common-count REE','REE_common'),('Matched top-100 REE','REE_top100_matched'),
               ('Hyperbolic error','HE'),('Relative reconstruction error','RE_relative_squared'),('Feature-energy epsilon','epsilon_feature_energy')]
    numeric=[]
    for label,key in requested:
        formatted={};nums={}
        for method in ('Original',)+METHODS:
            r=lookup[method,key];nums[NAMES[method]]=r['mean']
            if key.startswith('REE_') and method!='Original' and method not in ree_methods:val='excluded from REE'
            elif r['valid_graphs']:val=f'{r["mean"]:.6f} +/- {r["std"]:.6f} [n={r["valid_graphs"]}]'
            else:val='not applicable / undefined'
            formatted[NAMES[method]]=val
        display.append(dict(property=label,**formatted));numeric.append(dict(property=label,**nums))
    write_csv(out/'comparison_table.csv',display)
    # One numeric table with the same 14 properties, useful for manuscript formatting.
    numeric=[dict(property=r['property'],**{k:float(v) if v!='undefined' else None for k,v in r.items() if k!='property'}) for r in display[:2]]+numeric
    write_csv(out/'comparison_means.csv',numeric)
    print('Combined 14-property table: '+str(out/'comparison_table.csv'),flush=True)
    for key in ('REE_common','REE_top100_matched'):
        print('\n'+key+' (same graph IDs and eigenvalue counts across the configured REE methods)',flush=True)
        for method in ree_methods:
            r=lookup[method,key];print(f'{NAMES[method]}: mean={r["mean"]}, valid={r["valid_graphs"]}/{len(ids)}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',type=Path,default=DEFAULT)
    p.add_argument('--cache-root',type=Path,help='Override saved amp_two_dataset_methods cache root')
    p.add_argument('--roots',type=Path,nargs='+',default=[Path('/home/sonali/my_conda_project/Application'),Path('/home/sonali/coarsening_application')])
    p.add_argument('--discover-only',action='store_true')
    p.add_argument('--allow-different-results',action='store_true',help='Explicitly audit a different run, with table mismatch recorded')
    p.add_argument('--ree-methods',nargs='+',choices=METHODS,default=list(METHODS),help='Methods included in BOTH REE comparisons; default all four CAMP methods')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--out',type=Path,default=Path('runs/camp_coarsening_structure_full'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--limit',type=int)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.workers<1 or (a.limit is not None and a.limit<1) or len(set(a.ree_methods))!=len(a.ree_methods):p.error('Invalid counts or duplicate REE methods')
    bench=a.benchmark.expanduser().resolve()
    if a.discover_only:
        for b,count in discover(a.roots):print(f'BENCHMARK: {b} | coarsening table rows matched {count}/16',flush=True)
        return
    if not bench.exists():
        matches=[b for b,count in discover(a.roots) if count==16]
        if len(matches)!=1:raise ValueError('Cannot identify a unique CAMP benchmark; use --discover-only and --benchmark PATH')
        bench=matches[0]
    count,result_files,missing=score_match(bench)
    if count!=16 and not a.allow_different_results:raise ValueError(f'Only {count}/16 coarsened prediction rows match the image. Missing/different: {missing}. Check --benchmark. No substitute graphs will be generated.')
    root,original,paths=cache_paths(bench,a.cache_root)
    print('ORIGINAL: '+str(original),flush=True)
    for m,path in paths.items():print(f'{NAMES[m]}: {path}',flush=True)
    fine,coarse=source_data(original,paths)
    print(f'PREFLIGHT OK: 1600 original graphs + 4 coarsened caches aligned; table score matches {count}/16. No coarsening or training will run.',flush=True)
    print('REE methods: '+', '.join(NAMES[m] for m in a.ree_methods),flush=True)
    if a.preflight_only:return
    ids=list(range(min(a.limit,len(fine)))) if a.limit else list(range(len(fine)))
    vocab=[sorted(set().union(*(set(g['node_feats'][:,j].tolist()) for g in fine))) for j in range(9)]
    source_paths=[original]+list(paths.values())
    import scipy,torch
    identity=dict(version=VERSION,benchmark=str(bench),files=[dict(path=str(path),sha256=sha(path)) for path in source_paths],
                  result_files=result_files,indices=ids,vocab=vocab,ree_methods=a.ree_methods,
                  versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__))
    out=a.out.expanduser().resolve()
    if out==root or root in out.parents:raise ValueError('Keep audit output outside source caches')
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'audit.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mp=out/'manifest.json'
    if mp.exists():
        if not a.resume or json.loads(mp.read_text())['identity']!=identity:raise ValueError('Output exists: same settings require --resume; otherwise choose fresh --out')
    elif any(p.name!='audit.lock' for p in out.iterdir()):raise ValueError('Nonempty output without manifest')
    manifest=dict(identity=identity,status='running',dataset='CAMP',training_graphs=len(ids),full_training_set=len(ids)==1600,
                  matched_prediction_rows=count,historical_training_source_checksums_available=False,
                  conventions='unit-weight simple undirected loop-free Laplacians; saved directed unit edges and loops for RWSE; hard cluster-averaging P; Xc=P X; lifted L=P.T Lc P; all original node pairs for distances; full normalized spectra; no node-size cutoff')
    atomic(mp,manifest);start=time.monotonic();done=0
    def task(i):
        path=out/'records'/f'{i:06d}.json'
        if path.exists():
            r=json.loads(path.read_text())
            if r['graph_hash']!=fine[i]['hash'] or len(r['rows'])!=5:raise ValueError('Resume record mismatch')
            return None
        return fine[i],{m:coarse[m][i] for m in METHODS},vocab,a.ree_methods
    def accept(i,value):atomic(out/'records'/f'{i:06d}.json',dict(graph_hash=fine[i]['hash'],**value))
    def progress():
        if done%10==0 or done==len(ids):print(f'AUDITED {done}/{len(ids)} CAMP IDs; Original + 4 coarsening methods; {(time.monotonic()-start)/60:.1f} min',flush=True)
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
                        j,job=pending.popleft();accept(j,job.result());done+=1;progress()
                while pending:
                    j,job=pending.popleft();accept(j,job.result());done+=1;progress()
        for rec in identity['files']:
            if sha(Path(rec['path']))!=rec['sha256']:raise ValueError('Source file changed during audit')
        summarize(out,ids,a.ree_methods)
        manifest.update(status='complete' if len(ids)==1600 else 'sample_complete',minutes=(time.monotonic()-start)/60)
        atomic(mp,manifest)
    except Exception as exc:manifest.update(status='failed',error=str(exc));atomic(mp,manifest);raise
    print(('FULL' if len(ids)==1600 else 'SMOKE')+' CAMP COARSENING STRUCTURAL AUDIT COMPLETE',flush=True)

if __name__=='__main__':main()
