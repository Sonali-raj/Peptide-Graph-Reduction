#!/usr/bin/env python3
"""GPU-capable read-only structural audit of saved LRGB node-selection training graphs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,hashlib,io,json,platform,time
from pathlib import Path
import numpy as np
from lrgb_data import METHODS,metadata,normalize,validate
from spectral import signals
from gpu_engine import compute,check_device
from selection_metrics import descriptors,compare

DEFAULT_PROJECT=Path('/home/sonali/my_conda_project/Application/Condensation/lrgb_node_selection')
DEFAULT_DATA=Path('/home/sonali/my_conda_project/Application/Coarsening/data')
TABLE={
'random':[.3417,.3548,.3551,.6398], 'degree':[.2809,.2754,.2693,.5789],
'pagerank':[.2910,.3121,.2562,.5595], 'kcore':[.2955,.2717,.2763,.5971],
'betweenness':[.2615,.2906,.2672,.4740]}
MODELS=('gcn','gat','gine','prott5_gine')
VERSION='lrgb-node-selection-structure-v1'


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def sha_bytes(value):return hashlib.sha256(value).hexdigest()

def sha_file(path):return sha_bytes(path.read_bytes())


def load_blob(blob):
    import torch
    torch.set_num_threads(1)
    return torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)


def resolve_saved(path,project):
    path=Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (project/path).resolve()


def result_matches(results_root,project,data,selection,digest,train_count):
    matches={};problems=[]
    # Several original evaluator runs can contain different method subsets.
    for path in sorted(results_root.rglob('results.json')):
        try:
            r=json.loads(path.read_text());method=r.get('method');model=r.get('model')
            if method not in METHODS or model not in MODELS:continue
            expected=TABLE[method][MODELS.index(model)]
            if not isinstance(r.get('test_mAP'),(int,float)) or abs(r['test_mAP']-expected)>=.00005001:continue
            args=r.get('args',{})
            if r.get('metadata_digest')!=digest or r.get('train_graphs')!=train_count or args.get('smoke',False):continue
            if r.get('train')!='selected Fold1' or r.get('validation')!='original Fold2' or r.get('test')!='original Test':continue
            if resolve_saved(args['data_dir'],project)!=data or resolve_saved(args['selection_dir'],project)!=selection:continue
            key=method+'/'+model
            matches.setdefault(key,dict(path=str(path),sha256=sha_file(path)))
        except (KeyError,ValueError,TypeError):continue
    for method in METHODS:
        for model in MODELS:
            if method+'/'+model not in matches:problems.append(method+'/'+model)
    return matches,problems


def discover(roots):
    seen=set();prune={'.git','node_modules','__pycache__','.cache','.ipynb_checkpoints','data','datasets','repositories','upstream','records'}
    for root in roots:
        root=root.expanduser().resolve()
        if not root.exists():continue
        for directory,dirs,files in os.walk(root,followlinks=False):
            here=Path(directory)
            dirs[:]=[d for d in dirs if d not in prune] if len(here.relative_to(root).parts)<8 else []
            if 'train_selection_models.py' in files and here not in seen:
                seen.add(here)
                selected=here/'runs/selection_r0p5_fold1'
                print('PROJECT: '+str(here)+' | default saved selections exist='+str(all((selected/m).is_dir() for m in METHODS)),flush=True)


def process(fine,chosen,record,vocab,device,pairs):
    f=compute(fine,device);X=signals(fine,vocab)
    if not np.all(X.sum(axis=1)==9):raise ValueError('Original feature category changed after vocabulary pass')
    count=min(100,len(fine['node_feats']),*(len(v['node_feats']) for v in chosen.values()))
    rows=[{'method':'Original',**descriptors(f),**f['metrics']}]
    profiles={'Original':f['top'].tolist()}
    for method,craw in chosen.items():
        _,craw,ids=validate(fine,craw,method,record)
        c=compute(craw,device)
        values=compare(f,c,ids,X,count,pairs,42)
        rows.append({'method':method,**descriptors(c),**c['metrics'],**values})
        profiles[method]=c['top'].tolist()
    return dict(rows=rows,top_combinatorial_eigenvalues=profiles)


def summarize(out,ids):
    rows=[]
    for i in ids:
        rec=json.loads((out/'records'/f'{i:06d}.json').read_text())
        rows.extend(dict(local_index=i,**r) for r in rec['rows'])
    fields=sorted(set().union(*(r.keys() for r in rows))-{'local_index','method'})
    with (out/'per_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['local_index','method']+fields);w.writeheader();w.writerows(rows)
    summary=[];lookup={}
    for method in ('Original',)+METHODS:
        own=[r for r in rows if r['method']==method]
        for metric in fields:
            v=np.array([r[metric] for r in own if r.get(metric) is not None],dtype=float)
            if len(v) and not np.isfinite(v).all():raise ValueError('Nonfinite metric: '+metric)
            result=dict(method=method,metric=metric,total_graphs=len(own),valid_graphs=len(v),
                        valid_fraction=len(v)/len(own),mean=float(v.mean()) if len(v) else None,
                        std=float(v.std()) if len(v) else None,median=float(np.median(v)) if len(v) else None)
            summary.append(result);lookup[method,metric]=result
    write_csv(out/'summary.csv',summary)
    original=[r for r in rows if r['method']=='Original'];total_n=sum(r['nodes'] for r in original);total_e=sum(r['edges'] for r in original)
    table=[];numeric=[]
    for label,key,denom in [('Nodes retained (%)','nodes',total_n),('Edges retained (%)','edges',total_e)]:
        values={m:100*sum(r[key] for r in rows if r['method']==m)/denom if denom else None for m in ('Original',)+METHODS}
        table.append(dict(property=label,**values));numeric.append(dict(property=label,**values))
    wanted=[('Mean degree','mean_degree'),('Mean cycle rank','cycle_rank'),('Degree-distribution TVD','degree_distribution_TVD'),
            ('Mean-scaled degree Wasserstein','mean_scaled_degree_Wasserstein'),('Mapped-distance Spearman','mapped_distance_Spearman'),
            ('Normalized-Laplacian spectrum Wasserstein','normalized_spectrum_Wasserstein'),('RWSE MAE step 20','RWSE_MAE_step20'),
            ('Common-count REE','REE_common'),('Matched top-100 REE','REE_top100_matched'),('Hyperbolic error','HE'),
            ('Relative reconstruction error','relative_RE'),('Feature-energy epsilon','epsilon_feature_energy')]
    for label,key in wanted:
        texts={};numbers={}
        for m in ('Original',)+METHODS:
            r=lookup[m,key];numbers[m]=r['mean']
            texts[m]=f'{r["mean"]:.6f} +/- {r["std"]:.6f} [n={r["valid_graphs"]}]' if r['valid_graphs'] else 'not applicable / undefined'
        table.append(dict(property=label,**texts));numeric.append(dict(property=label,**numbers))
    write_csv(out/'comparison_table.csv',table);write_csv(out/'comparison_means.csv',numeric)
    print('Combined 14-property table: '+str(out/'comparison_table.csv'),flush=True)


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
    p.add_argument('--data-dir',type=Path,default=DEFAULT_DATA)
    p.add_argument('--selection-dir',type=Path)
    p.add_argument('--metadata-dir',type=Path)
    p.add_argument('--results-root',type=Path)
    p.add_argument('--discover-only',action='store_true')
    p.add_argument('--roots',type=Path,nargs='+',default=[Path('/home/sonali/my_conda_project/Application'),Path('/home/sonali/coarsening_application')])
    p.add_argument('--allow-different-results',action='store_true',help='Explicitly audit other saved selections with mismatch recorded')
    p.add_argument('--device',default='cuda:0',help='cuda:0 inside CUDA_VISIBLE_DEVICES, or cpu; no silent fallback')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--distance-pairs',type=int,default=0,help='0=ALL retained-node pairs; positive explicitly samples up to that many')
    p.add_argument('--out',type=Path,default=Path('runs/lrgb_selection_structure_full'))
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.discover_only:discover(a.roots);return
    if a.distance_pairs<0 or (a.limit is not None and a.limit<1):p.error('Invalid computation counts')
    project=a.project.expanduser().resolve();data=a.data_dir.expanduser().resolve()
    selection=(a.selection_dir or project/'runs/selection_r0p5_fold1').expanduser().resolve()
    results=(a.results_root or project/'runs').expanduser().resolve();meta=(a.metadata_dir or data/'lrgb_sequence_metadata').expanduser().resolve()
    print('ORIGINAL: '+str(data/'graphs_Fold1'),flush=True)
    print('SELECTED: '+str(selection),flush=True)
    records,digest,meta_files=metadata(meta);train=records['Fold1']
    matches,missing=result_matches(results,project,data,selection,digest,len(train))
    if missing and not a.allow_different_results:raise ValueError(f'Only {len(matches)}/20 LRGB node-selection prediction rows match the table, metadata digest and paths. Missing: {missing}. Verify --project/--data-dir/--selection-dir/--results-root; no reduced graphs will be generated.')
    def paths(record):
        name=f'Fold1_{record["local_index"]:06d}.pt'
        return {'Original':data/'graphs_Fold1'/name,**{m:selection/m/name for m in METHODS}}
    for r in train:
        for path in paths(r).values():
            if not path.is_file():raise FileNotFoundError(path)
    for r in train[:3]:
        files=paths(r);fine=normalize(load_blob(files['Original'].read_bytes()))
        for m in METHODS:validate(fine,load_blob(files[m].read_bytes()),m,r)
    device_info=check_device(a.device)
    print(f'PREFLIGHT OK: {len(train)} valid-sequence training IDs; complete original + 5 method file coverage; first 3 IDs aligned; prediction rows matched {len(matches)}/20; device={device_info}',flush=True)
    if a.preflight_only:return
    chosen=train[:a.limit] if a.limit else train
    # Vocab from original TRAIN ONLY; hash original bytes before computation.
    vocab=[set() for _ in range(9)];fine_hashes={}
    for i,r in enumerate(train):
        blob=paths(r)['Original'].read_bytes();fine=normalize(load_blob(blob))
        if not np.array_equal(fine['labels'].astype(np.float32).reshape(-1),r['labels']):raise ValueError('Metadata/original labels differ')
        x=fine['node_feats']
        if x.ndim!=2 or x.shape[1]!=9:raise ValueError('Expected 9 original atom fields')
        for j in range(9):vocab[j].update(x[:,j].tolist())
        fine_hashes[str(r['local_index'])]=sha_bytes(blob)
        if (i+1)%2000==0:print(f'ORIGINAL VOCAB/HASH {i+1}/{len(train)}',flush=True)
    vocab=[sorted(v) for v in vocab]
    import scipy,torch
    identity=dict(version=VERSION,project=str(project),data=str(data),selection=str(selection),
                  metadata_digest=digest,metadata_files=[dict(path=str(p),sha256=sha_file(p)) for p in meta_files],
                  result_files=matches,training_ids=[r['local_index'] for r in chosen],fine_hashes=fine_hashes,
                  vocab=vocab,device=a.device,distance_pairs=a.distance_pairs,
                  versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__))
    out=a.out.expanduser().resolve()
    if out==selection or selection in out.parents or out==data or data in out.parents:raise ValueError('Use output outside input graph directories')
    out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'audit.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mp=out/'manifest.json'
    if mp.exists():
        if not a.resume or json.loads(mp.read_text())['identity']!=identity:raise ValueError('Output exists: same inputs/settings require --resume; otherwise use a new output')
    elif any(p.name!='audit.lock' for p in out.iterdir()):raise ValueError('Nonempty output without manifest')
    manifest=dict(identity=identity,status='running',dataset='LRGB Peptides-func',training_graphs=len(chosen),full_training_set=len(chosen)==len(train),
                  full_filtered_training_count=len(train),gpu=device_info,prediction_rows_matched=len(matches),historical_graph_byte_checksums_available=False,
                  conventions='Original + five saved induced node-selection graphs; original valid-sequence Fold1 IDs only; unit-weight loop-free undirected Laplacians; saved directed unit edges and loops for RWSE; selector R, zero-padded lift R.T Lselected R; categorical one-hot diagnostic signals; distances/RWSE on retained original atoms; no graph-size cutoff')
    atomic(mp,manifest);start=time.monotonic()
    try:
        for i,r in enumerate(chosen):
            blobs={m:p.read_bytes() for m,p in paths(r).items()}
            hashes={m:sha_bytes(b) for m,b in blobs.items()}
            if hashes['Original']!=fine_hashes[str(r['local_index'])]:raise ValueError('Original graph changed after vocabulary pass')
            target=out/'records'/f'{r["local_index"]:06d}.json'
            if target.exists():
                old=json.loads(target.read_text())
                if old['source_hashes']!=hashes or len(old['rows'])!=6:raise ValueError('Resume graph bytes differ')
            else:
                fine=normalize(load_blob(blobs['Original']));selected={m:normalize(load_blob(blobs[m])) for m in METHODS}
                value=process(fine,selected,r,vocab,a.device,a.distance_pairs)
                atomic(target,dict(local_index=r['local_index'],global_index=r['global_index'],source_hashes=hashes,**value))
            if (i+1)%10==0 or i+1==len(chosen):print(f'AUDITED {i+1}/{len(chosen)} LRGB IDs; Original + 5 selection methods; {(time.monotonic()-start)/60:.1f} min',flush=True)
        summarize(out,[r['local_index'] for r in chosen])
        manifest.update(status='complete' if len(chosen)==len(train) else 'sample_complete',minutes=(time.monotonic()-start)/60)
        atomic(mp,manifest)
    except Exception as exc:manifest.update(status='failed',error=str(exc));atomic(mp,manifest);raise
    print(('FULL' if len(chosen)==len(train) else 'SMOKE')+' LRGB NODE-SELECTION STRUCTURAL AUDIT COMPLETE',flush=True)

if __name__=='__main__':main()
