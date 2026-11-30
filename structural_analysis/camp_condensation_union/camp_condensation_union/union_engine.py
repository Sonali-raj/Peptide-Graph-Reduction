"""Exact blockwise diagnostics of a disjoint union and retained whole blocks.

No million-node dense matrices are formed. Source identity, node order,
categorical base features, and saved edge sets are verified before block reuse.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.stats import wasserstein_distance

VERSION='whole-block-disjoint-union-1'
METHODS=('doscond','kidd','mirage','sgdc')


def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(temp,path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def load(path):
    import torch
    return torch.load(path,map_location='cpu',weights_only=False)


def asdict(g):return g if isinstance(g,dict) else g.to_dict()


def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)


def raw(g):
    d=asdict(g)
    x=next((d[k] for k in ('x','node_feats','node_feat','node_features') if k in d),None)
    e=next((d[k] for k in ('edge_index','edges') if k in d),None)
    if x is None or e is None:raise ValueError('Missing base atom features/edges')
    x=array(x);e=array(e)
    if x.ndim!=2 or len(x)==0 or x.shape[1]!=9 or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite original/base atom features [N,9]')
    if not np.array_equal(x,x.astype(np.int64)):raise ValueError('Base atom signals must be categorical integer codes')
    if e.ndim!=2 or e.shape[0]!=2 or not np.array_equal(e,e.astype(np.int64)):
        raise ValueError('Invalid edge_index')
    e=e.astype(np.int64)
    if e.size and (e.min()<0 or e.max()>=len(x)):raise ValueError('Invalid node indices')
    if np.unique(e,axis=1).shape[1]!=e.shape[1]:raise ValueError('Duplicate directed edges: explicit resolution required')
    return x.astype(np.int64),e


def fingerprint(g):
    x,e=raw(g);e=np.unique(e,axis=1)
    h=hashlib.sha256()
    for value in (x,e):
        value=np.ascontiguousarray(value,dtype=np.int64)
        h.update(str(value.shape).encode());h.update(value.tobytes())
    return h.hexdigest()


def adjacency(n,e):
    A=sparse.csr_matrix((np.ones(e.shape[1]),(e[0],e[1])),shape=(n,n))
    A=A.maximum(A.T);A.setdiag(0);A.eliminate_zeros();A.data[:]=1.
    return A


def spectrum(L):
    dense=L.toarray()
    if not np.isfinite(dense).all():raise ValueError('Nonfinite Laplacian')
    try:v=eigvalsh(dense,driver='evr',check_finite=True)
    except np.linalg.LinAlgError:v=eigvalsh(dense,driver='evd',check_finite=True)
    if not np.isfinite(v).all():raise ValueError('Nonfinite eigenvalues')
    return v


def rw20(n,e,device,block=64):
    """diag(P^20), saved unit directed edges/loops, zero rows for dead ends."""
    degree=np.bincount(e[0],minlength=n)
    inv=np.divide(1.,degree,out=np.zeros(n),where=degree>0)
    out=np.empty(n)
    if device=='cpu':
        P=sparse.csr_matrix((inv[e[0]],(e[0],e[1])),shape=(n,n))
        for start in range(0,n,block):
            ids=np.arange(start,min(n,start+block));cols=np.arange(len(ids))
            v=np.zeros((n,len(ids)));v[ids,cols]=1.
            for _ in range(20):v=P@v
            out[ids]=v[ids,cols]
    else:
        import torch
        with torch.no_grad():
            P=torch.sparse_coo_tensor(torch.as_tensor(e,device=device),
                torch.as_tensor(inv[e[0]],dtype=torch.float64,device=device),(n,n)).coalesce()
            for start in range(0,n,block):
                ids=torch.arange(start,min(n,start+block),device=device);cols=torch.arange(len(ids),device=device)
                v=torch.zeros((n,len(ids)),dtype=torch.float64,device=device);v[ids,cols]=1.
                for _ in range(20):v=torch.sparse.mm(P,v)
                out[start:start+len(ids)]=v[ids,cols].cpu().numpy()
    if not np.isfinite(out).all():raise ValueError('Nonfinite RWSE')
    return out


def check_device(device):
    if device=='cpu':return dict(device='cpu')
    import torch
    if not device.startswith('cuda:') or not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable')
    torch.cuda.set_device(torch.device(device))
    e=np.array([[0,1,1,2],[1,0,2,1]])
    np.testing.assert_allclose(rw20(3,e,device),rw20(3,e,'cpu'),atol=1e-10,rtol=1e-9)
    return dict(device=device,name=torch.cuda.get_device_name(torch.device(device)),rwse_reference='passed')


def block_metrics(g,device='cpu'):
    x,e=raw(g);n=len(x);p=x.shape[1];A=adjacency(n,e)
    d=np.asarray(A.sum(1)).ravel().astype(np.int64);edges=A.nnz//2
    L=sparse.csr_matrix(laplacian(A,normed=False))
    Ln=sparse.csr_matrix(laplacian(A,normed=True))
    nc,component=connected_components(A,directed=False,return_labels=True)
    sizes=np.bincount(component)
    finite_pairs=int(sum(int(s)*(int(s)-1)//2 for s in sizes))
    # Global one-hot feature space has one coordinate per (field,category).
    # A block-local column subset gives exactly the same Frobenius sums.
    signal_energy=0.;lx_sq=0.
    for field in range(p):
        _,inverse=np.unique(x[:,field],return_inverse=True)
        X=sparse.csr_matrix((np.ones(n),(np.arange(n),inverse)),shape=(n,int(inverse.max())+1))
        LX=L@X
        signal_energy+=float(X.multiply(LX).sum())
        lx_sq+=float(LX.multiply(LX).sum())
    eigen=spectrum(L)
    normalized=np.clip(spectrum(Ln),0,2)
    r=rw20(n,e,device)
    return dict(nodes=n,edges=int(edges),components=int(nc),cycle_rank=int(edges-n+nc),
        degree_hist=np.bincount(d).tolist(),top100=np.maximum(eigen[::-1][:100],0).tolist(),
        normalized_spectrum=normalized.tolist(),rwse20_sum=float(r.sum()),
        laplacian_frobenius_sq=float(np.dot(d.astype(float),d)+2*edges),
        energy=float(signal_energy),lx_frobenius_sq=float(lx_sq),signal_frobenius_sq=float(n*p),
        finite_unordered_pairs=finite_pairs,
        # In a simple graph, all finite non-self distances are one iff every component is complete.
        finite_distances_have_values_above_one=bool(finite_pairs>edges))


def aggregate(records):
    if not records:raise ValueError('Empty union')
    scalar=('nodes','edges','components','cycle_rank','rwse20_sum','laplacian_frobenius_sq',
            'energy','lx_frobenius_sq','signal_frobenius_sq','finite_unordered_pairs')
    out={k:sum(r[k] for r in records) for k in scalar}
    out['graphs']=len(records)
    size=max(len(r['degree_hist']) for r in records);hist=np.zeros(size,dtype=np.int64)
    for r in records:hist[:len(r['degree_hist'])]+=r['degree_hist']
    out['degree_hist']=hist
    # A block with >100 eigenvalues contributes at most 100 to the global top 100.
    out['top100']=np.sort(np.concatenate([r['top100'] for r in records]))[::-1][:100]
    out['normalized_spectrum']=np.concatenate([r['normalized_spectrum'] for r in records])
    out['distance_variation']=bool(any(r['finite_distances_have_values_above_one'] for r in records))
    return out


def ree(f,c,count):
    if len(f)<count or len(c)<count:return None
    den=np.asarray(f[:count]);num=np.asarray(c[:count])
    return float(np.mean(abs(den-num)/den)) if np.all(den>1e-12) else None


def diagnostics(all_records,selected,common_count):
    original=aggregate(all_records)
    kept=aggregate([all_records[i] for i in selected]);selected_set=set(selected)
    removed=[r for i,r in enumerate(all_records) if i not in selected_set]
    # Do not subtract nearly equal energies/norms: sum removed blocks directly.
    re_numerator=sum(r['laplacian_frobenius_sq'] for r in removed)
    diff_lx_sq=sum(r['lx_frobenius_sq'] for r in removed)
    omitted_rw_sum=sum(r['rwse20_sum'] for r in removed)
    eo,ec=original['energy'],kept['energy']
    eps=abs(np.sqrt(ec/eo)-1) if eo>1e-12 else (0. if ec<=1e-12 else None)
    he=float(np.arccosh(1+diff_lx_sq*original['signal_frobenius_sq']/(2*eo*ec))) if eo>1e-12 and ec>1e-12 else None
    relative_re=re_numerator/original['laplacian_frobenius_sq'] if original['laplacian_frobenius_sq']>1e-12 else None
    size=max(len(original['degree_hist']),len(kept['degree_hist']))
    ho=np.pad(original['degree_hist'],(0,size-len(original['degree_hist'])))/original['nodes']
    hc=np.pad(kept['degree_hist'],(0,size-len(kept['degree_hist'])))/kept['nodes']
    do=2*original['edges']/original['nodes'];dc=2*kept['edges']/kept['nodes']
    ks=np.arange(size,dtype=float)
    scaled=wasserstein_distance(ks/do if do else np.zeros(size),ks/dc if dc else np.zeros(size),ho,hc)
    # Full-matrix deleted vertices become isolated zero blocks. Saved removed RWSE is reconstructed as zero.
    # Distances remain infinite for removed vertices, so only mutually finite pairs enter Spearman.
    mapped_spearman=1. if kept['finite_unordered_pairs']>=2 and kept['distance_variation'] else None
    out={
        'Graph count':kept['graphs'],
        'Graphs retained (%)':100*kept['graphs']/original['graphs'],
        'Nodes retained (%)':100*kept['nodes']/original['nodes'],
        'Edges retained (%)':100*kept['edges']/original['edges'] if original['edges'] else None,
        'Total nodes':kept['nodes'],'Total undirected edges':kept['edges'],
        'Disjoint-union mean degree':dc,'Mean degree per peptide graph':float(np.mean([2*all_records[i]['edges']/all_records[i]['nodes'] for i in selected])),
        'Total cycle rank':kept['cycle_rank'],'Mean cycle rank per peptide graph':kept['cycle_rank']/kept['graphs'],
        'Total connected components':kept['components'],
        'Degree-distribution TVD (union node-weighted)':float(.5*np.abs(ho-hc).sum()),
        'Mean-scaled degree Wasserstein (union mean scaling)':float(scaled),
        'Normalized-Laplacian spectrum Wasserstein (native unions)':float(wasserstein_distance(original['normalized_spectrum'],kept['normalized_spectrum'])),
        'Common-count REE (global union largest eigenvalues)':ree(original['top100'],kept['top100'],common_count),
        'Matched top-100 REE (global union)':ree(original['top100'],kept['top100'],100),
        'REE common eigenvalue count':common_count,
        'Relative reconstruction error (zero-padded union lift)':relative_re,
        'Categorical-signal feature-energy epsilon':float(eps) if eps is not None else None,
        'Categorical-signal hyperbolic error':he,
        'RWSE MAE step 20 (zero-padded; all original nodes)':float(omitted_rw_sum/original['nodes']),
        'RWSE MAE step 20 (retained nodes only)':0.,
        'Mapped-distance Spearman (mutually finite retained pairs)':mapped_spearman,
        'Original finite unordered nonself distance pairs':original['finite_unordered_pairs'],
        'Evaluated finite unordered nonself distance pairs':kept['finite_unordered_pairs'],
        'Finite-distance-pair coverage (%)':100*kept['finite_unordered_pairs']/original['finite_unordered_pairs'] if original['finite_unordered_pairs'] else None,
        'Original categorical Dirichlet energy':eo,
        'Retained categorical Dirichlet energy':ec,
        'Reconstruction squared Frobenius numerator':re_numerator,
    }
    return out


def validate_subset(originals,condensed,source_key,original_key):
    """Return original indices only for identical node-ordered topology/base signals."""
    lookup={}
    for i,g in enumerate(originals):
        key=original_key(i,g)
        if key in lookup:raise ValueError('Duplicate original source key: '+str(key))
        lookup[key]=i
    selected={};provenance={}
    for method,graphs in condensed.items():
        ids=[];learned=0
        for g in graphs:
            key=source_key(g)
            if key not in lookup:raise ValueError(f'{method}: unknown source {key}')
            i=lookup[key]
            if fingerprint(g)!=fingerprint(originals[i]):
                raise ValueError(f'{method}: source {key} has changed topology/node order/base categorical signals. This exact whole-block lift does not apply; no guessed mapping.')
            ids.append(i);learned+=int('x_cont' in asdict(g))
        if not ids or len(set(ids))!=len(ids):raise ValueError(f'{method}: empty or duplicate selected sources')
        selected[method]=ids
        provenance[method]=dict(selected_graphs=len(ids),source_indices=ids,
            verified_base_x_and_saved_edges=True,graphs_with_learned_x_cont=learned)
    return selected,provenance


def execute(args,dataset,originals,selected,provenance,input_hashes):
    device_info=check_device(args.device)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'audit.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import scipy
    identity=dict(version=VERSION,dataset=dataset,inputs=input_hashes,selected=selected,
        device=args.device,smoke=bool(args.smoke),numpy=np.__version__,scipy=scipy.__version__,
        code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    mp=out/'manifest.json'
    if mp.exists():
        if not args.resume or json.loads(mp.read_text())['identity']!=identity:
            raise ValueError('Existing output requires --resume and identical inputs/settings/code')
    elif any(p.name!='audit.lock' for p in out.iterdir()):raise ValueError('Nonempty output without manifest')
    manifest=dict(identity=identity,status='running',device=device_info,
        graph_scope='Original disjoint union versus a verified subset of whole blocks; graph deletion, not within-peptide coarsening',
        lift='R.T Lretained R; zero blocks on deleted original vertices',
        signals='One-hot base categorical atom features [9 fields]; retained Xc=R X. Learned x_cont/prot_emb/labels not measured by this diagnostic.',
        rwse='Saved directed unit edges/loops; zero dead rows. Deleted nodes zero-padded at t=20.',
        distances='Simple-undirected unweighted paths. Spearman on mutually finite retained nonself pairs only, with finite-pair coverage.',
        spectrum='Global largest combinatorial-Laplacian eigenvalues; NOT mean per-peptide REE',
        undefined='null with explicit reason; zero-energy denominators or constant/absent distance pairs are not fabricated')
    atomic(mp,manifest);atomic(out/'provenance_report.json',provenance);start=time.monotonic()
    # Smoke validates real retained and deleted blocks for every method, not unrelated samples.
    if args.smoke:
        sample=set()
        for ids in selected.values():
            sample.update(ids[:2]);keep=set(ids)
            omitted=next((i for i in range(len(originals)) if i not in keep),None)
            if omitted is not None:sample.add(omitted)
        sample=sorted(sample)
    else:sample=list(range(len(originals)))
    reindex={old:new for new,old in enumerate(sample)}
    working={m:[reindex[i] for i in ids if i in reindex] for m,ids in selected.items()}
    try:
        records=[]
        for j,i in enumerate(sample):
            path=out/'records'/f'{i:06d}.json';g=originals[i]
            if path.exists():r=json.loads(path.read_text())
            else:
                r=block_metrics(g,args.device);atomic(path,r)
            records.append(r)
            if (j+1)%20==0 or j+1==len(sample):
                print(f'AUDITED {dataset} original blocks {j+1}/{len(sample)}; {(time.monotonic()-start)/60:.1f} min',flush=True)
        n=sum(r['nodes'] for r in records)
        m=min(100,n,*[sum(records[i]['nodes'] for i in ids) for ids in working.values()])
        if m<1:raise ValueError('No common union eigenvalues')
        columns={'Original':diagnostics(records,list(range(len(records))),m)}
        for method,ids in working.items():columns[method]=diagnostics(records,ids,m)
        with (out/'comparison_table.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['property',*columns])
            for key in columns['Original']:
                values=[v[key] if v[key] is not None else 'undefined; see undefined_metrics.json' for v in columns.values()]
                w.writerow([key,*values])
        undefined={method:{key:'Metric denominator is zero, top-100 unavailable, or finite distances are absent/constant; consult definitions.'
            for key,value in values.items() if value is None} for method,values in columns.items()}
        atomic(out/'undefined_metrics.json',undefined)
        atomic(out/'results.json',columns)
        manifest.update(status='smoke_complete' if args.smoke else 'complete',minutes=(time.monotonic()-start)/60,
            sample_only=bool(args.smoke),audited_original_graphs=len(sample))
        atomic(mp,manifest)
    except Exception as e:
        manifest.update(status='failed',error=str(e));atomic(mp,manifest);raise
    print('Comparison saved:',out/'comparison_table.csv',flush=True)
    print(('SMOKE' if args.smoke else 'FULL')+f' {dataset} DISJOINT-UNION AUDIT COMPLETE',flush=True)
