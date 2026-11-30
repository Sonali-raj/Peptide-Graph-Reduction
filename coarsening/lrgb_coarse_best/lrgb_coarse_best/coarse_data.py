"""Read saved partitions; never computes a graph partition or changes edge topology."""
from pathlib import Path
import hashlib,json,os
METHODS=('UGC','SCAL','NOPE','GW-KGC','GB-CGNN')

def method_name(name):
    n=name.upper().replace('-','_')
    for token,method in [('GW_KGC','GW-KGC'),('GBCGNN','GB-CGNN'),('GB_CGNN','GB-CGNN'),('SCAL','SCAL'),('NOPE','NOPE'),('UGC','UGC')]:
        if token in n:return method
    return None

def find_candidates(roots,required):
    result={m:[] for m in METHODS};seen=set()
    for root in roots:
        if not root.exists():continue
        for base,dirs,_ in os.walk(root,followlinks=False):
            dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ('node_modules','__pycache__','lrgb_raw')]
            for d in list(dirs):
                if d.startswith('graphs_'):dirs.remove(d)
                if d.lower().startswith('coarsened_'):
                    dirs.remove(d)
                    if not d.lower().endswith('_fold1'):continue
                    path=(Path(base)/d).resolve();m=method_name(d)
                    if not m or path in seen:continue
                    seen.add(path);files={p.name for p in path.glob('*.pt')}
                    result[m].append(dict(path=str(path),files=len(files),required=len(required),missing=len(required-files),complete=required<=files))
    return result

def edge_features(fine,coarse,assignment,k):
    import numpy as np
    import lrgb_helpers as lrgb
    ei=lrgb.numpy_value(coarse['edge_index'],np.int64)
    if ei.ndim!=2 or ei.shape[0]!=2 or (ei.size and (ei.min()<0 or ei.max()>=k)):raise ValueError('Invalid saved coarse edges')
    keys=ei[0]*k+ei[1]
    if len(np.unique(keys))!=len(keys):raise ValueError('Duplicate coarse edges')
    if coarse.get('edge_features') is not None:
        v=lrgb.numpy_value(coarse['edge_features'],np.float32)
        if v.shape!=(ei.shape[1],14) or not np.isfinite(v).all():raise ValueError('Invalid saved edge_features')
        return ei,v
    original=lrgb.numpy_value(fine['edge_index'],np.int64)
    mapped=assignment[original[0]]*k+assignment[original[1]]
    positions={int(key):i for i,key in enumerate(keys)}
    sums=np.zeros((len(keys),13),np.float32);counts=np.zeros(len(keys),np.float32)
    bonds=lrgb.bond_one_hot(fine['edge_attr'])
    for j,key in enumerate(mapped):
        i=positions.get(int(key))
        if i is None:
            if assignment[original[0,j]]!=assignment[original[1,j]]:raise ValueError('Saved topology omits an inter-cluster bond')
            continue # Some saved methods discard intra-cluster edges.
        sums[i]+=bonds[j];counts[i]+=1
    if np.any(counts==0):raise ValueError('Coarse edge cannot be matched to original bonds')
    return ei,np.concatenate([sums/counts[:,None],np.log1p(counts[:,None])/np.log(2)],axis=1).astype(np.float32)

def make_graph(fine,coarse,prot):
    import numpy as np,torch
    import lrgb_helpers as lrgb,rwse_helpers as rw
    from torch_geometric.data import Data
    n=len(fine['node_feats']);k=len(coarse['node_feats'])
    if k<1 or k>n:raise ValueError('Invalid saved coarse node count')
    member=coarse.get('assignments',coarse.get('cluster'))
    if member is None:raise ValueError('Saved assignments/cluster missing; no recoarsening permitted')
    raw=lrgb.numpy_value(member).reshape(-1)
    a=raw.astype(np.int64)
    if not np.array_equal(a,raw) or len(a)!=n or a.min()<0 or a.max()>=k:raise ValueError('Invalid saved membership')
    mass=np.bincount(a,minlength=k).astype(np.float32)
    if (mass==0).any():raise ValueError('Empty saved cluster')
    savedmass=coarse.get('node_mass',coarse.get('coarse_node_size'))
    if savedmass is not None and not np.allclose(lrgb.numpy_value(savedmass).reshape(-1),mass):raise ValueError('Membership/node-mass mismatch')
    if not np.array_equal(lrgb.labels_from_graph(fine),lrgb.labels_from_graph(coarse)):raise ValueError('Original/coarse label mismatch')
    if fine.get('hash') is not None and coarse.get('hash') is not None and str(fine['hash'])!=str(coarse['hash']):raise ValueError('Original/coarse hash mismatch')
    ei,ef=edge_features(fine,coarse,a,k)
    return Data(x=rw.categorical_atom_composition(fine['node_feats'],a,k),edge_index=torch.from_numpy(ei.copy()),edge_attr=torch.from_numpy(ef.copy()),node_mass=torch.from_numpy(mass[:,None]),y=torch.from_numpy(lrgb.labels_from_graph(fine)).view(1,-1),prot=prot.view(1,-1)),n,k

def prepare(source,coarse_dir,destination,method):
    import copy,numpy as np,torch
    import tuned_core as core,lrgb_helpers as lrgb,rwse_helpers as rw
    target=destination/'prepared';target.mkdir(parents=True,exist_ok=True)
    saved=torch.load(source/'LRGB.pt',map_location='cpu',weights_only=False)
    raw=saved['raw'];protein=torch.load(source/'LRGB_prot.pt',map_location='cpu',weights_only=False)
    lookup=dict(zip(protein['sequences'],protein['embeddings']))
    data={};nodes=0;coarsenodes=0
    h=hashlib.sha256(('coarse-best-v1/'+saved['digest']+'/'+str(coarse_dir)).encode())
    for split,graphs in raw.items():
        data[split]=[]
        for i,fine in enumerate(graphs):
            prot=lookup[fine['sequence']].float()
            if prot.numel()!=1024 or not torch.isfinite(prot).all():raise ValueError('Invalid frozen ProtT5 cache')
            if split=='train':
                fold,index=fine['sample_id'].split('/')
                path=coarse_dir/f'{fold}_{int(index):06d}.pt'
                # Hash exact file contents so changed inputs cannot silently reuse results.
                blob=path.read_bytes();h.update(blob)
                coarse=torch.load(path,map_location='cpu',weights_only=False)
                if not isinstance(coarse,dict):raise ValueError(f'Expected saved numpy-dict format: {path}')
                declared=method_name(str(coarse.get('method',''))+' '+str(coarse.get('coarsening_method','')))
                if declared and declared!=method:raise ValueError(f'Wrong saved method in {path}')
                b,n,k=make_graph(fine,coarse,prot);nodes+=n;coarsenodes+=k
            else:
                b=lrgb.fine_graph_data(fine,prot);n=len(fine['node_feats'])
                b.x=rw.categorical_atom_composition(fine['node_feats'],np.arange(n),n)
            data[split].append(b)
            if (i+1)%1000==0:print(f'{method}: {split} checked {i+1}/{len(graphs)}',flush=True)
    digest=h.hexdigest();audit=dict(saved['audit']);audit.update(method=method,coarse_train_directory=str(coarse_dir),protocol='coarsened train / original validation / original test',original_train_nodes=nodes,coarse_train_nodes=coarsenodes,train_node_retention_ratio=coarsenodes/nodes,atom_encoding='mean categorical composition from saved membership',rwse_policy='20-step RWSE recomputed on saved topology; same unweighted topology normalization as original model',node_retention_ratio={'train':coarsenodes/nodes,'val':1.0,'test':1.0})
    core.torch_save(dict(raw=raw,digest=digest,audit=audit),target/'LRGB.pt')
    core.torch_save(dict(data=data,digest=digest),target/'LRGB_graphs.pt')
    rdata={}
    original_rw=source/'LRGB_rwse.pt'
    existing=torch.load(original_rw,map_location='cpu',weights_only=False) if original_rw.exists() else None
    if existing and existing['digest']!=saved['digest']:raise ValueError('Original RWSE cache digest mismatch')
    for split,graphs in data.items():
        if split!='train' and existing:
            rdata[split]=existing['data'][split]
            if len(rdata[split])!=len(graphs):raise ValueError('Original RWSE split count mismatch')
            for original,expected in zip(rdata[split],graphs):
                if not torch.equal(original.y,expected.y) or not torch.equal(original.edge_index,expected.edge_index):raise ValueError('Original RWSE cache graph-order mismatch')
            continue
        rdata[split]=[]
        for i,b in enumerate(graphs):
            d=copy.copy(b);d.rwse=rw.compute_rwse(d.edge_index,d.num_nodes);d.edge_weight=rw.normalized_edge_weights(d.edge_index,d.num_nodes)
            rdata[split].append(d)
            if (i+1)%1000==0:print(f'{method}: RWSE {split} {i+1}/{len(graphs)}',flush=True)
    core.torch_save(dict(data=rdata,digest=digest),target/'LRGB_rwse.pt')
    core.torch_save(protein,target/'LRGB_prot.pt');core.atomic_json(audit,target/'audit.json')
    return audit
