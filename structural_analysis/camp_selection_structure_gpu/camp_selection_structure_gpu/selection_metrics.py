"""Paired structural diagnostics for saved induced node-selection graphs."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import spearmanr, wasserstein_distance
from spectral import graph, signals, energy, sqnorm, STEPS


def arr(v):
    return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)


def numpy_graph(g):
    h=dict(g)
    for key in ('node_feats','edge_index','edge_attr','labels','selected_original_nodes'):
        if key in h:h[key]=arr(h[key])
    return h


def validate(original, selected, method, ratio):
    f,c=numpy_graph(original),numpy_graph(selected)
    if str(f['hash'])!=str(c['hash']) or f['sequence']!=c['sequence']:
        raise ValueError('Original/selected graph identity mismatch')
    if c.get('selection_method')!=method:raise ValueError('Wrong selection method')
    ids=arr(c['selected_original_nodes']).reshape(-1)
    if not np.array_equal(ids,ids.astype(np.int64)):raise ValueError('Noninteger selected IDs')
    ids=ids.astype(np.int64);n=len(f['node_feats']);k=len(ids)
    if len(set(ids))!=k or k!=int(np.ceil(n*ratio)) or k<1 or ids.min()<0 or ids.max()>=n:
        raise ValueError('Invalid retained original node IDs or ratio')
    if c.get('original_num_nodes')!=n:raise ValueError('Original node count changed')
    for key in ('labels',):
        if not np.array_equal(f[key].reshape(-1),c[key].reshape(-1)):raise ValueError('Labels changed')
    if not np.array_equal(c['node_feats'],f['node_feats'][ids]):raise ValueError('Selected atom features changed')
    remap=np.full(n,-1,dtype=np.int64);remap[ids]=np.arange(k)
    edges=f['edge_index'].astype(np.int64)
    mask=(remap[edges[0]]>=0)&(remap[edges[1]]>=0)
    if not np.array_equal(c['edge_index'],remap[edges[:,mask]]):raise ValueError('Selected graph is not the saved induced subgraph')
    if not np.array_equal(c['edge_attr'],f['edge_attr'][mask]):raise ValueError('Selected bond features changed')
    return f,c,ids


def descriptors(g):
    A=g['A'];n=A.shape[0];e=A.nnz//2
    degree=np.asarray(A.sum(axis=1)).ravel()
    components=connected_components(A,directed=False,return_labels=False)
    return dict(nodes=n,edges=int(e),mean_degree=float(degree.mean()),
                cycle_rank=int(e-n+components),components=int(components),
                isolated_nodes=int(np.sum(degree==0)))


def distances(f,c,ids,pairs,seed):
    """Same retained node pairs in both graphs. Unreachable pairs counted separately."""
    k=len(ids)
    if k<2:return dict(mapped_distance_Spearman=None,distance_evaluated_pairs=0,
                        distance_both_reachable_pairs=0,distance_lost_reachability_pairs=0,
                        distance_fine_unreachable_pairs=0,distance_all_pairs_evaluated=1)
    rng=np.random.default_rng(seed);total=k*(k-1)//2
    exact = pairs == 0 or total <= pairs
    if exact:
        groups = ((u, np.arange(u+1,k)) for u in range(k-1))
        sampled = total
    else:
        chosen=set()
        while len(chosen)<pairs:
            u,v=rng.choice(k,2,replace=False);chosen.add((min(u,v),max(u,v)))
        pairs_array=np.array(sorted(chosen))
        groups = ((u, pairs_array[pairs_array[:,0]==u,1]) for u in np.unique(pairs_array[:,0]))
        sampled = len(pairs_array)
    # Required BFS sources, vectorized target comparisons; no N*N distances.
    x=[];y=[];lost=0;fine_unreachable=0
    for u,targets in groups:
        fd=shortest_path(f['A'],directed=False,unweighted=True,indices=int(ids[u]))[ids[targets]]
        cd=shortest_path(c['A'],directed=False,unweighted=True,indices=int(u))[targets]
        ff=np.isfinite(fd);cc=np.isfinite(cd);both=ff & cc
        fine_unreachable+=int(np.sum(~ff));lost+=int(np.sum(ff & ~cc))
        x.extend(fd[both].tolist());y.extend(cd[both].tolist())
    rho=float(spearmanr(x,y).statistic) if len(x)>=2 and np.ptp(x)>0 and np.ptp(y)>0 else None
    return dict(mapped_distance_Spearman=rho,distance_evaluated_pairs=sampled,
                distance_both_reachable_pairs=len(x),distance_lost_reachability_pairs=lost,
                distance_fine_unreachable_pairs=fine_unreachable,distance_all_pairs_evaluated=int(exact))


def compare(f,c,ids,X,count,pairs,seed):
    n,k=f['L'].shape[0],c['L'].shape[0]
    R=sparse.csr_matrix((np.ones(k),(np.arange(k),ids)),shape=(k,n))
    Xc=X[ids];lift=R.T@c['L']@R
    norm=sqnorm(f['L']);re=sqnorm(f['L']-lift)
    ef,ec=energy(f['L'],X),energy(c['L'],Xc)
    diff=f['L']@X-R.T@(c['L']@Xc)
    he=float(np.arccosh(1+float(np.sum(diff*diff))*float(np.sum(X*X))/(2*ef*ec))) if ef>1e-12 and ec>1e-12 else None
    df=np.asarray(f['A'].sum(axis=1)).ravel();dc=np.asarray(c['A'].sum(axis=1)).ravel()
    bins=int(max(df.max(initial=0),dc.max(initial=0)))+1
    pf=np.bincount(df.astype(int),minlength=bins)/n;pc=np.bincount(dc.astype(int),minlength=bins)/k
    denom=f['top'][:count]
    def ree(q):
        return float(np.mean(abs(f['top'][:q]-c['top'][:q])/f['top'][:q])) if np.all(f['top'][:q]>1e-12) else None
    m=dict(node_retention=k/n,edge_retention=c['A'].nnz/f['A'].nnz if f['A'].nnz else None,
           degree_distribution_TVD=float(.5*abs(pf-pc).sum()),
           mean_scaled_degree_Wasserstein=float(wasserstein_distance(df/df.mean() if df.mean()>0 else df,
                                                                    dc/dc.mean() if dc.mean()>0 else dc)),
           normalized_spectrum_Wasserstein=float(wasserstein_distance(f['spectrum'],c['spectrum'])),
           REE_common=ree(count),common_eigenvalue_count=count,
           REE_top100_matched=ree(100) if count==100 else None,
           HE=he,HE_denominator_zero=int(ef<=1e-12 or ec<=1e-12),
           RE_squared_Frobenius=re,relative_RE=re/norm if norm>1e-24 else None,
           DE_original=ef,DE_selected=ec,DE_relative_error=abs(ec-ef)/ef if ef>1e-12 else None,
           epsilon_feature_energy=abs(np.sqrt(ec/ef)-1) if ef>1e-12 else (0. if ec<=1e-12 else None))
    for j,t in enumerate(STEPS):m[f'RWSE_MAE_step{t}']=float(abs(f['rwse'][ids,j]-c['rwse'][:,j]).mean())
    m.update(distances(f,c,ids,pairs,seed))
    return m


def audit_one(task):
    fine,reduced,vocab,pairs,seed=task[:5]
    device=task[5] if len(task)>5 else 'cpu'
    from gpu_engine import compute
    f=compute(fine,device);X=signals(fine,vocab)
    count=min(100,len(fine['node_feats']),*(len(c['node_feats']) for c in reduced.values()))
    rows=[dict(method='Original',**descriptors(f))]
    for method,craw in reduced.items():
        _,craw,ids=validate(fine,craw,method,.5)
        c=compute(craw,device)
        rows.append(dict(method=method,**descriptors(c),**compare(f,c,ids,X,count,pairs,seed)))
    return rows
