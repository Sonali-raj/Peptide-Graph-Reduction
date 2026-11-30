"""CAMP saved-coarsening graph adapter and structural metrics; no coarsening."""
import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import spearmanr, wasserstein_distance
from spectral import graph, signals, paired


def array(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)


def original_graph(g):
    out=dict(g)
    for key in ('node_feats','edge_index','edge_attr','labels'):out[key]=array(g[key])
    if out['node_feats'].ndim!=2 or out['node_feats'].shape[1]!=9:raise ValueError('Expected 9 original OGB atom columns')
    n=len(out['node_feats']);ei=out['edge_index']
    if ei.ndim!=2 or ei.shape[0]!=2 or not np.array_equal(ei,ei.astype(np.int64)):raise ValueError('Bad original edges')
    if ei.size and (ei.min()<0 or ei.max()>=n):raise ValueError('Original edge endpoint out of range')
    if out['edge_attr'].shape!=(ei.shape[1],3):raise ValueError('Expected 3 original bond columns')
    if out['labels'].size!=1 or out['labels'].reshape(-1)[0] not in (0,1):raise ValueError('Expected a binary CAMP label')
    if not out.get('hash') or not out.get('sequence'):raise ValueError('Missing CAMP graph identity')
    return out


def coarse_graph(f,c):
    """Actual CAMP cache contains assignments/edges, not node_feats."""
    n=len(f['node_feats'])
    if str(c.get('hash'))!=str(f['hash']):raise ValueError('Fine/coarse graph hash mismatch')
    if 'labels' in c and not np.array_equal(array(c['labels']).reshape(-1),f['labels'].reshape(-1)):
        raise ValueError('Fine/coarse label mismatch')
    if 'source_num_nodes' in c and int(c['source_num_nodes'])!=n:raise ValueError('Source node count changed')
    raw=array(c['assignments']).reshape(-1);a=raw.astype(np.int64)
    if len(a)!=n or not np.array_equal(raw,a) or a.min()<0:raise ValueError('Invalid assignments')
    k=int(a.max())+1
    if k>n or np.any(np.bincount(a,minlength=k)==0):raise ValueError('Empty/extra cluster')
    ei=array(c['edge_index'])
    if ei.ndim!=2 or ei.shape[0]!=2 or not np.array_equal(ei,ei.astype(np.int64)):raise ValueError('Bad coarse edge indices')
    ei=ei.astype(np.int64)
    if ei.size and (ei.min()<0 or ei.max()>=k):raise ValueError('Coarse edge out of range')
    underlying=set(map(tuple,a[f['edge_index'].astype(np.int64)].T.tolist()))
    if any(tuple(e) not in underlying for e in ei.T.tolist()):raise ValueError('Coarse edge lacks an original underlying bond, contrary to the inspected training featurizer')
    # Empty feature columns are a node-count carrier only. Features for all
    # energy/HE calculations are Xc=P X derived from ORIGINAL one-hot features.
    proxy=dict(node_feats=np.empty((k,0)),edge_index=ei)
    return proxy,a


def descriptors(g):
    A=g['A'];n=A.shape[0];e=int(A.nnz//2)
    comp=int(connected_components(A,directed=False,return_labels=False))
    return dict(nodes=n,edges=e,mean_degree=float(A.sum()/n),cycle_rank=e-n+comp,
                components=comp,isolated_nodes=int(np.sum(np.asarray(A.sum(axis=1)).ravel()==0)))


def degree_errors(f,c):
    df=np.asarray(f['A'].sum(axis=1)).ravel();dc=np.asarray(c['A'].sum(axis=1)).ravel()
    bins=int(max(df.max(initial=0),dc.max(initial=0)))+1
    pf=np.bincount(df.astype(int),minlength=bins)/len(df)
    pc=np.bincount(dc.astype(int),minlength=bins)/len(dc)
    return dict(degree_distribution_TVD=float(.5*np.abs(pf-pc).sum()),
                mean_scaled_degree_Wasserstein=float(wasserstein_distance(
                    df/df.mean() if df.mean()>0 else df,dc/dc.mean() if dc.mean()>0 else dc)))


def mapped_distances(fdist,c,a):
    """ALL unordered original node pairs, including same-cluster pairs."""
    n=len(a);cdist=shortest_path(c['A'],directed=False,unweighted=True)
    xs=[];ys=[];lost=0;fine_unreachable=0;valid=0
    for u in range(n-1):
        x=fdist[u,u+1:];y=cdist[a[u],a[u+1:]]
        fx=np.isfinite(x);fy=np.isfinite(y);both=fx&fy
        lost+=int(np.sum(fx & ~fy));fine_unreachable+=int(np.sum(~fx));valid+=int(np.sum(both))
        xs.append(x[both]);ys.append(y[both])
    x=np.concatenate(xs) if xs else np.array([]);y=np.concatenate(ys) if ys else np.array([])
    rho=float(spearmanr(x,y).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None
    return dict(mapped_distance_Spearman=rho,distance_total_pairs=n*(n-1)//2,
                distance_both_reachable_pairs=valid,distance_lost_reachability_pairs=lost,
                distance_original_unreachable_pairs=fine_unreachable,distance_all_pairs_evaluated=1)


def audit_one(task):
    fine,saved,vocab,ree_methods=task
    proxies={m:coarse_graph(fine,c) for m,c in saved.items()}
    count=min(100,len(fine['node_feats']),*(len(proxies[m][0]['node_feats']) for m in ree_methods))
    f=graph(fine);X=signals(fine,vocab)
    fdist=shortest_path(f['A'],directed=False,unweighted=True)
    rows=[{'method':'Original',**descriptors(f),**f['metrics']}]
    profiles={'Original':f['top'].tolist()}
    for method,(raw,a) in proxies.items():
        c=graph(raw)
        safe_count=min(count,len(c['top']))
        metrics,_=paired(f,c,a,X,safe_count)
        included=method in ree_methods
        common=metrics.pop('REE_topcommon')
        metrics['REE_common']=common if included else None
        raw100=metrics.pop('REE_top100')
        metrics['REE_top100_matched']=raw100 if included and count==100 else None
        metrics['common_top_count']=count if included else None
        metrics['REE_included_method']=int(included)
        metrics.update(degree_errors(f,c));metrics.update(mapped_distances(fdist,c,a))
        rows.append({'method':method,**descriptors(c),**c['metrics'],**metrics})
        profiles[method]=c['top'].tolist()
    return dict(rows=rows,top_combinatorial_eigenvalues=profiles)
