"""Compare blockwise formulas with explicit dense unions on small graphs."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import laplacian,shortest_path
from scipy.stats import spearmanr,wasserstein_distance
import union_engine as U


def graph(n,pairs,offset=0,loop=False):
    edges=[(u,v) for u,v in pairs for u,v in ((u,v),(v,u))]
    if loop:edges.append((0,0))
    x=(np.arange(n*9).reshape(n,9)+offset)%3
    # Mix constant and changing categorical columns.
    x[:,0]=0
    e=np.array(edges,dtype=int).T if edges else np.empty((2,0),int)
    return dict(x=x,edge_index=e)


def test_dense_reference():
    graphs=[graph(3,[(0,1),(1,2)],loop=True),
            graph(3,[(0,1),(1,2),(2,0)],1),graph(4,[(0,1),(1,2),(2,3)],2)]
    # Ensure signals contain nonzero Dirichlet energies.
    for g in graphs:g['x'][:,1]=np.arange(len(g['x']))%3
    records=[U.block_metrics(g) for g in graphs]
    chosen=[1,2];m=7;result=U.diagnostics(records,chosen,m)
    A=sparse.block_diag([U.adjacency(len(g['x']),g['edge_index']) for g in graphs],format='csr')
    L=sparse.csr_matrix(laplacian(A,normed=False));Ln=sparse.csr_matrix(laplacian(A,normed=True))
    ids=np.arange(3,10);R=sparse.csr_matrix((np.ones(len(ids)),(np.arange(len(ids)),ids)),shape=(7,10))
    Lc=R@L@R.T;lift=R.T@Lc@R
    x=np.concatenate([g['x'] for g in graphs]);X=np.concatenate([(x[:,j,None]==np.unique(x[:,j])[None,:]).astype(float) for j in range(9)],axis=1)
    Xc=R@X;eo=float(np.sum(X*(L@X)));ec=float(np.sum(Xc*(Lc@Xc)))
    diff=L@X-lift@X
    re=float((L-lift).multiply(L-lift).sum()/L.multiply(L).sum())
    eps=abs(np.sqrt(ec/eo)-1)
    he=float(np.arccosh(1+np.sum(diff*diff)*np.sum(X*X)/(2*eo*ec)))
    np.testing.assert_allclose(result['Relative reconstruction error (zero-padded union lift)'],re,atol=1e-12)
    np.testing.assert_allclose(result['Categorical-signal feature-energy epsilon'],eps,atol=1e-12)
    np.testing.assert_allclose(result['Categorical-signal hyperbolic error'],he,atol=1e-12)
    f=eigvalsh(L.toarray())[::-1];c=eigvalsh(Lc.toarray())[::-1]
    np.testing.assert_allclose(result['Common-count REE (global union largest eigenvalues)'],np.mean(abs(f[:m]-c[:m])/f[:m]),atol=1e-12)
    np.testing.assert_allclose(U.aggregate(records)['top100'],np.maximum(f,0),atol=1e-12)
    actual_rw=np.concatenate([U.rw20(len(g['x']),g['edge_index'],'cpu') for g in graphs])
    lifted_rw=np.zeros(10);lifted_rw[ids]=actual_rw[ids]
    np.testing.assert_allclose(result['RWSE MAE step 20 (zero-padded; all original nodes)'],np.mean(abs(actual_rw-lifted_rw)),atol=1e-12)
    distances=shortest_path(A,directed=False)
    keep=np.zeros(10,bool);keep[ids]=True
    original_mask=np.triu(np.isfinite(distances),1)
    evaluated=original_mask & keep[:,None] & keep[None,:]
    np.testing.assert_allclose(result['Finite-distance-pair coverage (%)'],100*evaluated.sum()/original_mask.sum())
    np.testing.assert_allclose(result['Mapped-distance Spearman (mutually finite retained pairs)'],spearmanr(distances[evaluated],distances[evaluated]).statistic)
    wd=wasserstein_distance(eigvalsh(Ln.toarray()),eigvalsh(laplacian(R@A@R.T,normed=True).toarray()))
    np.testing.assert_allclose(result['Normalized-Laplacian spectrum Wasserstein (native unions)'],wd,atol=1e-12)
    clique=U.diagnostics(records,[1],3)
    assert clique['Mapped-distance Spearman (mutually finite retained pairs)'] is None
    allsame=U.diagnostics(records,list(range(3)),m)
    for key in ('Relative reconstruction error (zero-padded union lift)','Categorical-signal feature-energy epsilon',
                'Categorical-signal hyperbolic error','RWSE MAE step 20 (zero-padded; all original nodes)'):
        assert allsame[key]==0
    return graphs


def test_validation_and_resume(graphs):
    for i,g in enumerate(graphs):g['source_path']=f'train/{i}'
    key=lambda g:g['source_path']
    selected,proof=U.validate_subset(graphs,{'method':[graphs[1],graphs[2]]},key,lambda i,g:key(g))
    assert selected['method']==[1,2]
    changed={**graphs[1],'edge_index':np.empty((2,0),int)}
    try:U.validate_subset(graphs,{'method':[changed]},key,lambda i,g:key(g))
    except ValueError:pass
    else:raise AssertionError('Changed topology accepted without mapping')
    with tempfile.TemporaryDirectory() as td:
        a=SimpleNamespace(device='cpu',out=Path(td)/'audit',resume=False,smoke=False)
        with contextlib.redirect_stdout(io.StringIO()):U.execute(a,'TOY',graphs,selected,proof,{'fixture':'fixed'})
        records=list((a.out/'records').glob('*.json'));mtimes=[p.stat().st_mtime_ns for p in records]
        a.resume=True
        with contextlib.redirect_stdout(io.StringIO()):U.execute(a,'TOY',graphs,selected,proof,{'fixture':'fixed'})
        assert mtimes==[p.stat().st_mtime_ns for p in records]
        assert json.loads((a.out/'manifest.json').read_text())['status']=='complete'
        a.smoke=True
        try:U.execute(a,'TOY',graphs,selected,proof,{'fixture':'fixed'})
        except ValueError:pass
        else:raise AssertionError('Different smoke setting reused full output')
    z=U.block_metrics(dict(x=np.zeros((1,9),int),edge_index=np.empty((2,0),int)))
    undefined=U.diagnostics([z],[0],1)
    assert undefined['Categorical-signal hyperbolic error'] is None
    assert undefined['Relative reconstruction error (zero-padded union lift)'] is None


if __name__=='__main__':
    graphs=test_dense_reference();test_validation_and_resume(graphs)
    print('PASS: dense-reference REE, reconstruction, epsilon, hyperbolic, RWSE, spectrum, distance coverage, ancestry and resume')
