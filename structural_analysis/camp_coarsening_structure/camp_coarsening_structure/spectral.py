"""FGC-style diagnostics; equations (4)-(9), Kumar et al., JMLR 24 (2023).
Engineering convention: simple undirected unit-weight topology; categorical
atom signals are one-hot per field. No chemical category IDs are averaged.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh, ArpackNoConvergence

STEPS = (1, 2, 4, 8, 16, 20)


def topology(raw):
    n = len(raw['node_feats'])
    ei = np.asarray(raw['edge_index'], dtype=np.int64)
    if n < 1 or ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError('Invalid graph shape')
    if ei.size and (ei.min() < 0 or ei.max() >= n):
        raise ValueError('Invalid node index')
    A = sparse.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n,n))
    A = A.maximum(A.T)
    A.setdiag(0); A.eliminate_zeros(); A.data[:] = 1
    return A


def top_eigenvalues(L, count):
    """Largest algebraic eigenvalues descending; no size cutoff or silent skip."""
    n = L.shape[0]; count = min(count, n)
    if L.nnz == 0:
        return np.zeros(count)
    if n <= 256 or count >= n-1:
        return np.maximum(eigvalsh(L.toarray(), check_finite=False)[-count:][::-1], 0)
    # Reject incomplete ARPACK results; retry, then fail the job visibly.
    rng = np.random.default_rng(42)
    for mult in (1, 4):
        try:
            val = eigsh(L, k=count, which='LA', return_eigenvectors=False,
                        v0=rng.normal(size=n), tol=1e-9,
                        maxiter=mult*max(5000, 20*n),
                        ncv=min(n, max(2*count+1, 40)))
            return np.maximum(np.sort(val)[::-1], 0)
        except ArpackNoConvergence:
            if mult == 4:
                raise


def rwse(raw, block=64):
    """Exact mathematical diag(P^t), up to floating point, via blocks of I.
    Uses saved directed unit edges including self loops. Duplicates fail loudly.
    O(n*block) dense working memory, rather than a full dense power.
    """
    n = len(raw['node_feats']); ei = np.asarray(raw['edge_index'], dtype=np.int64)
    if len(set(zip(*ei))) != ei.shape[1]:
        raise ValueError('Duplicate directed edges: RWSE convention needs explicit resolution')
    A = sparse.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n,n))
    d = np.asarray(A.sum(axis=1)).ravel()
    P = sparse.diags(np.divide(1., d, out=np.zeros(n), where=d>0)) @ A
    out = np.empty((n, len(STEPS)))
    for start in range(0,n,block):
        ids = np.arange(start,min(n,start+block)); columns=np.arange(len(ids))
        v = np.zeros((n,len(ids))); v[ids,columns]=1
        for t in range(1,max(STEPS)+1):
            v = P @ v
            if t in STEPS: out[ids,STEPS.index(t)] = v[ids,columns]
    return out


def graph(raw, top=100, block=64):
    A = topology(raw); L = sparse.csr_matrix(laplacian(A, normed=False))
    Ln = sparse.csr_matrix(laplacian(A, normed=True))
    # Full spectrum on EVERY graph. Dense eigenvalue computation can be slow.
    spectrum = np.clip(eigvalsh(Ln.toarray(), check_finite=False), 0, 2)
    r = rwse(raw,block)
    values = dict(nodes=A.shape[0], edges=int(A.nnz//2),
                  normalized_lambda2=float(spectrum[1]) if len(spectrum)>1 else None,
                  normalized_lambda_max=float(spectrum[-1]),
                  full_spectrum_computed=1, saved_edge_rwse_computed=1)
    for t in (1,5,10): values[f'normalized_heat_trace_per_node_t{t}']=float(np.exp(-t*spectrum).mean())
    for i,t in enumerate(STEPS): values[f'rwse_mean_step{t}']=float(r[:,i].mean())
    return dict(A=A,L=L,Ln=Ln,spectrum=spectrum,top=top_eigenvalues(L,top),rwse=r,metrics=values)


def signals(raw, vocab):
    x = np.asarray(raw['node_feats'])
    if x.ndim!=2 or x.shape[1]!=len(vocab) or not np.isfinite(x).all():
        raise ValueError('Invalid original categorical node features')
    if not np.array_equal(x,x.astype(np.int64)):
        raise ValueError('Original features must be integer categorical codes')
    return np.concatenate([(x[:,j,None] == np.array(v)[None,:]).astype(float)
                           for j,v in enumerate(vocab)],axis=1)


def energy(L,X):
    value=float(np.sum(X*(L@X)))
    if value < -1e-8: raise ValueError('Negative energy')
    return max(value,0.)


def sqnorm(M):
    return float(M.multiply(M).sum())


def paired(f,c,a,X,m):
    """C[n,k]=hard membership; P[k,n]=cluster average; lift=P.T Lc P."""
    from scipy.stats import wasserstein_distance
    n,k = f['L'].shape[0],c['L'].shape[0]
    mass = np.bincount(a,minlength=k).astype(float)
    C = sparse.csr_matrix((np.ones(n),(np.arange(n),a)),shape=(n,k))
    P = sparse.diags(1/mass) @ C.T
    Xc = P @ X
    ef,ec = energy(f['L'],X),energy(c['L'],Xc)
    LXlift = P.T @ (c['L'] @ Xc)
    diff = f['L']@X-LXlift
    # Frobenius norm of lift without materializing n*n:
    # P P.T = diag(1/mass); <L,P.T Lc P>=<P L P.T,Lc>.
    weighted=c['L'].multiply((1/np.sqrt(mass))[:,None]).multiply((1/np.sqrt(mass))[None,:])
    normfine=sqnorm(f['L']); normlift=sqnorm(weighted)
    cross=float((P@f['L']@P.T).multiply(c['L']).sum())
    re=max(0., normfine+normlift-2*cross)
    he=float(np.arccosh(1+float(np.sum(diff*diff))*float(np.sum(X*X))/(2*ef*ec))) if ef>1e-12 and ec>1e-12 else None
    eps=abs(np.sqrt(ec/ef)-1) if ef>1e-12 else (0. if ec<=1e-12 else None)
    out=dict(nodes_original=n,nodes_coarse=k,node_retention=k/n,
             common_top_count=m,DE_original=ef,DE_coarse=ec,
             DE_absolute_difference=abs(ec-ef),
             DE_relative_error=abs(ec-ef)/ef if ef>1e-12 else None,
             epsilon_feature_energy=eps,epsilon_denominator_zero=int(ef<=1e-12),
             HE=he,HE_denominator_zero=int(ef<=1e-12 or ec<=1e-12),
             RE_squared_Frobenius=re,RE_log_natural=float(np.log(re)) if re>0 else None,
             RE_is_zero=int(re==0),RE_relative_squared=re/normfine if normfine>0 else None,
             feature_reconstruction_relative_Frobenius=float(np.linalg.norm(X-C@Xc)/np.linalg.norm(X)) if np.linalg.norm(X)>0 else None,
             cluster_mass_min=float(mass.min()),cluster_mass_max=float(mass.max()),
             cluster_mass_CV=float(mass.std()/mass.mean()),
             CTC_offdiagonal_Frobenius=0.,CTC_diagonal_sum=float(mass.sum()),
             normalized_spectrum_Wasserstein=float(wasserstein_distance(f['spectrum'],c['spectrum'])))
    # m is held equal across all five methods WITHIN each original graph ID.
    for q,label in ((m,'common'),(100,'100')):
        usable=q<=min(len(f['top']),len(c['top']))
        denom=f['top'][:q]
        out[f'REE_top{label}']=float(np.mean(abs(f['top'][:q]-c['top'][:q])/denom)) if usable and np.all(denom>1e-12) else None
    # Original audit's normalized projection diagnostic, now without the size cap.
    Q=sparse.diags(1/np.sqrt(mass))@C.T
    projected=Q@f['Ln']@Q.T
    den=sqnorm(projected)
    out['projected_normalized_laplacian_relative_Frobenius']=np.sqrt(sqnorm(c['Ln']-projected)/den) if den>1e-24 else None
    rng=np.random.default_rng(42); z=rng.normal(size=(k,16))
    efp=np.sum(z*(projected@z),axis=0); ecp=np.sum(z*(c['Ln']@z),axis=0)
    valid=efp>1e-12
    out['probe_Dirichlet_energy_mean_relative_error']=float(np.mean(abs(ecp[valid]-efp[valid])/efp[valid])) if valid.any() else None
    for i,t in enumerate(STEPS): out[f'rwse_lifted_MAE_step{t}']=float(abs(f['rwse'][:,i]-c['rwse'][a,i]).mean())
    return out,mass
