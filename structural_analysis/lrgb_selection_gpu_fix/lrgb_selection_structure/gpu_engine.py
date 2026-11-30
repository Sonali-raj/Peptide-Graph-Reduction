"""Optional CUDA double-precision spectra and exact block RWSE; CPU graph metrics."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import laplacian
import spectral
import warnings
from scipy.linalg import eigvalsh as cpu_eigvalsh


def robust_eigvalsh(matrix, device, label):
    """Exact full spectrum; retry a failed CUDA solve on CPU without jitter."""
    import torch
    dense = np.asarray(matrix.toarray(), dtype=np.float64)
    if not np.isfinite(dense).all():
        raise ValueError(f'{label}: non-finite Laplacian entries')
    if not np.allclose(dense, dense.T, rtol=0, atol=1e-12):
        raise ValueError(f'{label}: asymmetric Laplacian')
    try:
        values = torch.linalg.eigvalsh(
            torch.as_tensor(dense, dtype=torch.float64, device=device)
        ).cpu().numpy()
        if np.isfinite(values).all():
            return values
        reason = 'non-finite GPU eigenvalues'
    except torch._C._LinAlgError as exc:
        reason = str(exc)
    warnings.warn(f'{label}: GPU eigensolver failed ({reason}); '
                  f'retrying full {dense.shape[0]}-node spectrum on CPU',
                  RuntimeWarning, stacklevel=2)
    for driver in ('evr', 'evd'):
        try:
            values = cpu_eigvalsh(dense, driver=driver, check_finite=True)
        except np.linalg.LinAlgError:
            if driver == 'evd':
                raise
            continue
        if not np.isfinite(values).all():
            raise ValueError(f'{label}: non-finite CPU eigenvalues')
        return values


def compute(raw,device='cpu',block=64):
    if device=='cpu':return spectral.graph(raw,100,block)
    import torch
    A=spectral.topology(raw);L=sparse.csr_matrix(laplacian(A,normed=False));Ln=sparse.csr_matrix(laplacian(A,normed=True))
    n=A.shape[0];ei=np.asarray(raw['edge_index'],dtype=np.int64)
    if len(set(zip(*ei)))!=ei.shape[1]:raise ValueError('Duplicate directed edges: RWSE semantics require resolution')
    with torch.no_grad():
        val=robust_eigvalsh(Ln,device,'Normalized Laplacian')
        spectrum=np.clip(val,0,2)
        full=robust_eigvalsh(L,device,'Combinatorial Laplacian')
        top=np.maximum(full[::-1][:100],0).copy()
        degree=np.bincount(ei[0],minlength=n)
        inverse=np.divide(1.,degree,out=np.zeros(n),where=degree>0)
        P=torch.sparse_coo_tensor(torch.as_tensor(ei,device=device),
             torch.as_tensor(inverse[ei[0]],dtype=torch.float64,device=device),(n,n),device=device).coalesce()
        rw=torch.empty((n,len(spectral.STEPS)),dtype=torch.float64,device=device)
        for start in range(0,n,block):
            ids=torch.arange(start,min(n,start+block),device=device);cols=torch.arange(len(ids),device=device)
            v=torch.zeros((n,len(ids)),dtype=torch.float64,device=device);v[ids,cols]=1
            for t in range(1,21):
                v=torch.sparse.mm(P,v)
                if t in spectral.STEPS:rw[ids,spectral.STEPS.index(t)]=v[ids,cols]
        r=rw.cpu().numpy()
    m=dict(nodes=n,edges=int(A.nnz//2),full_spectrum_computed=1,saved_edge_rwse_computed=1,
           normalized_lambda2=float(spectrum[1]) if n>1 else None,normalized_lambda_max=float(spectrum[-1]))
    for t in (1,5,10):m[f'normalized_heat_trace_per_node_t{t}']=float(np.exp(-t*spectrum).mean())
    for j,t in enumerate(spectral.STEPS):m[f'rwse_mean_step{t}']=float(r[:,j].mean())
    return dict(A=A,L=L,Ln=Ln,spectrum=spectrum,top=top,rwse=r,metrics=m)


def check_device(device):
    if device=='cpu':return dict(device='cpu')
    import torch
    if not device.startswith('cuda:') or not torch.cuda.is_available():raise RuntimeError('Requested CUDA device unavailable; no silent CPU fallback. Check CUDA_VISIBLE_DEVICES or use --device cpu.')
    torch.cuda.set_device(torch.device(device))
    # Exercise the actual requested GPU path, including sparse mm and eigensolver.
    raw=dict(node_feats=np.zeros((3,1)),edge_index=np.array([[0,1,1,2],[1,0,2,1]]))
    gpu=compute(raw,device);cpu=compute(raw,'cpu')
    for key in ('top','spectrum','rwse'):np.testing.assert_allclose(gpu[key],cpu[key],atol=1e-9,rtol=1e-8)
    return dict(device=device,name=torch.cuda.get_device_name(torch.device(device)),precision='float64',gpu_test='passed')
