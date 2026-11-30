import unittest
import numpy as np
from lrgb_data import validate
from spectral import signals
from selection_metrics import compare,distances
from gpu_engine import compute
from run import process


def fine(n=8):
    edges=[(i,i+1) for i in range(n-1)];edges+= [(v,u) for u,v in edges]
    return dict(node_feats=np.array([[(i+j)%3 for j in range(9)] for i in range(n)]),
                edge_index=np.array(edges,dtype=int).T,labels=np.array([i%2 for i in range(10)],dtype=np.float32),hash='fine')


def selected(g,ids,method):
    ids=np.array(ids);n=len(g['node_feats']);remap=np.full(n,-1,int);remap[ids]=np.arange(len(ids))
    ei=g['edge_index'];mask=(remap[ei[0]]>=0)&(remap[ei[1]]>=0)
    return dict(g,node_feats=g['node_feats'][ids].copy(),edge_index=remap[ei[:,mask]],
                selected_original_nodes=ids,selection_method=method,original_num_nodes=n)


class Tests(unittest.TestCase):
    def test_lrgb_missing_sequence_and_bonds(self):
        f=fine();c=selected(f,[0,1,4,5],'random');record={'labels':f['labels']}
        self.assertNotIn('edge_attr',f);self.assertNotIn('sequence',f)
        _,_,ids=validate(f,c,'random',record);np.testing.assert_array_equal(ids,[0,1,4,5])
        c['node_feats'][0,0]+=1
        with self.assertRaises(ValueError):validate(f,c,'random',record)

    def test_identity_math(self):
        raw=fine();f=compute(raw,'cpu');X=signals(raw,[list(range(3))]*9)
        m=compare(f,f,np.arange(8),X,7,0,42)
        for key in ('REE_common','HE','relative_RE','epsilon_feature_energy','RWSE_MAE_step20'):
            self.assertAlmostEqual(m[key],0,places=10)
        self.assertAlmostEqual(m['mapped_distance_Spearman'],1)

    def test_zero_padding_matches_dense(self):
        raw=fine();ids=np.array([0,1,4,5]);craw=selected(raw,ids,'degree')
        f,c=compute(raw,'cpu'),compute(craw,'cpu');X=signals(raw,[list(range(3))]*9)
        m=compare(f,c,ids,X,4,0,42);R=np.eye(8)[ids];L=f['L'].toarray();Lc=c['L'].toarray();lift=R.T@Lc@R
        self.assertAlmostEqual(m['relative_RE'],np.linalg.norm(L-lift,'fro')**2/np.linalg.norm(L,'fro')**2)
        E=np.trace(X.T@L@X);Ec=np.trace(X[ids].T@Lc@X[ids])
        self.assertAlmostEqual(m['epsilon_feature_energy'],abs(np.sqrt(Ec/E)-1))

    def test_all_five_views_and_disconnections(self):
        raw=fine();methods=['random','degree','pagerank','kcore','betweenness']
        reduced={m:selected(raw,[0,2,4,6],m) for m in methods}
        result=process(raw,reduced,{'labels':raw['labels']},[list(range(3))]*9,'cpu',0)
        self.assertEqual(len(result['rows']),6)
        for r in result['rows'][1:]:
            self.assertEqual(r['common_eigenvalue_count'],4);self.assertIsNone(r['HE'])
            self.assertEqual(r['distance_lost_reachability_pairs'],6)
            self.assertIsNone(r['mapped_distance_Spearman'])

    def test_no_512_cutoff(self):
        f=compute(fine(513),'cpu');self.assertEqual(len(f['spectrum']),513);self.assertEqual(f['rwse'].shape,(513,6))
        expected=np.sort(2-2*np.cos(np.pi*np.arange(513)/513))[::-1][:100]
        np.testing.assert_allclose(f['top'],expected,atol=1e-8)

if __name__=='__main__':unittest.main()
