import unittest
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
from scipy import sparse
from spectral import graph, signals
from selection_metrics import validate, compare, descriptors, distances, audit_one


def fine(n=8):
    edges=[(i,i+1) for i in range(n-1)];both=edges+[(j,i) for i,j in edges]
    return dict(node_feats=np.array([[i%3,i%2] for i in range(n)]),edge_index=np.array(both,dtype=int).T,
                edge_attr=np.zeros((len(both),3),int),labels=np.array([1]),hash='toy',sequence='TOY')


def selected(g,ids,method):
    n=len(g['node_feats']);ids=np.array(ids);mapping=np.full(n,-1,int);mapping[ids]=np.arange(len(ids))
    ei=g['edge_index'];mask=(mapping[ei[0]]>=0)&(mapping[ei[1]]>=0)
    return dict(g,node_feats=g['node_feats'][ids].copy(),edge_index=mapping[ei[:,mask]],
                edge_attr=g['edge_attr'][mask],selected_original_nodes=ids,selection_method=method,original_num_nodes=n)


class Tests(unittest.TestCase):
    def test_identity(self):
        g=fine();f=graph(g);X=signals(g,[[0,1,2],[0,1]])
        m=compare(f,f,np.arange(8),X,7,0,42)
        for key in ['degree_distribution_TVD','mean_scaled_degree_Wasserstein','normalized_spectrum_Wasserstein',
                    'REE_common','HE','relative_RE','epsilon_feature_energy','RWSE_MAE_step20']:
            self.assertAlmostEqual(m[key],0,places=10)
        self.assertAlmostEqual(m['mapped_distance_Spearman'],1)
        self.assertEqual(descriptors(f)['cycle_rank'],0)

    def test_dense_reconstruction(self):
        g=fine();h=selected(g,[0,1,4,5],'degree');f,c=graph(g),graph(h)
        X=signals(g,[[0,1,2],[0,1]]);ids=h['selected_original_nodes']
        m=compare(f,c,ids,X,4,128,42)
        R=np.eye(8)[ids];L=f['L'].toarray();Lc=c['L'].toarray();lift=R.T@Lc@R
        self.assertAlmostEqual(m['RE_squared_Frobenius'],np.linalg.norm(L-lift,'fro')**2,places=10)
        ef=np.trace(X.T@L@X);ec=np.trace(X[ids].T@Lc@X[ids])
        he=np.arccosh(1+np.linalg.norm((L-lift)@X,'fro')**2*np.linalg.norm(X,'fro')**2/(2*ef*ec))
        self.assertAlmostEqual(m['HE'],he,places=10)
        self.assertAlmostEqual(m['epsilon_feature_energy'],abs(np.sqrt(ec/ef)-1))

    def test_disconnection_not_silently_correlated(self):
        g=fine();h=selected(g,[0,2,4,6],'random');f,c=graph(g),graph(h)
        m=compare(f,c,h['selected_original_nodes'],signals(g,[[0,1,2],[0,1]]),4,128,42)
        self.assertIsNone(m['HE']);self.assertEqual(m['epsilon_feature_energy'],1)
        self.assertIsNone(m['mapped_distance_Spearman'])
        self.assertEqual(m['distance_lost_reachability_pairs'],6)
        self.assertEqual(m['REE_common'],1)

    def test_mapping_validation(self):
        g=fine();h=selected(g,[1,2,3,4],'kcore');validate(g,h,'kcore',.5)
        h['node_feats'][0,0]+=1
        with self.assertRaises(ValueError):validate(g,h,'kcore',.5)

    def test_all_views_and_parallel(self):
        g=fine();methods=['random','degree','pagerank','kcore','betweenness']
        reduced={m:selected(g,[0,1,4,5],m) for m in methods}
        task=(g,reduced,[[0,1,2],[0,1]],128,42)
        expected=audit_one(task)
        self.assertEqual(len(expected),6)
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
            actual=list(pool.map(audit_one,[task,task]))
        self.assertEqual(actual,[expected,expected])

    def test_above_512_no_skip(self):
        g=fine(513);f=graph(g)
        self.assertEqual(len(f['spectrum']),513)
        self.assertEqual(f['rwse'].shape,(513,6))
        exact=np.sort(2-2*np.cos(np.pi*np.arange(513)/513))[::-1][:100]
        np.testing.assert_allclose(f['top'],exact,atol=1e-8)

if __name__=='__main__':unittest.main()
