import unittest,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse.csgraph import shortest_path
from spectral import graph,paired,signals
from coarse_metrics import original_graph,coarse_graph,audit_one,mapped_distances


def fine(n=8):
    edges=[(i,i+1) for i in range(n-1)];edges+= [(v,u) for u,v in edges]
    return dict(node_feats=np.array([[(i+j)%3 for j in range(9)] for i in range(n)]),
                edge_index=np.array(edges,dtype=int).T,edge_attr=np.zeros((len(edges),3),int),
                labels=np.array([1]),hash='graph',sequence='PEPTIDE')


def cached(f,a):
    a=np.asarray(a);ei=np.array(sorted(set(map(tuple,a[f['edge_index']].T.tolist()))),dtype=int).T.reshape(2,-1)
    return dict(assignments=a,edge_index=ei,hash=f['hash'],labels=f['labels'],source_num_nodes=len(a))


class Tests(unittest.TestCase):
    def test_real_camp_cache_schema(self):
        f=original_graph(fine());raw=cached(f,np.repeat(np.arange(4),2))
        self.assertNotIn('node_feats',raw)
        proxy,a=coarse_graph(f,raw);self.assertEqual(proxy['node_feats'].shape,(4,0))
        np.testing.assert_array_equal(a,[0,0,1,1,2,2,3,3])
        bad=dict(raw,hash='wrong')
        with self.assertRaises(ValueError):coarse_graph(f,bad)
        bad=dict(raw,edge_index=np.array([[0],[3]]))
        with self.assertRaises(ValueError):coarse_graph(f,bad)

    def test_identity(self):
        raw=original_graph(fine());proxy,a=coarse_graph(raw,cached(raw,np.arange(8)))
        f,c=graph(raw),graph(proxy);X=signals(raw,[list(range(3))]*9)
        result,_=paired(f,c,a,X,7)
        for key in ['REE_topcommon','HE','RE_relative_squared','epsilon_feature_energy','rwse_lifted_MAE_step20']:
            self.assertAlmostEqual(result[key],0,places=10)
        d=mapped_distances(shortest_path(f['A'],directed=False,unweighted=True),c,a)
        self.assertAlmostEqual(d['mapped_distance_Spearman'],1)
        self.assertEqual(d['distance_total_pairs'],28)

    def test_dense_re_and_he(self):
        raw=fine();a=np.array([0,0,0,1,1,2,2,2]);proxy,_=coarse_graph(raw,cached(raw,a))
        f,c=graph(raw),graph(proxy);X=signals(raw,[list(range(3))]*9)
        result,mass=paired(f,c,a,X,3)
        C=np.eye(3)[a];P=np.diag(1/mass)@C.T;L=f['L'].toarray();Lc=c['L'].toarray();lift=P.T@Lc@P
        np.testing.assert_allclose(result['RE_squared_Frobenius'],np.linalg.norm(L-lift,'fro')**2)
        E=np.trace(X.T@L@X);Ec=np.trace((P@X).T@Lc@(P@X))
        he=np.arccosh(1+np.linalg.norm((L-lift)@X,'fro')**2*np.linalg.norm(X,'fro')**2/(2*E*Ec))
        self.assertAlmostEqual(result['HE'],he,places=10)

    def test_gb_excluded_from_both_ree_counts(self):
        f=fine();methods=['scal_vn','nope','gb_cgnn','gw_kgc']
        saved={m:cached(f,np.repeat(np.arange(2),4) if m=='gb_cgnn' else np.repeat(np.arange(4),2)) for m in methods}
        task=(f,saved,[list(range(3))]*9,['scal_vn','nope','gw_kgc'])
        result=audit_one(task)
        self.assertEqual(len(result['rows']),5)
        for r in result['rows'][1:]:
            if r['method']=='gb_cgnn':self.assertIsNone(r['REE_common']);self.assertIsNone(r['REE_top100_matched'])
            else:self.assertEqual(r['common_top_count'],4);self.assertIsNotNone(r['REE_common'])
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
            results=list(pool.map(audit_one,[task,task]))
        self.assertEqual(results,[result,result])

    def test_exact_top100_shared_eligibility(self):
        f=fine(202);methods=['scal_vn','nope','gb_cgnn','gw_kgc']
        saved={m:cached(f,np.arange(202)//101 if m=='gb_cgnn' else np.arange(202)//2) for m in methods}
        result=audit_one((f,saved,[list(range(3))]*9,['scal_vn','nope','gw_kgc']))
        for r in result['rows'][1:]:
            if r['method']=='gb_cgnn':self.assertIsNone(r['REE_top100_matched'])
            else:
                self.assertEqual(r['common_top_count'],100)
                self.assertAlmostEqual(r['REE_common'],r['REE_top100_matched'])

    def test_no_512_cutoff(self):
        f=graph(fine(513));self.assertEqual(len(f['spectrum']),513);self.assertEqual(f['rwse'].shape,(513,6))
        expected=np.sort(2-2*np.cos(np.pi*np.arange(513)/513))[::-1][:100]
        np.testing.assert_allclose(f['top'],expected,atol=1e-8)

if __name__=='__main__':unittest.main()
