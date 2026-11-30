"""Mock-Torch file integration; actual numerical functions, cache layouts and CLI."""
import csv,json,pickle,sys,tempfile,types
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_toy import fine,cached
import run


def main():
    sys.modules['torch']=types.SimpleNamespace(Tensor=type('Tensor',(),{}),__version__='mock-loader',
        set_num_threads=lambda n:None,load=lambda p,**kw:pickle.loads(Path(p).read_bytes()))
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);bench=root/'molecular_benchmark';bench.mkdir()
        (bench/'train_camp_all_models.py').write_text('# discovery marker for synthetic fixture\n')
        cache=bench/'runs/amp_two_dataset_methods';source=cache/'input/CAMP';source.mkdir(parents=True)
        originals=[]
        for i in range(1600):
            g=fine();g.update(hash=str(i),sequence='PEPTIDE'+str(i),labels=np.array([i%2]));originals.append(g)
        (source/'train.pt').write_bytes(pickle.dumps(originals))
        for method in run.METHODS:
            coarse=[cached(g,np.arange(8)//4 if method=='gb_cgnn' else np.arange(8)//2) for g in originals]
            folder=cache/method/'CAMP';folder.mkdir(parents=True)
            # Exercise the training runner's combined-cache fallback.
            path=folder/('coarsened_train_val.pt' if method=='gb_cgnn' else 'train_checkpoint.pt')
            path.write_bytes(pickle.dumps({'train':coarse,'val':[]} if method=='gb_cgnn' else coarse))
            for model,expected in zip(run.MODELS,run.TABLE[method]):
                path=bench/'runs/amp_camp_all_models'/method/'CAMP'/model/'result.json'
                if model=='gine':
                    family='amp_gw_camp_original_val' if method=='gw_kgc' else 'amp_camp_original_val'
                    path=bench/'runs'/family/method/'CAMP/result.json'
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps({'test':dict(zip(('ap','auroc','f1'),expected))}))
        assert list(run.discover([root]))==[(bench,16)]
        argv=['run.py','--benchmark',str(bench),'--out',str(root/'audit'),'--workers','1','--limit','2']
        with patch.object(sys,'argv',argv):run.main()
        out=root/'audit';manifest=json.loads((out/'manifest.json').read_text());assert manifest['status']=='sample_complete'
        rows=list(csv.DictReader((out/'comparison_table.csv').open()));assert len(rows)==14
        gb=next(r for r in rows if r['property']=='Common-count REE');assert gb['GB-CGNN']!='excluded from REE'
        stamp=(out/'records/000000.json').stat().st_mtime_ns
        with patch.object(sys,'argv',argv+['--resume']):run.main()
        assert (out/'records/000000.json').stat().st_mtime_ns==stamp
        p=cache/'scal_vn/CAMP/train_checkpoint.pt';data=pickle.loads(p.read_bytes());data[0]['hash']='wrong';p.write_bytes(pickle.dumps(data))
        try:
            with patch.object(sys,'argv',argv+['--resume']):run.main()
        except ValueError as e:assert 'hash mismatch' in str(e)
        else:raise AssertionError('Corrupt alignment accepted')
    print('PASS: 16-row table matching, cache discovery/fallback, full 1600-ID alignment, two-ID CLI audit, combined 14-property table, resume, corruption rejection (mock Torch).')

if __name__=='__main__':main()
