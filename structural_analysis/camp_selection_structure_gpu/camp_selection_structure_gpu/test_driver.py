"""File/CLI integration; mocked Torch serialization, real numerical diagnostics."""
import hashlib,json,pickle,sys,tempfile,types
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_toy import fine,selected
import run


def main():
    sys.modules['torch']=types.SimpleNamespace(Tensor=type('Tensor',(),{}),__version__='mock-loader',
        set_num_threads=lambda n:None,load=lambda p,**k:pickle.loads(Path(p).read_bytes()))
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src=root/'source';src.mkdir();runpath=root/'experiment';prep=runpath/'prepared';prep.mkdir(parents=True)
        source={}
        for split,n in [('train',1600),('val',2),('test',2)]:
            source[split]=[]
            for i in range(n):
                g=fine();g['hash']=f'{split}-{i}';g['sequence']=f'{split.upper()}{i}'
                source[split].append(g)
            (src/f'{split}.pt').write_bytes(pickle.dumps(source[split]))
        digest=hashlib.sha256(b'camp-original-node-selection-v1')
        for split,graphs in source.items():
            for g in graphs:
                digest.update(f'{split}/{g["hash"]}/{g["sequence"]}'.encode())
                for key in ('node_feats','edge_index','edge_attr','labels'):
                    a=np.asarray(g[key]);digest.update(str((a.shape,str(a.dtype))).encode());digest.update(a.tobytes())
        for method in run.METHODS:
            reduced=[selected(g,[0,1,4,5],method) for g in source['train']]
            (prep/f'{method}_train.pt').write_bytes(pickle.dumps(reduced))
            for model,expected in zip(run.MODELS,run.TABLE[method]):
                p=runpath/'results'/method/model/'results.json';p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(dict(test=dict(zip(('ap','auroc','f1'),expected)))))
        (prep/'manifest.json').write_text(json.dumps(dict(source=str(src),ratio=.5,methods=run.METHODS,
             seed=42,digest=digest.hexdigest(),counts={s:len(v) for s,v in source.items()})))
        found=list(run.candidates([root]));assert len(found)==1 and found[0][1]==20
        argv=['run.py','--run',str(runpath),'--limit','2','--workers','1','--out',str(root/'out')]
        with patch.object(sys,'argv',argv):run.main()
        out=root/'out';m=json.loads((out/'manifest.json').read_text());assert m['status']=='sample_complete'
        stamp=(out/'records/000000.json').stat().st_mtime_ns
        with patch.object(sys,'argv',argv+['--resume']):run.main()
        assert (out/'records/000000.json').stat().st_mtime_ns==stamp
        import csv
        rows=list(csv.DictReader((out/'comparison_table.csv').open()));assert len(rows)==14
        assert set(rows[0])=={'property','Original',*run.METHODS}
        numeric=list(csv.DictReader((out/'comparison_means.csv').open()));assert len(numeric)==14
        assert any(r['property']=='REE matched top 100' for r in rows)
        cached=pickle.loads((prep/'random_train.pt').read_bytes());cached[0]['node_feats'][0,0]+=1
        (prep/'random_train.pt').write_bytes(pickle.dumps(cached))
        try:
            with patch.object(sys,'argv',argv+['--resume']):run.main()
        except ValueError as e:assert 'features changed' in str(e)
        else:raise AssertionError('Changed cached atoms accepted')
    print('PASS: run discovery/table fingerprints, original digest, saved graph validation, CLI subset audit, 14-row report, resume, changed-source rejection (mock Torch loader).')

if __name__=='__main__':main()
