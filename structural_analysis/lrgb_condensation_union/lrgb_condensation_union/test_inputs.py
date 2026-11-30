"""Exercise the installed dataset wrapper with Torch-free saved-format fixtures."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import run as wrapper
import union_engine as U


def dump(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))


def test():
    old=U.load
    U.load=lambda p:json.loads(Path(p).read_text())
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            g=dict(x=[[0]*9,[1]*9],edge_index=[[0,1],[1,0]])
            with contextlib.redirect_stdout(io.StringIO()):
                if hasattr(wrapper,'EXPECTED'):
                    folder=root/'data/graphs_Fold1';folder.mkdir(parents=True)
                    blob=json.dumps(g)
                    for i in range(10873):(folder/f'Fold1_{i:06d}.pt').write_text(blob)
                    for method in U.METHODS:
                        run=root/'suite/runs/condensation_full'/f'{method}_r0p5_s42'
                        graphs=[{**g,'source_path':str(folder/f'Fold1_{i:06d}.pt')} for i in range(2)]
                        dump(run/'condensed_fold1.pt',graphs)
                        dump(run/'manifest.json',dict(method=method,audit=dict(folds=dict(Fold1=dict(graphs=10873))),condensation=dict(condensed_graphs=2)))
                        for model,v,t,roc in wrapper.EXPECTED[method]:
                            dump(run/model/'results.json',dict(validation=dict(mean_auprc=v),test=dict(mean_auprc=t,mean_auroc=roc)))
                    original,selected,proof,hashes=wrapper.prepare(root/'suite',root/'data')
                    assert len(original)==10873
                else:
                    original=[{**g,'source_path':f'train/{i}'} for i in range(1600)]
                    dump(root/'prepared.pt',dict(train=original));dump(root/'config.json',dict(smoke_test=False))
                    for method in U.METHODS:
                        dump(root/method/'condensed.pt',original[:2])
                        dump(root/method/'manifest.json',dict(original_graphs=1600,condensed_graphs=2))
                    original,selected,proof,hashes=wrapper.prepare(root)
                    assert len(original)==1600
                assert set(selected)==set(U.METHODS)
                assert all(v==[0,1] for v in selected.values())
                assert hashes and all(v['verified_base_x_and_saved_edges'] for v in proof.values())
        print('PASS: dataset file formats, full-cohort check, source alignment and method selection')
    finally:U.load=old


if __name__=='__main__':test()
