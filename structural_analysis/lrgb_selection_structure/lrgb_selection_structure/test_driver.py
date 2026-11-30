"""Mock-Torch end-to-end adapter test; real metadata filtering and metrics."""
import csv,json,pickle,sys,tempfile,types
from pathlib import Path
from unittest.mock import patch
from test_toy import fine,selected
from lrgb_data import LABELS,METHODS,metadata
import run


def main():
    sys.modules['torch']=types.SimpleNamespace(Tensor=type('Tensor',(),{}),__version__='mock-loader',set_num_threads=lambda n:None,
        load=lambda p,**kw:pickle.load(p))
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);project=root/'lrgb_node_selection';data=root/'data';meta=data/'lrgb_sequence_metadata';meta.mkdir(parents=True)
        selection=project/'runs/selection_r0p5_fold1'
        with (meta/'peptides_func.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['aminoseq']+list(LABELS));w.writeheader()
            for _ in range(15535):w.writerow(dict(aminoseq='ACD',**{k:i%2 for i,k in enumerate(LABELS)}))
        full={'train':list(range(10873)),'valid':list(range(10873,13204)),'test':list(range(13204,15535))}
        valid={'train':[0,1,3],'valid':[10873,10874],'test':[13204,13205]}
        (meta/'lrgb_splits_peptides_func.json').write_text(json.dumps(full))
        (meta/'lrgb_splits_peptides_func_valid_seqs.json').write_text(json.dumps(valid))
        records,digest,_=metadata(meta);assert [r['local_index'] for r in records['Fold1']]==[0,1,3]
        for r in records['Fold1']:
            g=fine();g['hash']=f'graph-{r["local_index"]}';g['labels']=r['labels']
            name=f'Fold1_{r["local_index"]:06d}.pt';p=data/'graphs_Fold1'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(pickle.dumps(g))
            for method in METHODS:
                p=selection/method/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(pickle.dumps(selected(g,[0,1,4,5],method)))
        for method in METHODS:
            for model,map_score in zip(run.MODELS,run.TABLE[method]):
                p=project/'runs/eval_full'/method/model/'results.json';p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(dict(method=method,model=model,test_mAP=map_score,metadata_digest=digest,train_graphs=3,
                     train='selected Fold1',validation='original Fold2',test='original Test',
                     args=dict(data_dir=str(data),selection_dir='runs/selection_r0p5_fold1',smoke=False))))
        base=['run.py','--project',str(project),'--data-dir',str(data),'--device','cpu']
        with patch.object(sys,'argv',base+['--preflight-only']):run.main()
        argv=base+['--out',str(root/'audit')]
        with patch.object(sys,'argv',argv):run.main()
        out=root/'audit';info=json.loads((out/'manifest.json').read_text());assert info['status']=='complete'
        assert info['training_graphs']==3 and info['prediction_rows_matched']==20
        assert (out/'records/000003.json').exists() and not (out/'records/000002.json').exists()
        assert len(list(csv.DictReader((out/'comparison_table.csv').open())))==14
        stamp=(out/'records/000003.json').stat().st_mtime_ns
        with patch.object(sys,'argv',argv+['--resume']):run.main()
        assert (out/'records/000003.json').stat().st_mtime_ns==stamp
        p=selection/'random/Fold1_000000.pt';value=pickle.loads(p.read_bytes());value['changed_after_audit']=True;p.write_bytes(pickle.dumps(value))
        try:
            with patch.object(sys,'argv',argv+['--resume']):run.main()
        except ValueError as e:assert 'Resume graph bytes differ' in str(e)
        else:raise AssertionError('Changed saved graph accepted')
    print('PASS: exact valid-sequence metadata/digest, non-contiguous original IDs, 20 result/argument matches, full toy audit, 14 properties, resume, changed-cache rejection (mock Torch, CPU).')

if __name__=='__main__':main()
