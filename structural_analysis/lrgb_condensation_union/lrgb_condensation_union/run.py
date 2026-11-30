#!/usr/bin/env python3
"""LRGB saved condensation suite: verified disjoint-union deletion diagnostics."""
import argparse
import gc
import json
from pathlib import Path
import union_engine as U

EXPECTED = {
 'doscond': [('GCN',.4365,.4366,.8249), ('GAT',.5253,.5026,.8513),
             ('GINE',.5403,.5185,.8526), ('ProtT5_GINE',.3990,.3867,.7715)],
 'kidd': [('GCN',.3994,.3824,.7730), ('GAT',.4372,.4121,.7910),
          ('GINE',.4431,.4272,.8028), ('ProtT5_GINE',.3904,.3830,.7525)],
 'mirage': [('GCN',.5304,.5121,.8525), ('GAT',.5463,.5330,.8643),
            ('GINE',.5538,.5268,.8606), ('ProtT5_GINE',.4158,.3999,.7652)],
 'sgdc': [('GCN',.5153,.5091,.8594)],
}


def find_run(root,method):
    matches=[];rejected=[]
    for folder in sorted(root.glob(f'runs/*/{method}_r0p5_s42')):
        try:
            m=json.loads((folder/'manifest.json').read_text())
            if m['audit']['folds']['Fold1']['graphs']!=10873 or m.get('method')!=method:
                raise ValueError('Not matching full Fold1 run')
            if not (folder/'condensed_fold1.pt').exists():raise ValueError('No condensed cache')
            for model,v,t,roc in EXPECTED[method]:
                r=json.loads((folder/model/'results.json').read_text())
                actual=(r['validation']['mean_auprc'],r['test']['mean_auprc'],r['test']['mean_auroc'])
                if any(abs(a-b)>.000051 for a,b in zip(actual,(v,t,roc))):raise ValueError(f'{model} metrics differ')
            matches.append(folder)
        except (OSError,ValueError,KeyError,TypeError) as e:rejected.append(f'{folder}: {e}')
    if len(matches)!=1:raise RuntimeError(f'{method}: expected one full matching run, got {matches}; '+ '\n'.join(rejected))
    return matches[0]


def prepare(root,data):
    paths=sorted((data/'graphs_Fold1').glob('*.pt'))
    if len(paths)!=10873:raise ValueError(f'Expected 10873 original Fold1 files; found {len(paths)}')
    original=[];hashes={};selected={};proof={}
    for i,path in enumerate(paths):
        original.append(U.load(path));hashes[str(path.resolve())]=U.sha(path)
        if (i+1)%2000==0:print(f'LOADED Original {i+1}/{len(paths)}',flush=True)
    def key(g):
        value=U.asdict(g).get('source_path')
        if value is None:raise ValueError('No condensed source_path')
        return Path(str(value)).name
    for method in U.METHODS:
        folder=find_run(root,method);path=folder/'condensed_fold1.pt';graphs=U.load(path)
        manifest=json.loads((folder/'manifest.json').read_text())
        expected_count=manifest.get('condensation',{}).get('condensed_graphs')
        if expected_count is not None and expected_count!=len(graphs):raise ValueError('Condensed count differs from manifest')
        ids,detail=U.validate_subset(original,{method:graphs},key,lambda i,g:paths[i].name)
        selected.update(ids);proof.update(detail);proof[method]['cache']=str(path.resolve())
        for f in (path,folder/'manifest.json',*[folder/model/'results.json' for model,*_ in EXPECTED[method]]):
            hashes[str(f.resolve())]=U.sha(f)
        print(f'VERIFIED {method}: {len(graphs)} unchanged source blocks; {path}',flush=True)
        del graphs;gc.collect()
    print('MATCHED 13 supplied prediction rows (Val/Test AUPRC and Test AUROC)',flush=True)
    return original,selected,proof,hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite-root',type=Path,default=Path('/home/sonali/my_conda_project/Application/Condensation/lrgb_condensation_suite'))
    p.add_argument('--data-dir',type=Path,default=Path('/home/sonali/my_conda_project/Application/Coarsening/data'))
    p.add_argument('--out',type=Path,default=Path('runs/lrgb_condensation_union_full'))
    p.add_argument('--device',default='cpu')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();original,ids,proof,hashes=prepare(a.suite_root.resolve(),a.data_dir.resolve())
    if a.preflight_only:print('LRGB UNION PREFLIGHT PASSED');return
    U.execute(a,'LRGB',original,ids,proof,hashes)


if __name__=='__main__':main()
