#!/usr/bin/env python3
"""CAMP verified four-method custom suite: disjoint-union deletion diagnostics."""
import argparse
import gc
import json
from pathlib import Path
import union_engine as U


def prepare(root):
    if json.loads((root/'config.json').read_text()).get('smoke_test'):
        raise ValueError('Smoke training experiment cannot supply a full audit')
    original=U.load(root/'prepared.pt')['train']
    if not isinstance(original,list) or len(original)!=1600:raise ValueError('Expected 1600 prepared original training graphs')
    selected={};proof={};hashes={str((root/p).resolve()):U.sha(root/p) for p in ('prepared.pt','config.json')}
    def key(g):
        value=U.asdict(g).get('source_path')
        if value is None:raise ValueError('Missing source_path')
        return str(value)
    for method in U.METHODS:
        folder=root/method;path=folder/'condensed.pt';mp=folder/'manifest.json'
        manifest=json.loads(mp.read_text())
        if manifest.get('original_graphs')!=1600:raise ValueError('Wrong original training cohort')
        graphs=U.load(path)
        if manifest.get('condensed_graphs')!=len(graphs):raise ValueError('Condensed count differs from manifest')
        ids,detail=U.validate_subset(original,{method:graphs},key,lambda i,g:key(g))
        selected.update(ids);proof.update(detail);proof[method]['cache']=str(path.resolve())
        hashes[str(path.resolve())]=U.sha(path);hashes[str(mp.resolve())]=U.sha(mp)
        print(f'VERIFIED {method}: {len(graphs)} unchanged source blocks; {path}',flush=True)
        del graphs;gc.collect()
    return original,selected,proof,hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,default=Path('/home/sonali/my_conda_project/Application/Coarsening/molecular_benchmark/runs/camp_condensation_full_20260930_084701'))
    p.add_argument('--out',type=Path,default=Path('runs/camp_condensation_union_full'))
    p.add_argument('--device',default='cpu')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();original,ids,proof,hashes=prepare(a.run_root.resolve())
    if a.preflight_only:print('CAMP UNION PREFLIGHT PASSED');return
    U.execute(a,'CAMP',original,ids,proof,hashes)


if __name__=='__main__':main()
