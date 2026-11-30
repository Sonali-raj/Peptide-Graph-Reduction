#!/usr/bin/env python3
"""Print CAMP selection progress and completed model metrics without retraining."""
import argparse,json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=Path('runs/camp_selection_r0p5_p50'))
a=p.parse_args()
workers=a.out/'workers.json'
if workers.exists():
    for w in json.loads(workers.read_text()):
        cmd=Path(f'/proc/{w["pid"]}/cmdline')
        active=cmd.exists() and b'run_camp_selection.py' in cmd.read_bytes()
        print(f'GPU {w["gpu"]} methods={w["methods"]} PID={w["pid"]} '+('RUNNING' if active else 'ENDED'))
        log=Path(w['log'])
        if log.exists():
            print('\n'.join(log.read_text(errors='replace').splitlines()[-2:]))
else:
    print('Workers not launched yet; check launch.log for preparation/ProtT5-cache progress.')
print(f'{"Method":13} {"Models":8} {"GCN AP":>9} {"GAT AP":>9} {"GINE AP":>9} {"ProtT5 AP":>10}')
for method in ('random','degree','pagerank','kcore','betweenness'):
    values={}
    for path in (a.out/'results'/method).glob('*/results.json'):
        r=json.loads(path.read_text());values[r['model']]=r['test']['ap']
    scores=[f'{values[m]:.4f}' if m in values else 'pending' for m in ('gcn','gat','gine','prott5_gine')]
    print(f'{method:13} {len(values):>2}/4    {scores[0]:>9} {scores[1]:>9} {scores[2]:>9} {scores[3]:>10}')
