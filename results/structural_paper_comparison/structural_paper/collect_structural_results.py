#!/usr/bin/env python3
"""Collect existing structural reports only; no graph loading or computation."""
from pathlib import Path
from datetime import datetime
import zipfile,json

root=Path.cwd()
names=['lrgb_structure_full','lrgb_structure_spectral_full',
       'camp_coarsening_structure_full','lrgb_selection_structure_full',
       'camp_selection_structure_gpu_full','lrgb_condensation_structure_full',
       'camp_condensation_structure_full','lrgb_condensation_union_full',
       'camp_condensation_union_full']
files=[];missing=[]
allowed={'comparison_table.csv','summary_properties.csv','summary_distortion.csv',
         'retention.csv','manifest.json','results.json','undefined_metrics.json',
         'discovery.json','DEFINITIONS.md'}
for name in names:
    folder=root/'runs'/name
    matches=[] if not folder.is_dir() else [p for p in folder.rglob('*')
        if p.is_file() and p.name in allowed and len(p.relative_to(folder).parts)<=2]
    if not matches:missing.append(str(folder))
    files.extend(matches)
dest=root/'runs'/('structural_reports_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.zip')
dest.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):z.write(p,p.relative_to(root))
    z.writestr('collection.json',json.dumps(dict(files=[str(p.relative_to(root)) for p in files],missing=missing),indent=2))
print('Saved:',dest)
print('Reports:',len(set(files)))
for p in missing:print('Not found:',p)
