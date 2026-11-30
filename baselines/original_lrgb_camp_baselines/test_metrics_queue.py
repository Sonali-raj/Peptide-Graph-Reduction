"""Pure CPU regression checks; neural checks execute on the workstation launcher."""
import json,tempfile,subprocess,sys,os
from pathlib import Path
import numpy as np
import run_original as r

y=np.array([[1],[1],[0],[0]])
p=np.array([[.40],[.35],[.20],[.10]])
a=r.metrics(y,p)
assert a['mAP']==1 and a['mean_AUROC']==1
assert a['accuracy']==.5 and a['f1']==0 and a['specificity']==1
assert r.metrics(y,p,.3)['accuracy']==1
m=r.metrics(np.array([[1,0],[0,1]]),np.array([[.9,.1],[.1,.9]]))
assert m['mAP']==1 and m['F1_micro']==1 and m['exact_accuracy']==1
try:r.metrics(y,p[:-1])
except ValueError:pass
else:raise AssertionError('Shape mismatch not detected')
assert r.settings('CAMP','gcn')['layers']==4
assert r.settings('LRGB','gine')['hidden']==128
with tempfile.TemporaryDirectory() as folder:
    root=Path(folder);f=root/'CAMP'/'gcn';f.mkdir(parents=True)
    r.atomic_json(dict(dataset='CAMP',model='gcn',best_epoch=1,best_val_AP=.8,
                      training_minutes=1,params=10,node_retention_ratio=1,test=a,
                      test_validation_threshold=r.metrics(y,p,.3)),f/'results.json')
    r.summarize(root)
    assert 'validation_threshold' in (root/'summary.csv').read_text()
    # An externally held launcher lock must reject a duplicate launch before CUDA probing.
    import fcntl
    with (root/'launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=subprocess.run([sys.executable,str(Path(r.__file__)), '--out',str(root)],capture_output=True,text=True)
        assert result.returncode!=0 and 'already owns' in result.stderr
print('PASS: metrics, alignment guards, settings, CSV protocols and duplicate-launch lock')
