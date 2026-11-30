#!/usr/bin/env python3
"""CAMP: five selection baselines, four models, original validation/test."""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from select_nodes import METHODS, select_graph

MODELS = ('gcn','gat','gine','prott5_gine')

def atomic_torch(obj, path):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(obj, temporary); os.replace(temporary, path)

def atomic_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2)); os.replace(temp, path)

def signature(args, digest):
    settings = {k: getattr(args,k) for k in ('ratio','seed','epochs','patience','batch_size',
               'hidden','layers','dropout','lr','weight_decay','prot_model','smoke')}
    return hashlib.sha256(json.dumps([digest,settings],sort_keys=True).encode()).hexdigest()

def load_inputs(args):
    import torch
    source = {}
    digest = hashlib.sha256(b'camp-original-node-selection-v1')
    for split in ('train','val','test'):
        path = args.input_dir/f'{split}.pt'
        if not path.is_file():
            raise FileNotFoundError(f'CAMP prepared graph file missing: {path}. Pass --input-dir to the existing CAMP input folder.')
        graphs = torch.load(path,map_location='cpu',weights_only=False)
        if not isinstance(graphs,list) or not graphs:
            raise ValueError(f'{path}: expected a nonempty list of atom-graph dictionaries')
        source[split]=[]
        seen={}
        for i,record in enumerate(graphs):
            g=dict(record)
            if g.get('dataset','CAMP')!='CAMP' or g.get('split',split)!=split:
                raise ValueError(f'{path}: dataset/split identity mismatch')
            for field in ('node_feats','edge_index','edge_attr','labels'):
                if field not in g:
                    raise ValueError(f'{path} graph {i}: missing {field}')
                v=g[field]
                g[field]=v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
            g['sequence']=str(g.get('sequence','')).upper()
            y=g['labels'].reshape(-1)
            if y.size!=1 or y[0] not in (0,1):
                raise ValueError('CAMP requires one binary label per graph')
            if g['node_feats'].ndim!=2 or g['node_feats'].shape[1]!=9:
                raise ValueError('Expected nine OGB atom feature columns')
            e=np.asarray(g['edge_index'],dtype=np.int64)
            if e.ndim!=2 or e.shape[0]!=2 or (e.size and (e.min()<0 or e.max()>=len(g['node_feats']))):
                raise ValueError('Invalid bond endpoints')
            if g['edge_attr'].shape!=(e.shape[1],3):
                raise ValueError('Expected three bond-category columns per directed edge')
            if not g['sequence'] or any(c not in 'ACDEFGHIKLMNPQRSTVWY' for c in g['sequence']):
                raise ValueError('Prepared CAMP input has missing/nonstandard sequence; check its input manifest')
            if g['sequence'] in seen:
                raise ValueError(f'Duplicate sequence within {split}; use the audited CAMP input cache')
            seen[g['sequence']]=int(y[0])
            g['hash']=str(g.get('hash') or hashlib.sha256(f'{split}/{i}/{g["sequence"]}'.encode()).hexdigest())
            digest.update(f'{split}/{g["hash"]}/{g["sequence"]}'.encode())
            for field in ('node_feats','edge_index','edge_attr','labels'):
                a=np.asarray(g[field]); digest.update(str((a.shape,str(a.dtype))).encode()); digest.update(a.tobytes())
            source[split].append(g)
        if {int(g['labels'].reshape(-1)[0]) for g in source[split]}!={0,1}:
            raise ValueError(f'{split}: both classes are required')
    for a,b in (('train','val'),('train','test'),('val','test')):
        if {g['sequence'] for g in source[a]} & {g['sequence'] for g in source[b]}:
            raise ValueError(f'Exact-sequence overlap between {a}/{b}; use the audited input cache')
    print('CAMP input:',{s:len(v) for s,v in source.items()},flush=True)
    return source,digest.hexdigest()

def make_prot_cache(args, source, digest, gpu):
    import torch
    path=args.out/'prepared'/'prott5.pt'
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved.get('digest')==digest and saved.get('model')==args.prot_model:
            print('Reusing aligned CAMP ProtT5 vectors',flush=True); return
        raise ValueError('Existing CAMP ProtT5 cache mismatch; choose a fresh --out directory')
    from transformers import T5EncoderModel,T5Tokenizer
    sequences=list(dict.fromkeys(g['sequence'] for split in source.values() for g in split))
    tokenizer=T5Tokenizer.from_pretrained(args.prot_model,do_lower_case=False)
    device=torch.device(f'cuda:{gpu}')
    encoder=T5EncoderModel.from_pretrained(args.prot_model,torch_dtype=torch.float16,
                                          low_cpu_mem_usage=True).to(device).eval()
    embeddings=[]
    with torch.inference_mode():
        for i,seq in enumerate(sequences):
            tokens=tokenizer(' '.join(seq),return_tensors='pt',truncation=False)
            if tokens['input_ids'].shape[1]>1024:
                raise ValueError('Peptide exceeds 1024 ProtT5 tokens; chunking policy must be decided explicitly')
            tokens={k:v.to(device) for k,v in tokens.items()}
            hidden=encoder(**tokens).last_hidden_state
            mask=tokens['attention_mask'].bool(); mask[0,int(mask[0].sum())-1]=False
            vec=(hidden.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            embeddings.append(vec[0].cpu())
            if (i+1)%100==0:
                print(f'Frozen ProtT5 {i+1}/{len(sequences)}',flush=True)
    atomic_torch(dict(digest=digest,model=args.prot_model,sequences=sequences,
                      embeddings=torch.stack(embeddings)),path)
    del encoder,embeddings
    torch.cuda.empty_cache()

def prepare(args, source, digest):
    path=args.out/'prepared'/'manifest.json'
    if path.exists():
        report=json.loads(path.read_text())
        if report['digest']!=digest or report['ratio']!=args.ratio or report['seed']!=args.seed:
            raise ValueError('Prepared input/selection configuration changed; choose a fresh --out')
        return report
    rows=[]
    for method in args.methods:
        selected=[]
        for i,g in enumerate(source['train']):
            started=time.perf_counter()
            reduced,audit=select_graph(g,method,args.ratio,args.seed)
            audit['selection_seconds']=time.perf_counter()-started
            # Atom features and original directed bonds are unchanged for retained atoms.
            ids=reduced['selected_original_nodes']
            assert np.array_equal(reduced['node_feats'],g['node_feats'][ids])
            original_edges=set(map(tuple,g['edge_index'].T.tolist()))
            assert all((int(ids[u]),int(ids[v])) in original_edges for u,v in reduced['edge_index'].T)
            selected.append(reduced); rows.append(dict(method=method,graph=g['hash'],**audit))
            if (i+1)%200==0: print(f'SELECTION {method}: {i+1}/{len(source["train"])}',flush=True)
        atomic_torch(selected,args.out/'prepared'/f'{method}_train.pt')
    for s in ('val','test'):
        atomic_torch(source[s],args.out/'prepared'/f'original_{s}.pt')
    summary=[]
    for method in args.methods:
        rr=[r for r in rows if r['method']==method]
        n0=sum(r['original_nodes'] for r in rr); n1=sum(r['selected_nodes'] for r in rr)
        e0=sum(r['original_edges'] for r in rr); e1=sum(r['selected_edges'] for r in rr)
        summary.append(dict(method=method,graphs=len(rr),node_ratio=n1/n0,edge_ratio=e1/e0,
                            disconnected_graphs=sum(r['components']>1 for r in rr),
                            selection_seconds=sum(r['selection_seconds'] for r in rr)))
    args.out.joinpath('prepared').mkdir(parents=True,exist_ok=True)
    with (args.out/'prepared'/'per_graph.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report=dict(digest=digest,ratio=args.ratio,seed=args.seed,methods=args.methods,
                source=str(args.input_dir),counts={s:len(v) for s,v in source.items()},selection=summary)
    atomic_json(report,path)
    print(json.dumps(summary,indent=2),flush=True)
    return report

def featurize(g, prot=None):
    import torch
    from torch_geometric.data import Data
    bond=np.asarray(g['edge_attr'],dtype=np.int64)
    dims=(5,6,2)
    if any(bond.size and (bond[:,j].min()<0 or bond[:,j].max()>=d) for j,d in enumerate(dims)):
        raise ValueError('Invalid OGB bond category')
    enc=np.concatenate([np.eye(d,dtype=np.float32)[bond[:,j]] for j,d in enumerate(dims)],axis=1)
    enc=np.c_[enc,np.ones(len(enc),dtype=np.float32)]
    x=np.asarray(g['node_feats'],dtype=np.float32)
    return Data(x=torch.from_numpy(x),edge_index=torch.as_tensor(g['edge_index'],dtype=torch.long),
                edge_attr=torch.from_numpy(enc),node_mass=torch.ones((len(x),1)),
                y=torch.as_tensor(g['labels'],dtype=torch.float32).view(1,1),
                prot=(prot if prot is not None else torch.zeros(1024)).view(1,-1))

def make_model(kind,hidden,layers,dropout,prot_dim=1024):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv,GATConv,GINEConv,global_add_pool
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.node=nn.Sequential(nn.Linear(9,hidden),nn.LayerNorm(hidden),nn.ReLU())
            self.edge=nn.Linear(14,hidden) if kind in ('gine','prott5_gine') else None
            self.convs=nn.ModuleList();self.norms=nn.ModuleList()
            for _ in range(layers):
                if kind=='gcn': conv=GCNConv(hidden,hidden)
                elif kind=='gat': conv=GATConv(hidden,hidden//4,heads=4)
                else: conv=GINEConv(nn.Sequential(nn.Linear(hidden,2*hidden),nn.ReLU(),
                                  nn.Dropout(dropout),nn.Linear(2*hidden,hidden)),edge_dim=hidden)
                self.convs.append(conv);self.norms.append(nn.BatchNorm1d(hidden))
            self.projection=nn.Sequential(nn.LayerNorm(prot_dim),nn.Linear(prot_dim,hidden),
                          nn.ReLU(),nn.Dropout(dropout)) if kind=='prott5_gine' else None
            width=3*hidden if self.projection is not None else 2*hidden
            tail=[nn.Linear(width,2*hidden),nn.ReLU(),nn.Dropout(dropout)]
            if kind=='prott5_gine': tail.extend([nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,1)])
            else: tail.append(nn.Linear(2*hidden,1))
            self.head=nn.Sequential(*tail)
        def forward(self,b):
            x=self.node(b.x);edge=self.edge(b.edge_attr) if self.edge is not None else None
            for c,n in zip(self.convs,self.norms):
                z=c(x,b.edge_index,edge) if edge is not None else c(x,b.edge_index)
                x=x+F.dropout(F.relu(n(z)),p=dropout,training=self.training)
            total=global_add_pool(x*b.node_mass,b.batch)
            mean=total/global_add_pool(b.node_mass,b.batch).clamp_min(1)
            parts=[mean,total]
            if self.projection is not None: parts.append(self.projection(b.prot))
            return self.head(torch.cat(parts,-1)).view(-1)
    return Net()

def binary_metrics(y,p,threshold=.5):
    from sklearn.metrics import (average_precision_score,roc_auc_score,f1_score,precision_score,
                                 recall_score,accuracy_score,balanced_accuracy_score,matthews_corrcoef,confusion_matrix)
    y=np.asarray(y,dtype=int);p=np.asarray(p);pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(ap=float(average_precision_score(y,p)),auroc=float(roc_auc_score(y,p)),
                f1=float(f1_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)),accuracy=float(accuracy_score(y,pred)),
                balanced_accuracy=float(balanced_accuracy_score(y,pred)),mcc=float(matthews_corrcoef(y,pred)),
                specificity=float(tn/(tn+fp)) if tn+fp else None,threshold=float(threshold))

def validation_threshold(y,p):
    from sklearn.metrics import precision_recall_curve
    precision,recall,thresholds=precision_recall_curve(y,p)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[int(np.argmax(f1))]) if len(thresholds) else .5

def fit(args,method,kind,raw,lookup,digest):
    import torch
    import torch.nn.functional as F
    from torch_geometric.loader import DataLoader
    folder=args.out/'results'/method/kind
    target=folder/'results.json';sig=signature(args,digest)
    if target.exists():
        saved=json.loads(target.read_text())
        if saved['signature']!=sig: raise ValueError(f'Existing run configuration mismatch: {target}')
        print(f'SKIP completed {method}/{kind}',flush=True);return
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    graph_data={s:[featurize(g,lookup.get(g['sequence'])) for g in gs] for s,gs in raw.items()}
    generator=torch.Generator().manual_seed(args.seed)
    loaders={s:DataLoader(gs,batch_size=args.batch_size,shuffle=s=='train',
             generator=generator if s=='train' else None) for s,gs in graph_data.items()}
    device='cuda:0'
    dim=next(iter(lookup.values())).numel() if lookup else 1024
    model=make_model(kind,args.hidden,args.layers,args.dropout,dim).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    labels=np.array([int(g['labels'].reshape(-1)[0]) for g in raw['train']])
    pos_weight=torch.tensor([(len(labels)-labels.sum())/max(labels.sum(),1)],dtype=torch.float32,device=device)
    folder.mkdir(parents=True,exist_ok=True)
    def epoch(split,training=False):
        model.train(training);ys=[];ps=[];total=0;count=0
        for batch in loaders[split]:
            batch=batch.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                z=model(batch); y=batch.y.view(-1)
                loss=F.binary_cross_entropy_with_logits(z,y,pos_weight=pos_weight)
                if not torch.isfinite(loss) or not torch.isfinite(z).all(): raise ValueError('Nonfinite predictions/loss')
                if training:
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach())*len(y);count+=len(y)
            ys.extend(y.detach().cpu().tolist());ps.extend(z.detach().sigmoid().cpu().tolist())
        return total/count,np.array(ys,dtype=int),np.array(ps)
    best=-1;stale=0;history=[];started=time.time()
    for e in range(1,args.epochs+1):
        loss,train_y,train_p=epoch('train',True)
        _,vy,vp=epoch('val')
        from sklearn.metrics import average_precision_score
        ap=float(average_precision_score(vy,vp))
        history.append(dict(epoch=e,train_loss=loss,train_ap=float(average_precision_score(train_y,train_p)),val_ap=ap))
        print(f'[{method}/{kind}] epoch {e:03d} loss={loss:.4f} train_AP={history[-1]["train_ap"]:.4f} val_AP={ap:.4f}',flush=True)
        if ap>best:
            best=ap;stale=0;atomic_torch(dict(model=model.state_dict(),epoch=e,val_ap=ap),folder/'best.pt')
        else: stale+=1
        if stale>=args.patience: break
    checkpoint=torch.load(folder/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(checkpoint['model'])
    _,vy,vp=epoch('val');thr=validation_threshold(vy,vp)
    _,ty,tp=epoch('test')
    torch.cuda.synchronize()
    fixed=binary_metrics(ty,tp);tuned=binary_metrics(ty,tp,thr)
    result=dict(dataset='CAMP',method=method,model=kind,signature=sig,best_epoch=checkpoint['epoch'],
                best_val_ap=checkpoint['val_ap'],test=fixed,test_validation_selected_threshold=tuned,
                training_minutes=(time.time()-started)/60,counts={s:len(v) for s,v in raw.items()},
                train_representation='selected original atoms',validation_representation='original',test_representation='original',
                sequence_policy='Full peptide sequence vector for ProtT5+GINE; graph branch uses selected atoms',
                args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    np.savez_compressed(folder/'predictions.npz',val_y=vy,val_prob=vp,test_y=ty,test_prob=tp)
    atomic_json(history,folder/'history.json');atomic_json(result,target)
    summarize(args.out,method)
    print(f'[{method}/{kind}] TEST AP={fixed["ap"]:.4f} AUROC={fixed["auroc"]:.4f} F1={fixed["f1"]:.4f}',flush=True)
    del model,graph_data,loaders;torch.cuda.empty_cache()

def summarize(out,method=None):
    rows=[]
    for path in sorted((out/'results').glob(f'{method or "*"}/*/results.json')):
        r=json.loads(path.read_text());m=r['test']
        rows.append(dict(method=r['method'],model=r['model'],best_epoch=r['best_epoch'],val_AP=r['best_val_ap'],
                         test_AP=m['ap'],test_AUROC=m['auroc'],F1=m['f1'],precision=m['precision'],recall=m['recall'],
                         accuracy=m['accuracy'],balanced_accuracy=m['balanced_accuracy'],MCC=m['mcc'],
                         specificity=m['specificity'],training_minutes=r['training_minutes']))
    if not rows: return
    path=out/(f'summary_{method}.csv' if method else 'summary_all.csv')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    os.replace(path.with_suffix('.tmp'),path)
    if method is None:
        print(path.read_text(),flush=True)

def worker(args):
    import torch
    manifest=json.loads((args.out/'prepared'/'manifest.json').read_text())
    prot=torch.load(args.out/'prepared'/'prott5.pt',map_location='cpu',weights_only=False) if 'prott5_gine' in args.models else None
    lookup=dict(zip(prot['sequences'],prot['embeddings'])) if prot else {}
    if prot and prot['digest']!=manifest['digest']: raise ValueError('ProtT5 cache/input digest mismatch')
    for method in args.worker:
        raw={s:torch.load(args.out/'prepared'/(f'{method}_train.pt' if s=='train' else f'original_{s}.pt'),
                         map_location='cpu',weights_only=False) for s in ('train','val','test')}
        if args.smoke:
            # Keep both classes in each smoke split.
            for s,gs in raw.items():
                raw[s]=[g for y in (0,1) for g in [v for v in gs if int(v['labels'][0])==y][:16]]
        for kind in args.models:
            fit(args,method,kind,raw,lookup,manifest['digest'])
    print('WORKER COMPLETE',args.worker,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path('/home/sonali/my_conda_project/Application/Coarsening/molecular_benchmark/runs/amp_two_dataset_methods/input/CAMP'))
    p.add_argument('--out',type=Path,default=Path('runs/camp_selection_r0p5_p50'))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--gpus',nargs='+',type=int,default=[0,1,2,3])
    p.add_argument('--ratio',type=float,default=.5);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=250);p.add_argument('--patience',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--hidden',type=int,default=192)
    p.add_argument('--layers',type=int,default=4);p.add_argument('--dropout',type=float,default=.35)
    p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--weight-decay',type=float,default=2e-4)
    p.add_argument('--prot-model',default='Rostlab/prot_t5_xl_uniref50')
    p.add_argument('--preflight-only',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--summarize',action='store_true');p.add_argument('--worker',nargs='+',choices=METHODS,help=argparse.SUPPRESS)
    a=p.parse_args();a.out=a.out.resolve();a.input_dir=a.input_dir.resolve()
    if a.summarize: summarize(a.out);return
    if not 0<a.ratio<=1 or a.hidden%4 or min(a.epochs,a.patience,a.batch_size,a.hidden,a.layers)<1:
        p.error('Check positive settings, ratio in (0,1], and hidden divisible by 4')
    if len(set(a.gpus))!=len(a.gpus) or min(a.gpus)<0: p.error('Use distinct nonnegative GPU IDs')
    if a.smoke: a.epochs=min(a.epochs,2);a.patience=min(a.patience,2)
    if a.worker: worker(a);return
    prior=a.out/'workers.json'
    if prior.exists():
        for w in json.loads(prior.read_text()):
            cmd=Path(f'/proc/{w["pid"]}/cmdline')
            if cmd.exists() and b'run_camp_selection.py' in cmd.read_bytes():
                raise RuntimeError(f'Workers already running in {a.out}; do not launch duplicate jobs')
    import torch,torch_geometric
    source,digest=load_inputs(a)
    report=prepare(a,source,digest)
    if set(a.methods)-set(report['methods']): raise ValueError('Missing prepared method; choose fresh --out')
    if a.preflight_only:
        print('PREFLIGHT PASSED: original CAMP splits and selected atoms/bonds verified');return
    # Check each requested GPU before embedding or detached workers start.
    for gpu in a.gpus:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        subprocess.run([sys.executable,'-c','import torch; x=torch.ones((4,4),device="cuda:0");print(x@x)'],
                       env=env,check=True,stdout=subprocess.DEVNULL)
    if 'prott5_gine' in a.models: make_prot_cache(a,source,digest,a.gpus[0])
    tasks=[[] for _ in a.gpus]
    for i,m in enumerate(a.methods): tasks[i%len(tasks)].append(m)
    processes=[]
    for gpu,methods in zip(a.gpus,tasks):
        if not methods: continue
        argv=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',*methods,
              '--input-dir',str(a.input_dir),'--out',str(a.out),'--methods',*a.methods,'--models',*a.models,
              '--ratio',str(a.ratio),'--seed',str(a.seed),'--epochs',str(a.epochs),'--patience',str(a.patience),
              '--batch-size',str(a.batch_size),'--hidden',str(a.hidden),'--layers',str(a.layers),
              '--dropout',str(a.dropout),'--lr',str(a.lr),'--weight-decay',str(a.weight_decay),'--prot-model',a.prot_model]
        if a.smoke: argv.append('--smoke')
        log=a.out/f'gpu_{gpu}.log'
        with log.open('a') as f:
            process=subprocess.Popen(argv,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),
                                     stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append(dict(gpu=gpu,methods=methods,pid=process.pid,log=str(log)))
    atomic_json(processes,a.out/'workers.json')
    print(json.dumps(processes,indent=2),flush=True)
    print('Workers launched. Each GPU trains its assigned methods and models sequentially.',flush=True)

if __name__=='__main__':
    main()
