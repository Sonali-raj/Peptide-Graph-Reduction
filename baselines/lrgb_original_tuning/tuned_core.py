#!/usr/bin/env python3
"""Original CAMP/LRGB: audited inputs, frozen sequence cache and supervised GPU queue."""
import argparse, csv, hashlib, json, os, random, subprocess, sys, time, fcntl
from pathlib import Path
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
MODELS=('gcn','gat','gine','prott5_gine','gcn_rwse')
APP=Path('/home/sonali/my_conda_project/Application')

def atomic_json(obj,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(tmp,path)

def torch_save(obj,path):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def settings(dataset,model):
    if dataset=='CAMP': return dict(hidden=128,layers=4 if model in ('gcn','gcn_rwse') else 6,dropout=.20,heads=4)
    return dict(hidden=192 if model in ('gcn','gat','gcn_rwse') else 128,
                layers=4 if model in ('gcn','gat','gcn_rwse') else 6,
                dropout=.35 if model in ('gcn','gat','gcn_rwse') else .20,heads=4)

def signature(args,digest,dataset,model):
    d={k:getattr(args,k) for k in ('seed','epochs','patience','batch_size','lr','weight_decay','smoke','hidden','layers','dropout','atom_encoding','pool_mode','loss_weight','schedule')}
    d.update(dataset=dataset,model=model,settings=settings(dataset,model),input_digest=digest,version=1)
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()

def normalize(g):
    import numpy as np, torch
    g=dict(g)
    for k in ('node_feats','edge_index','edge_attr','labels'):
        v=g[k];g[k]=v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    return g

def check_graph(g,width):
    import numpy as np
    x=g['node_feats'];e=g['edge_index'];b=g['edge_attr'];y=g['labels'].reshape(-1)
    if x.ndim!=2 or x.shape[1]!=9 or not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid nine-column atom features')
    if e.ndim!=2 or e.shape[0]!=2 or (e.size and (e.min()<0 or e.max()>=len(x))):raise ValueError('Invalid edge endpoints')
    if b.shape!=(e.shape[1],3):raise ValueError('Invalid three-column bond features')
    if len(y)!=width or not np.isin(y,[0,1]).all():raise ValueError('Invalid graph labels')

def prepare_inputs(args,dataset):
    import numpy as np, torch
    import lrgb_helpers as lrgb
    if dataset=='CAMP':
        import camp_helpers as camp
        raw,digest=camp.load_inputs(argparse.Namespace(input_dir=args.camp_input))
        audit={'sequence_policy':'original CAMP split; exact sequence overlap rejected'}
    else:
        records,audit,_=lrgb.load_records(args.lrgb_metadata)
        raw={};raw_cache={}
        for split,fold in [('train','Fold1'),('val','Fold2'),('test','Test')]:
            raw[split]=[]
            for r in records[fold]:
                p=lrgb.graph_path(args.lrgb_data,fold,r['local_index'],'original','')
                if not p.is_file():raise FileNotFoundError(p)
                g=torch.load(p,map_location='cpu',weights_only=False)
                g=lrgb.ensure_fine_edge_attr(g,args.lrgb_data,fold,r['local_index'],raw_cache)
                g=normalize(g)
                if not np.array_equal(g['labels'].reshape(-1),r['labels']):raise ValueError(f'Graph/metadata label mismatch: {p}')
                g.update(sequence=r['sequence'],global_index=r['global_index'],sample_id=f'{fold}/{r["local_index"]}')
                raw[split].append(g)
                if len(raw[split])%2000==0:print(f'{dataset} {split}: {len(raw[split])}',flush=True)
        digest=''
    width=1 if dataset=='CAMP' else 10
    h=hashlib.sha256(b'original-baselines-v1')
    for split,graphs in raw.items():
        for i,g in enumerate(graphs):
            check_graph(g,width);g['sample_id']=g.get('sample_id',f'{split}/{i}/{g.get("hash","")}')
            h.update(f'{split}/{g["sample_id"]}/{g["sequence"]}'.encode())
            for k in ('node_feats','edge_index','edge_attr','labels'):
                v=np.asarray(g[k]);h.update(str((v.shape,str(v.dtype))).encode());h.update(v.tobytes())
    overlaps={}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        overlaps[f'{a}/{b}']=len({g['sequence'] for g in raw[a]} & {g['sequence'] for g in raw[b]})
    audit.update(dataset=dataset,counts={s:len(gs) for s,gs in raw.items()},sequence_overlap=overlaps,
                 representation='original for train/val/test',node_retention_ratio=1.0,
                 nodes={s:sum(len(g['node_feats']) for g in gs) for s,gs in raw.items()})
    if args.smoke:
        raw={s:gs[:32 if s=='train' else 16] for s,gs in raw.items()}
        audit['smoke_counts']={s:len(gs) for s,gs in raw.items()}
    digest=h.hexdigest()+('-smoke' if args.smoke else '')
    torch_save(dict(raw=raw,digest=digest,audit=audit),args.out/'prepared'/f'{dataset}.pt')
    atomic_json(audit,args.out/'prepared'/f'{dataset}_audit.json')
    print(json.dumps(audit),flush=True)
    return raw,digest

def candidate_caches(args,dataset):
    explicit=args.camp_prot_cache if dataset=='CAMP' else args.lrgb_prot_cache
    paths=[]
    if explicit: paths.append(explicit)
    if dataset=='CAMP':
        paths.extend([APP/'Condensation/camp_node_selection/runs/camp_selection_r0p5_p50/prepared/prott5.pt',
                      args.camp_input.parent.parent/'cache'/'CAMP_prott5.pt'])
        roots=[APP/'Coarsening/molecular_benchmark/runs',APP/'Condensation/camp_node_selection/runs']
    else:
        paths.append(Path('/home/sonali/coarsening_application/runs/lrgb_prott5_gine_seed42/cache/Rostlab_prot_t5_xl_uniref50.pt'))
        roots=[Path('/home/sonali/coarsening_application/runs'),APP/'Coarsening/runs']
    for root in roots:
        if root.exists():
            for pattern in ('**/prott5.pt','**/*prott5*cache*.pt','**/Rostlab_prot_t5_xl_uniref50.pt'):
                paths.extend(sorted(root.glob(pattern)))
    return list(dict.fromkeys(p for p in paths if p.is_file()))

def prepare_protein(args,dataset,raw,digest):
    import torch
    target=args.out/'prepared'/f'{dataset}_prot.pt'
    seqs=list(dict.fromkeys(g['sequence'] for gs in raw.values() for g in gs))
    records=[g for gs in raw.values() for g in gs]
    lookup={}
    for path in [target]+candidate_caches(args,dataset):
        if not path.is_file():continue
        try:
            saved=torch.load(path,map_location='cpu',weights_only=False)
            declared=saved.get('model',saved.get('model_name')) if isinstance(saved,dict) else None
            if declared and declared!=args.prot_model:continue
            found={}
            if isinstance(saved,dict) and 'sequences' in saved and 'embeddings' in saved:
                found=dict(zip(saved['sequences'],saved['embeddings']))
            elif isinstance(saved,dict) and 'global_ids' in saved and 'embeddings' in saved and dataset=='LRGB':
                byid={int(i):v for i,v in zip(saved['global_ids'],saved['embeddings'])}
                found={g['sequence']:byid[g['global_index']] for g in records if g['global_index'] in byid}
            elif isinstance(saved,dict):
                found={k:v for k,v in saved.items() if isinstance(k,str) and torch.is_tensor(v) and v.numel()==1024}
            for s in seqs:
                if s in found:
                    v=found[s].detach().cpu().float().reshape(-1)
                    if v.numel()==1024 and torch.isfinite(v).all():lookup[s]=v
            print(f'{dataset} cache {path}: {len(lookup)}/{len(seqs)} covered',flush=True)
            if len(lookup)==len(seqs):break
        except Exception as exc:print(f'Cache skipped {path}: {exc}',flush=True)
    missing=[s for s in seqs if s not in lookup]
    if missing:
        from transformers import T5EncoderModel,T5Tokenizer
        print(f'{dataset}: encoding {len(missing)} missing frozen ProtT5 vectors',flush=True)
        tok=T5Tokenizer.from_pretrained(args.prot_model,do_lower_case=False)
        encoder=T5EncoderModel.from_pretrained(args.prot_model,torch_dtype=torch.float16,low_cpu_mem_usage=True).to('cuda:0').eval()
        with torch.inference_mode():
            for i,s in enumerate(missing):
                tokens=tok(' '.join(s),return_tensors='pt',truncation=False)
                if tokens['input_ids'].shape[1]>1024:raise ValueError('Sequence exceeds 1024 tokens; no silent truncation allowed')
                tokens={k:v.to('cuda:0') for k,v in tokens.items()}
                z=encoder(**tokens).last_hidden_state.float()
                mask=tokens['attention_mask'].bool();mask[0,int(mask.sum())-1]=False
                lookup[s]=((z*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))[0].cpu()
                if (i+1)%100==0:
                    print(f'{dataset} frozen ProtT5 {i+1}/{len(missing)}',flush=True)
                    torch_save(dict(model=args.prot_model,sequences=list(lookup),embeddings=torch.stack(list(lookup.values()))),target)
        del encoder;torch.cuda.empty_cache()
    torch_save(dict(model=args.prot_model,digest=digest,sequences=seqs,embeddings=torch.stack([lookup[s] for s in seqs])),target)

def metrics(y,p,threshold=.5):
    import numpy as np
    from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,accuracy_score,precision_score,recall_score
    if not np.isfinite(p).all() or y.shape!=p.shape:raise ValueError('Invalid prediction/label shape or values')
    ap=[];auc=[];per=[]
    for j in range(y.shape[1]):
        valid=len(np.unique(y[:,j]))==2
        a=float(average_precision_score(y[:,j],p[:,j])) if y[:,j].sum()>0 else None
        u=float(roc_auc_score(y[:,j],p[:,j])) if valid else None
        if a is not None:ap.append(a)
        if u is not None:auc.append(u)
        per.append(dict(label=j,ap=a,auroc=u))
    pred=(p>=threshold).astype(int)
    result=dict(mAP=float(np.mean(ap)) if ap else None,mean_AUROC=float(np.mean(auc)) if auc else None,
        F1_micro=float(f1_score(y,pred,average='micro',zero_division=0)) if y.shape[1]>1 else float(f1_score(y.ravel(),pred.ravel(),zero_division=0)),
        F1_macro=float(f1_score(y,pred,average='macro',zero_division=0)) if y.shape[1]>1 else float(f1_score(y.ravel(),pred.ravel(),average='macro',zero_division=0)),
        exact_accuracy=float(np.all(y==pred,axis=1).mean()),label_accuracy=float((y==pred).mean()),
        precision_micro=float(precision_score(y,pred,average='micro',zero_division=0)) if y.shape[1]>1 else float(precision_score(y.ravel(),pred.ravel(),zero_division=0)),
        recall_micro=float(recall_score(y,pred,average='micro',zero_division=0)) if y.shape[1]>1 else float(recall_score(y.ravel(),pred.ravel(),zero_division=0)),
        threshold=float(threshold),per_label=per,positive_predictions=int(pred.sum()),
        score_min=float(p.min()),score_max=float(p.max()))
    if y.shape[1]==1:
        import camp_helpers
        result.update(camp_helpers.binary_metrics(y.ravel(),p.ravel(),threshold))
    return result

def fit(args,dataset,kind):
    import numpy as np,torch
    import torch.nn.functional as F
    from torch_geometric.loader import DataLoader
    import camp_helpers as camp,lrgb_helpers as lrgb
    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark=False
    saved=torch.load(args.out/'prepared'/f'{dataset}.pt',map_location='cpu',weights_only=False)
    raw,digest=saved['raw'],saved['digest'];folder=args.out/dataset/kind;folder.mkdir(parents=True,exist_ok=True)
    sig=signature(args,digest,dataset,kind)
    if (folder/'results.json').exists() and not args.evaluate_only:
        old=json.loads((folder/'results.json').read_text())
        if old['signature']!=sig:raise ValueError('Existing completed configuration differs; use fresh --out')
        print(f'SKIP {dataset}/{kind}',flush=True);return
    if args.evaluate_only:
        args.effective_batch=min(args.effective_batch,json.loads((folder/'results.json').read_text()).get('effective_batch_size',args.batch_size))
    width=1 if dataset=='CAMP' else 10;cfg=dict(hidden=args.hidden,layers=args.layers,dropout=args.dropout,heads=4,atom_encoding=args.atom_encoding,pool_mode=args.pool_mode,loss_weight=args.loss_weight,schedule=args.schedule)
    lookup={}
    if kind=='prott5_gine':
        cache=torch.load(args.out/'prepared'/f'{dataset}_prot.pt',map_location='cpu',weights_only=False)
        lookup=dict(zip(cache['sequences'],cache['embeddings']))
    if kind=='gcn_rwse':
        import rwse_helpers as rw
        prepared=args.out/'prepared'/f'{dataset}_rwse.pt'
        if prepared.exists():
            rs=torch.load(prepared,map_location='cpu',weights_only=False)
            if rs['digest']!=digest:raise ValueError('RWSE input digest mismatch')
            data=rs['data']
        else:
            data={}
            for split,gs in raw.items():
                data[split]=[]
                for i,g in enumerate(gs):
                    b=lrgb.fine_graph_data(g,torch.zeros(1024))
                    n=len(g['node_feats'])
                    b.x=rw.categorical_atom_composition(g['node_feats'],np.arange(n),n)
                    b.rwse=rw.compute_rwse(b.edge_index,n);b.edge_weight=rw.normalized_edge_weights(b.edge_index,n)
                    data[split].append(b)
                    if (i+1)%500==0:print(f'{dataset} RWSE {split} {i+1}/{len(gs)}',flush=True)
            torch_save(dict(digest=digest,data=data),prepared)
        model=rw.GCNWithRWSE(cfg['hidden'],cfg['layers'],3,cfg['dropout'],outputs=width)
    else:
        data={s:[lrgb.fine_graph_data(g,lookup.get(g['sequence'],torch.zeros(1024))) for g in gs] for s,gs in raw.items()}
        from tuned_models import TunedNet
        model=TunedNet(kind,cfg['hidden'],cfg['layers'],cfg['dropout'],args.atom_encoding,args.pool_mode,outputs=width)
    model=model.to('cuda:0');optim=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    gen=torch.Generator().manual_seed(args.seed)
    loaders={s:DataLoader(gs,batch_size=getattr(args,'effective_batch',args.batch_size),shuffle=s=='train',num_workers=0,
                          generator=gen if s=='train' else None) for s,gs in data.items()}
    labels=np.stack([g['labels'].reshape(-1) for g in raw['train']]);positive=labels.sum(0)
    pw=torch.tensor((len(labels)-positive)/np.maximum(positive,1),dtype=torch.float32,device='cuda:0')
    if args.loss_weight=='none':pw=None
    elif args.loss_weight=='sqrt':pw=pw.sqrt()
    import math
    schedule=torch.optim.lr_scheduler.LambdaLR(optim,lambda e: min(1.,(e+1)/5) * (.05+.95*.5*(1+math.cos(math.pi*max(0,e-5)/max(1,args.epochs-5)))) if args.schedule=='cosine' else 1.)
    def epoch(split,train=False):
        model.train(train);ys=[];ps=[];total=0.;count=0
        for b in loaders[split]:
            b=b.to('cuda:0');y=b.y.view(-1,width)
            if train:optim.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                z=model(b).view(-1,width)
                if z.shape!=y.shape:raise ValueError('Logit/label shape mismatch')
                loss=F.binary_cross_entropy_with_logits(z,y,pos_weight=pw)
                if not torch.isfinite(z).all() or not torch.isfinite(loss):raise ValueError('Nonfinite loss/logits')
                if train:
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optim.step()
            ys.append(y.detach().cpu().numpy());ps.append(z.detach().sigmoid().cpu().numpy())
            total+=loss.item()*len(y);count+=len(y)
        return total/count,np.concatenate(ys),np.concatenate(ps)
    best=-1;stale=0;history=[];start=time.monotonic()
    for e in range(1,(0 if args.evaluate_only else args.epochs)+1):
        loss,_,_=epoch('train',True);_,vy,vp=epoch('val');val=metrics(vy,vp)['mAP']
        if val is None:raise ValueError('No positive validation labels')
        history.append(dict(epoch=e,loss=loss,val_AP=val,lr=optim.param_groups[0]['lr']));print(f'{dataset}/{kind} epoch {e:03d} loss={loss:.4f} val_AP={val:.4f}',flush=True)
        if val>best:
            best=val;stale=0;torch_save(dict(model=model.state_dict(),epoch=e,val_AP=val),folder/'best.pt')
        else:stale+=1
        schedule.step()
        if stale>=args.patience:break
    torch.cuda.synchronize();minutes=(time.monotonic()-start)/60
    checkpoint=torch.load(folder/'best.pt',map_location='cuda:0',weights_only=False);model.load_state_dict(checkpoint['model'])
    _,vy,vp=epoch('val')
    if args.validation_only:
        np.savez_compressed(folder/'validation_predictions.npz',val_y=vy,val_prob=vp,
                            val_ids=np.array([g['sample_id'] for g in raw['val']]))
        atomic_json(history,folder/'history.json')
        result=dict(dataset=dataset,model=kind,signature=sig,best_epoch=checkpoint['epoch'],best_val_AP=checkpoint['val_AP'],
                    validation=metrics(vy,vp),training_minutes=minutes,settings=cfg,
                    effective_batch_size=getattr(args,'effective_batch',args.batch_size),
                    params=sum(p.numel() for p in model.parameters()),test_evaluated=False)
        atomic_json(result,folder/'results.json')
        print(f'VALIDATION COMPLETE {dataset}/{kind} val_mAP={checkpoint["val_AP"]:.4f}',flush=True)
        return
    best=checkpoint['val_AP']
    if args.evaluate_only:
        prior=json.loads((folder/'results.json').read_text())
        if prior['signature']!=sig:raise ValueError('Winner evaluation configuration mismatch')
        minutes=prior['training_minutes']
        args.effective_batch=min(args.effective_batch,prior.get('effective_batch_size',args.batch_size))
    _,ty,tp=epoch('test')
    expected=np.stack([g['labels'].reshape(-1) for g in raw['test']])
    if not np.array_equal(ty,expected):raise ValueError('Test prediction order differs from source labels')
    fixed=metrics(ty,tp)
    tuned=None
    if width==1:tuned=metrics(ty,tp,camp.validation_threshold(vy.ravel(),vp.ravel()))
    np.savez_compressed(folder/'predictions.npz',val_y=vy,val_prob=vp,test_y=ty,test_prob=tp,
                        val_ids=np.array([g['sample_id'] for g in raw['val']]),test_ids=np.array([g['sample_id'] for g in raw['test']]))
    if not args.evaluate_only:atomic_json(history,folder/'history.json')
    result=dict(dataset=dataset,model=kind,signature=sig,best_epoch=checkpoint['epoch'],best_val_AP=best,
        test=fixed,test_validation_threshold=tuned,validation=metrics(vy,vp),training_minutes=minutes,
        settings=cfg,effective_batch_size=getattr(args,'effective_batch',args.batch_size),requested_batch_size=args.batch_size,protocol='original train / original validation / original test',node_retention_ratio=1.0,
        input_audit=saved['audit'],params=sum(p.numel() for p in model.parameters()),
        optimizer=dict(lr=args.lr,weight_decay=args.weight_decay,epochs=args.epochs,patience=args.patience))
    atomic_json(result,folder/('test_results.json' if args.evaluate_only else 'results.json'));print(f'COMPLETE {dataset}/{kind}: {json.dumps(fixed)}',flush=True)


def fit_with_retry(args,dataset,kind):
    import gc,torch
    args.effective_batch=args.batch_size
    while True:
        retry=False
        try:
            fit(args,dataset,kind)
            return
        except torch.cuda.OutOfMemoryError:
            if args.effective_batch<=4:raise
            args.effective_batch=max(4,args.effective_batch//2)
            print(f'CUDA OOM: restart {dataset}/{kind} with batch {args.effective_batch}',flush=True)
            retry=True
        if retry:
            gc.collect();torch.cuda.empty_cache()

def model_check(args):
    import numpy as np, torch
    import lrgb_helpers as lrgb,camp_helpers as camp,rwse_helpers as rw
    from torch_geometric.data import Batch
    torch.set_num_threads(args.cpu_threads)
    for d in args.datasets:
        width=1 if d=='CAMP' else 10
        g=dict(node_feats=np.zeros((5,9),dtype=np.float32),
               edge_index=np.array([[0,1,1,2,2,3,3,4],[1,0,2,1,3,2,4,3]]),
               edge_attr=np.zeros((8,3),dtype=np.int64),labels=np.zeros(width,dtype=np.float32))
        for m in args.models:
            cfg=dict(hidden=args.hidden,layers=args.layers,dropout=args.dropout);b=lrgb.fine_graph_data(g,torch.zeros(1024))
            if m=='gcn_rwse':
                b.x=rw.categorical_atom_composition(g['node_feats'],np.arange(5),5)
                b.rwse=rw.compute_rwse(b.edge_index,5);b.edge_weight=rw.normalized_edge_weights(b.edge_index,5)
                net=rw.GCNWithRWSE(cfg['hidden'],cfg['layers'],3,cfg['dropout'],outputs=width)
            else:
                from tuned_models import TunedNet
                net=TunedNet(m,cfg['hidden'],cfg['layers'],cfg['dropout'],args.atom_encoding,args.pool_mode,outputs=width)
            batch=Batch.from_data_list([b,b.clone()]).to('cuda:0');net=net.to('cuda:0')
            z=net(batch).view(-1,width)
            if z.shape!=(2,width) or not torch.isfinite(z).all():raise ValueError(f'Model shape check failed: {d}/{m}')
            z.square().mean().backward()
            print(f'Model forward/backward PASS {d}/{m} shape={tuple(z.shape)}',flush=True)
            del net,batch,z;torch.cuda.empty_cache()

def summarize(out):
    rows=[]
    for p in sorted(out.glob('*/*/results.json')):
        r=json.loads(p.read_text())
        for protocol,t in [('fixed_0.5',r['test']),('validation_threshold',r.get('test_validation_threshold'))]:
            if t is None:continue
            row={k:r[k] for k in ('dataset','model','best_epoch','best_val_AP','training_minutes','params','node_retention_ratio')}
            row['threshold_protocol']=protocol;row.update({k:v for k,v in t.items() if not isinstance(v,(dict,list))});rows.append(row)
    if not rows:print('No completed results yet');return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    target=out/'summary.csv';tmp=target.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,target)
    print(target.read_text(),flush=True)

def gpu_devices(indices):
    result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],capture_output=True,text=True)
    found={}
    for line in result.stdout.splitlines():
        parts=[s.strip() for s in line.split(',')]
        if len(parts)==3 and parts[0].isdigit() and parts[1].startswith('GPU-'):found[int(parts[0])]=parts[1]
    good=[]
    for i in indices:
        if i not in found:raise RuntimeError(f'GPU {i} UUID unavailable: {result.stderr}')
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=found[i];env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        test=subprocess.run([sys.executable,'-c','import torch; x=torch.ones((4,4),device="cuda:0"); print(torch.cuda.get_device_name(0),x@x)'],env=env,capture_output=True,text=True)
        if test.returncode:raise RuntimeError(f'GPU {i} CUDA computation failed:\n{test.stderr}')
        print(f'GPU {i} UUID={found[i]} CUDA PASS',flush=True);good.append((i,found[i]))
    return good

def child_command(args):
    cmd=[sys.executable,'-u',str(HERE/'run_original.py')]
    for k in ('out','camp_input','lrgb_data','lrgb_metadata','epochs','patience','batch_size','lr','weight_decay','seed','prot_model','cpu_threads'):
        cmd.extend(['--'+k.replace('_','-'),str(getattr(args,k))])
    for k in ('camp_prot_cache','lrgb_prot_cache'):
        if getattr(args,k):cmd.extend(['--'+k.replace('_','-'),str(getattr(args,k))])
    if args.smoke:cmd.append('--smoke')
    return cmd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'runs/original_seed42')
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1,2,3])
    p.add_argument('--datasets',nargs='+',choices=['CAMP','LRGB'],default=['CAMP','LRGB'])
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--camp-input',type=Path,default=APP/'Coarsening/molecular_benchmark/runs/amp_two_dataset_methods/input/CAMP')
    p.add_argument('--lrgb-data',type=Path,default=Path('/home/sonali/coarsening_application/data_split'))
    p.add_argument('--lrgb-metadata',type=Path)
    p.add_argument('--camp-prot-cache',type=Path);p.add_argument('--lrgb-prot-cache',type=Path)
    p.add_argument('--prot-model',default='Rostlab/prot_t5_xl_uniref50')
    p.add_argument('--epochs',type=int,default=250);p.add_argument('--patience',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=.0005);p.add_argument('--weight-decay',type=float,default=.0002)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--smoke',action='store_true');p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--summarize',action='store_true');p.add_argument('--status',action='store_true')
    p.add_argument('--hidden',type=int,default=192);p.add_argument('--layers',type=int,default=6)
    p.add_argument('--dropout',type=float,default=.2)
    p.add_argument('--atom-encoding',choices=['linear','categorical'],default='categorical')
    p.add_argument('--pool-mode',choices=['mean','both'],default='mean')
    p.add_argument('--loss-weight',choices=['none','sqrt','full'],default='none')
    p.add_argument('--schedule',choices=['constant','cosine'],default='cosine')
    p.add_argument('--validation-only',action='store_true');p.add_argument('--evaluate-only',action='store_true')
    p.add_argument('--model-check',action='store_true')
    p.add_argument('--fit',nargs=2,metavar=('DATASET','MODEL'));p.add_argument('--prepare',choices=['CAMP','LRGB'])
    args=p.parse_args();args.out=args.out.resolve()
    if args.lrgb_metadata is None:args.lrgb_metadata=args.lrgb_data/'lrgb_sequence_metadata'
    if args.smoke:args.epochs=min(args.epochs,2);args.patience=min(args.patience,2)
    if args.status:
        for d in args.datasets:
            for m in args.models:
                folder=args.out/d/m
                print(d,m,'COMPLETE' if (folder/'results.json').exists() else 'FAILED' if (folder/'failure.json').exists() else 'pending/running')
        if (args.out/'queue_status.json').exists():print((args.out/'queue_status.json').read_text())
        return
    if args.summarize:summarize(args.out);return
    if args.fit:fit_with_retry(args,*args.fit);return
    if args.model_check:model_check(args);return
    if args.prepare:
        raw,digest=prepare_inputs(args,args.prepare)
        if 'prott5_gine' in args.models:prepare_protein(args,args.prepare,raw,digest)
        return
    if not args.gpus or len(set(args.gpus))!=len(args.gpus):p.error('Unique GPU indices required')
    args.out.mkdir(parents=True,exist_ok=True)
    lock=open(args.out/'launcher.lock','a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A launcher or its workers already owns this output folder. Do not launch twice.')
    devices=gpu_devices(args.gpus)
    cmd=child_command(args)
    # Check dependencies and metadata paths before launching training.
    check='import numpy, torch, torch_geometric, sklearn, ogb, tqdm; from torch_geometric.transforms import AddRandomWalkPE; import sentencepiece, transformers'
    subprocess.run([sys.executable,'-c',check],check=True)
    if args.preflight_only:
        for d in args.datasets:
            prepare_inputs(args,d)
        print('Input and CUDA preflight PASS; no training launched',flush=True);return
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[0][1];env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    subprocess.run(cmd+['--model-check','--datasets']+args.datasets+['--models']+args.models,env=env,check=True,pass_fds=(lock.fileno(),))
    # Only one frozen encoder is resident during preparation. Reuse caches first.
    for d in args.datasets:
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=devices[0][1];env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        prepare_cmd=cmd+['--prepare',d,'--models']+args.models
        subprocess.run(prepare_cmd,env=env,check=True,pass_fds=(lock.fileno(),))
    jobs=Queue()
    for d in args.datasets:
        for m in args.models:jobs.put((d,m))
    def consume(device):
        i,uuid=device;env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=uuid;env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
        while True:
            try:d,m=jobs.get_nowait()
            except Empty:return
            folder=args.out/d/m;folder.mkdir(parents=True,exist_ok=True)
            failure=folder/'failure.json'
            if failure.exists():failure.unlink()
            with (folder/'train.log').open('a') as f:
                f.write(f'\nLAUNCH GPU {i} UUID {uuid} {time.ctime()}\n');f.flush()
                proc=subprocess.Popen(cmd+['--fit',d,m],env=env,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                atomic_json(dict(pid=proc.pid,gpu=i,uuid=uuid),folder/'worker.json')
                code=proc.wait()
            if code:atomic_json(dict(returncode=code,log=str(folder/'train.log')),failure)
            print(f'{d}/{m} GPU {i}: '+('COMPLETE' if code==0 else f'FAILED ({code}); check train.log'),flush=True)
            jobs.task_done()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:list(pool.map(consume,devices))
    summarize(args.out)
    failures=[str(p) for p in args.out.glob('*/*/failure.json')]
    atomic_json(dict(status='failed' if failures else 'complete',failures=failures),args.out/'queue_status.json')
    if failures:raise SystemExit(f'{len(failures)} jobs failed; successful results retained. Fix errors and rerun to skip completed jobs.')
    print('ALL REQUESTED JOBS COMPLETE',flush=True)

if __name__=='__main__':main()
