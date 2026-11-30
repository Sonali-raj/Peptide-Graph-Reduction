import hashlib
import numpy as np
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

def make_model(kind,hidden,layers,dropout,prot_dim=1024,outputs=1):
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
            if kind=='prott5_gine': tail.extend([nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,outputs)])
            else: tail.append(nn.Linear(2*hidden,outputs))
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
            return self.head(torch.cat(parts,-1)).view(-1,outputs)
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
