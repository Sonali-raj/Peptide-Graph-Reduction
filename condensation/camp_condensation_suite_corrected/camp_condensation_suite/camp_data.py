"""CAMP binary graph inputs. Cache alignment must be explicit."""
from pathlib import Path
import csv
import numpy as np
import torch
from torch_geometric.data import Data
from lrgb_condensation.data import _as_data

ALIASES={'train':('graphs_Fold1','graphs_train','train'), 'val':('graphs_Fold2','graphs_val','val','valid','validation'), 'test':('graphs_Test','graphs_test','test')}

def read_split(root, split):
    choices=[]
    for alias in ALIASES[split]:
        for p in (root/alias,root/(alias+'.pt'),root/(alias+'.csv')):
            if p.exists(): choices.append(p)
    if len(choices)!=1:
        raise ValueError(f'{split}: require exactly one input under {root}; found {choices}. Supported names: {ALIASES[split]} (folder, .pt or .csv)')
    p=choices[0]; records=[]
    if p.is_dir():
        for q in sorted(p.glob('*.pt')):
            records.append((q.name,torch.load(q,map_location='cpu',weights_only=False)))
    elif p.suffix=='.pt':
        raw=torch.load(p,map_location='cpu',weights_only=False)
        if isinstance(raw,dict) and 'graphs' in raw: raw=raw['graphs']
        if not isinstance(raw,list): raise ValueError(f'{p}: expected list of graphs')
        records=[(str(i),g) for i,g in enumerate(raw)]
    else:
        from rdkit import Chem
        from ogb.utils import smiles2graph
        with p.open() as f:
            for i,row in enumerate(csv.DictReader(f)):
                seq=next((row[k].strip().upper() for k in ('sequence','Sequence','seq','peptide') if row.get(k)),None)
                smiles=next((row[k].strip() for k in ('smiles','SMILES') if row.get(k)),None)
                label=next((row[k] for k in ('label','Label','y','target') if k in row),None)
                if label is None or (not seq and not smiles): raise ValueError(f'{p} row {i}: need sequence or smiles, and label columns')
                mol=Chem.MolFromSmiles(smiles) if smiles else Chem.MolFromSequence(seq)
                if mol is None: raise ValueError(f'{p} row {i}: invalid molecule/sequence')
                g=smiles2graph(Chem.MolToSmiles(mol))
                records.append((str(i),Data(x=torch.tensor(g['node_feat']),edge_index=torch.tensor(g['edge_index']),edge_attr=torch.tensor(g['edge_feat']),y=torch.tensor([float(label)]),sequence=seq or '')))
    result=[]
    for key,raw in records:
        g=_as_data(raw)
        if isinstance(raw,dict):
            for name in ('sequence','seq'):
                if name in raw: g.sequence=str(raw[name])
        for field in ('x','edge_index','edge_attr','y'):
            if getattr(g,field,None) is None: raise ValueError(f'{p}/{key}: missing {field}')
        g.y=g.y.float().view(1)
        if not torch.isfinite(g.y).all() or g.y.item() not in (0,1): raise ValueError(f'{key}: binary labels must be 0/1')
        if g.x.ndim!=2 or g.x.shape[1]!=9 or len(g.x)<2: raise ValueError(f'{key}: expected OGB atom features [N,9], N>=2')
        if g.edge_index.ndim!=2 or g.edge_index.shape[0]!=2: raise ValueError(f'{key}: edge_index must be [2,E]')
        if g.edge_attr.shape!=(g.edge_index.shape[1],3): raise ValueError(f'{key}: expected bond attributes [E,3]')
        if g.x.is_floating_point() or g.edge_attr.is_floating_point(): raise ValueError(f'{key}: use original integer OGB molecular features')
        from ogb.utils.features import get_atom_feature_dims,get_bond_feature_dims
        for tensor,dims in ((g.x,get_atom_feature_dims()),(g.edge_attr,get_bond_feature_dims())):
            if tensor.numel() and ((tensor<0).any() or (tensor>=torch.tensor(dims)).any()): raise ValueError(f'{key}: OGB feature category out of range')
        if g.edge_index.numel() and (g.edge_index.min()<0 or g.edge_index.max()>=len(g.x)): raise ValueError(f'{key}: invalid node index')
        # Keep a uniform set of batching attributes; metadata remains deterministic.
        clean=Data(x=g.x.long(),edge_index=g.edge_index.long(),edge_attr=g.edge_attr.long(),y=g.y,num_nodes=len(g.x))
        clean.source_path=f'{split}/{key}'
        if getattr(g,'sequence',None): clean.sequence=g.sequence
        if getattr(g,'prot_emb',None) is not None: clean.prot_emb=g.prot_emb.float().view(1,1024)
        result.append(clean)
    if not result or {g.y.item() for g in result}!={0.,1.}: raise ValueError(f'{split}: need both binary classes')
    return result

def prepare(root,cache=None,need_prot=True):
    splits={s:read_split(root,s) for s in ALIASES}
    seqsets={split:{getattr(g,'sequence','') for g in graphs if getattr(g,'sequence','')} for split,graphs in splits.items()}
    for left,right in (('train','val'),('train','test'),('val','test')):
        overlap=seqsets[left]&seqsets[right]
        if overlap: raise ValueError(f'Exact sequence overlap: {left}/{right}: {len(overlap)}')
    lookup=torch.load(cache,map_location='cpu',weights_only=False) if cache else {}
    if not isinstance(lookup,dict): raise ValueError("CAMP cache must be a dictionary keyed by split/file identifiers")
    if "embeddings" in lookup:
        lookup=lookup["embeddings"]
    # Accept exact sequence keys from the completed CAMP coarsening cache.
    for split,graphs in splits.items():
        for g in graphs:
            sequence=getattr(g,"sequence",None)
            if sequence and sequence in lookup:
                g.prot_emb=torch.as_tensor(lookup[sequence]).float().view(1,1024)
    # Cache uses exact split/file keys, never guessed row offsets.
    for split,graphs in splits.items():
        for g in graphs:
            if g.source_path in lookup: g.prot_emb=torch.as_tensor(lookup[g.source_path]).float().view(1,1024)
            if need_prot and getattr(g,'prot_emb',None) is None:
                raise ValueError(f'Missing CAMP ProtT5 vector for {g.source_path}. Run prepare_prott5.py first, or use embedded prot_emb. Never use the LRGB cache.')
            if getattr(g,'prot_emb',None) is not None and not torch.isfinite(g.prot_emb).all(): raise ValueError('Nonfinite ProtT5 embedding')
            if 'sequence' in g: del g.sequence
    return splits
