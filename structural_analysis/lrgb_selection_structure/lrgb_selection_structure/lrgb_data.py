"""Metadata filtering and saved-graph alignment reproduced from the LRGB selection evaluator."""
import csv,hashlib,json
from pathlib import Path
import numpy as np

METHODS=('random','degree','pagerank','kcore','betweenness')
LABELS=('antifungal','cell_cell_communication','anticancer','drug_delivery_vehicle','antimicrobial','antiviral',
        'antihypertensive','antibacterial','antiparasitic','toxic')
AA=set('ACDEFGHIKLMNPQRSTVWY')


def arr(x):return x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)


def metadata(directory):
    directory=Path(directory)
    names=['peptides_func.csv','lrgb_splits_peptides_func.json','lrgb_splits_peptides_func_valid_seqs.json']
    for name in names:
        if not (directory/name).is_file():raise FileNotFoundError(str(directory/name)+' (existing training metadata required; audit does not download/change it)')
    rows=list(csv.DictReader((directory/names[0]).open()))
    full=json.loads((directory/names[1]).read_text());valid=json.loads((directory/names[2]).read_text())
    if len(rows)!=15535 or set(full)!={'train','valid','test'} or set(valid)!=set(full):raise ValueError('Unexpected Peptides-func metadata')
    valid_ids={i for values in valid.values() for i in values}
    digest=hashlib.sha256(b'lrgb-prott5-atom-gine-v1');records={}
    for split,fold,expected in [('train','Fold1',10873),('valid','Fold2',2331),('test','Test',2331)]:
        if len(full[split])!=expected:raise ValueError('Unexpected full split count')
        kept=[]
        for local,global_id in enumerate(full[split]):
            seq=rows[global_id]['aminoseq'].strip().upper()
            if global_id not in valid_ids or not seq or any(c not in AA for c in seq):continue
            labels=np.asarray([int(rows[global_id][key]) for key in LABELS],dtype=np.float32)
            kept.append(dict(local_index=local,global_index=global_id,sequence=seq,labels=labels))
            digest.update(f'{fold}\t{local}\t{global_id}\t{seq}\t'.encode());digest.update(labels.tobytes())
        records[fold]=kept
    return records,digest.hexdigest(),[directory/n for n in names]


def normalize(g):
    if not isinstance(g,dict):raise ValueError('Expected saved graph dictionary')
    h=dict(g)
    for k in ('node_feats','edge_index','labels','selected_original_nodes'):
        if k in h:h[k]=arr(h[k])
    for k in ('edge_attr','edge_feats','bond_feats','bond_features'):
        if h.get(k) is not None:h[k]=arr(h[k])
    return h


def validate(f,c,method,record):
    f,c=normalize(f),normalize(c);n=len(f['node_feats'])
    if f['node_feats'].ndim!=2 or f['node_feats'].shape[1]!=9:raise ValueError('Expected 9 original atom columns')
    if not np.array_equal(f['labels'].astype(np.float32).reshape(-1),record['labels']):raise ValueError('Metadata/original labels differ')
    if not np.array_equal(c['labels'].astype(np.float32).reshape(-1),record['labels']):raise ValueError('Metadata/selected labels differ')
    if c.get('selection_method')!=method or c.get('hash')!=f.get('hash'):raise ValueError('Selection method/hash mismatch')
    if c.get('original_num_nodes')!=n:raise ValueError('Wrong original node count')
    raw=c['selected_original_nodes'].reshape(-1);ids=raw.astype(np.int64);k=len(ids)
    if not np.array_equal(raw,ids) or k!=int(np.ceil(n*.5)) or len(set(ids))!=k or k<1 or ids.min()<0 or ids.max()>=n:raise ValueError('Invalid retained atom IDs/50% ratio')
    if not np.array_equal(c['node_feats'],f['node_feats'][ids]):raise ValueError('Selected atom features differ')
    ei=f['edge_index'];ce=c['edge_index']
    if ei.ndim!=2 or ei.shape[0]!=2 or not np.array_equal(ei,ei.astype(np.int64)):raise ValueError('Invalid original edges')
    ei=ei.astype(np.int64)
    if ei.size and (ei.min()<0 or ei.max()>=n):raise ValueError('Original edge bounds')
    remap=np.full(n,-1,dtype=np.int64);remap[ids]=np.arange(k);mask=(remap[ei[0]]>=0)&(remap[ei[1]]>=0)
    if not np.array_equal(ce,remap[ei[:,mask]]):raise ValueError('Selected edges are not the saved induced subgraph in original order')
    # These fields may be absent in the raw LRGB graph files. We do not invent
    # or recover bonds because no requested metric depends on bond categories.
    for key in ('edge_attr','edge_feats','bond_feats','bond_features'):
        if f.get(key) is not None and c.get(key) is not None:
            if not np.array_equal(c[key],f[key][mask]):raise ValueError('Saved selected bond features differ')
    return f,c,ids
