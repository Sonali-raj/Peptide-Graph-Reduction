#!/usr/bin/env python3
"""Train on selected Fold1; select on original Fold2; evaluate original Test.

Reuses the user's original ProtT5+GINE model, loss and metrics from
original_reference.py. Selected atoms are mapped back to their original bond
attributes. The frozen sequence vector still describes the complete peptide.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GATConv, GINEConv, global_add_pool

import original_reference as ref


class GraphPredictor(nn.Module):
    """Shared atom encoder and readout for graph-only GCN/GAT/GINE baselines."""
    def __init__(self, kind, hidden, layers, dropout):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        self.node_encoder = nn.Sequential(nn.Linear(9, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.edge_encoder = nn.Linear(sum(ref.BOND_FEATURE_DIMS) + 1, hidden) if kind == 'gine' else None
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if kind == 'gcn':
                conv = GCNConv(hidden, hidden)
            elif kind == 'gat':
                conv = GATConv(hidden, hidden // 4, heads=4, concat=True)
            else:
                mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(),
                                    nn.Dropout(dropout), nn.Linear(2 * hidden, hidden))
                conv = GINEConv(mlp, edge_dim=hidden)
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden))
        self.head = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(2 * hidden, 10))

    def forward(self, data):
        x = self.node_encoder(data.x)
        edge = self.edge_encoder(data.edge_attr) if self.edge_encoder is not None else None
        for conv, norm in zip(self.convs, self.norms):
            z = conv(x, data.edge_index, edge) if edge is not None else conv(x, data.edge_index)
            x = x + F.dropout(F.relu(norm(z)), p=self.dropout, training=self.training)
        summed = global_add_pool(x * data.node_mass, data.batch)
        mean = summed / global_add_pool(data.node_mass, data.batch).clamp_min(1)
        return self.head(torch.cat((mean, summed), -1))


def selected_data(fine, chosen, prot):
    """Filter raw bond rows by original atom IDs; never guess bonds from new IDs."""
    fine_edge = torch.as_tensor(fine['edge_index'], dtype=torch.long)
    fine_nodes = torch.as_tensor(fine['node_feats'], dtype=torch.float32)
    original_ids = torch.as_tensor(chosen['selected_original_nodes'], dtype=torch.long)
    reduced_edge = torch.as_tensor(chosen['edge_index'], dtype=torch.long)
    reduced_nodes = torch.as_tensor(chosen['node_feats'], dtype=torch.float32)
    n = len(fine_nodes)
    if (len(original_ids) != len(reduced_nodes) or original_ids.unique().numel() != len(original_ids)
            or original_ids.numel() == 0 or original_ids.min() < 0 or original_ids.max() >= n
            or not torch.equal(reduced_nodes, fine_nodes[original_ids])):
        raise ValueError('Selected atom IDs/features mismatch original graph')
    mapped = torch.full((n,), -1, dtype=torch.long)
    mapped[original_ids] = torch.arange(len(original_ids))
    mask = (mapped[fine_edge[0]] >= 0) & (mapped[fine_edge[1]] >= 0)
    if not torch.equal(mapped[fine_edge[:, mask]], reduced_edge):
        raise ValueError('Selected edge order or endpoints do not match raw LRGB bonds')
    raw_bonds = ref.numpy_value(fine['edge_attr'])
    if len(raw_bonds) != fine_edge.shape[1]:
        raise ValueError('Raw edge features have a different edge count')
    bonds = ref.bond_one_hot(raw_bonds[mask.numpy()])
    features = np.concatenate((bonds, np.ones((len(bonds), 1), dtype=np.float32)), axis=1)
    if not np.array_equal(ref.labels_from_graph(fine), ref.labels_from_graph(chosen)):
        raise ValueError('Selected graph labels mismatch original graph')
    return Data(x=reduced_nodes, edge_index=reduced_edge, edge_attr=torch.from_numpy(features),
                node_mass=torch.ones((len(reduced_nodes), 1)),
                y=torch.tensor(ref.labels_from_graph(fine), dtype=torch.float32).view(1, 10),
                prot=prot.view(1, -1))


def load_cache(cache_path, digest, model_name, records, needed):
    if not needed:
        return {}, 1024
    if cache_path is None or not cache_path.is_file():
        raise FileNotFoundError('ProtT5 cache required for prott5_gine; pass --prot-cache')
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    if cache.get('digest') != digest or cache.get('model_name') != model_name:
        raise ValueError('ProtT5 cache digest/model mismatch with original trainer metadata')
    ids = [int(v) for v in cache['global_ids'].tolist()]
    embeddings = cache['embeddings'].float()
    if len(ids) != len(set(ids)) or embeddings.shape[0] != len(ids):
        raise ValueError('Invalid ProtT5 cache ID/embedding alignment')
    lookup = dict(zip(ids, embeddings))
    missing = [r['global_index'] for fold in records.values() for r in fold if r['global_index'] not in lookup]
    if missing:
        raise ValueError(f'ProtT5 cache missing {len(missing)} selected sequence IDs')
    return lookup, embeddings.shape[1]


def prepare_fold(args, records, fold, method, lookup, prot_dim):
    raw_cache, output = {}, []
    subset = records[fold]
    if args.smoke:
        subset = subset[: {'Fold1': 64, 'Fold2': 64, 'Test': 64}[fold]]
    for i, record in enumerate(subset):
        idx = record['local_index']
        name = f'{fold}_{idx:06d}.pt'
        fine_path = args.data_dir / f'graphs_{fold}' / name
        fine_stored = torch.load(fine_path, map_location='cpu', weights_only=False)
        fine = ref.ensure_fine_edge_attr(fine_stored, args.data_dir, fold, idx, raw_cache)
        if not np.array_equal(ref.labels_from_graph(fine), record['labels']):
            raise ValueError(f'Metadata and graph labels differ: {fine_path}')
        prot = lookup.get(record['global_index'], torch.zeros(prot_dim))
        if fold == 'Fold1':
            path = args.selection_dir / method / name
            chosen = torch.load(path, map_location='cpu', weights_only=False)
            if (chosen.get('selection_method') != method or chosen.get('hash') != fine_stored.get('hash')
                    or chosen.get('original_num_nodes') != len(fine_stored['node_feats'])
                    or not torch.equal(torch.as_tensor(fine_stored['edge_index']),
                                       torch.as_tensor(fine['edge_index']))):
                raise ValueError(f'Selection/raw alignment failed: {path}')
            data = selected_data(fine, chosen, prot)
        else:
            data = ref.fine_graph_data(fine, prot)
        output.append(data)
        if i % 2000 == 0:
            print(f'[{method}] loaded {fold}: {i+1}/{len(subset)}', flush=True)
    return output


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def one_run(args, method, kind, records, digest, lookup, prot_dim):
    seed_all(args.seed)
    output = args.out_dir / method / kind
    output.mkdir(parents=True, exist_ok=True)
    datasets = {fold: prepare_fold(args, records, fold, method, lookup, prot_dim)
                for fold in ('Fold1', 'Fold2', 'Test')}
    g = torch.Generator().manual_seed(args.seed)
    loaders = {fold: DataLoader(ds, batch_size=args.batch_size, shuffle=(fold == 'Fold1'),
                                generator=g if fold == 'Fold1' else None)
               for fold, ds in datasets.items()}
    if kind == 'prott5_gine':
        model = ref.ProtT5AtomGINE(prot_dim, args.hidden, args.layers, args.dropout)
    else:
        model = GraphPredictor(kind, args.hidden, args.layers, args.dropout)
    model.to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    labels = torch.cat([item.y for item in datasets['Fold1']])
    pos_weight = ((len(labels) - labels.sum(0)) / labels.sum(0).clamp_min(1)).to(args.device)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    started, best, bad = time.time(), -math.inf, 0
    ckpt = output / 'best.pt'
    for epoch in range(1, args.epochs + 1):
        loss, _, _ = ref.collect_epoch(model, loaders['Fold1'], args.device,
                                       optimizer=opt, pos_weight=pos_weight, scaler=scaler, amp=False)
        _, y, p = ref.collect_epoch(model, loaders['Fold2'], args.device,
                                    pos_weight=pos_weight, scaler=scaler, amp=False)
        val = ref.metrics(y, p)['mean_average_precision']
        print(f'[{method}/{kind}] Epoch {epoch:03d} loss={loss:.4f} val_mAP={val:.4f}', flush=True)
        if val > best:
            best, bad = val, 0
            torch.save(dict(state=model.state_dict(), epoch=epoch, val_mAP=val), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                break
    saved = torch.load(ckpt, map_location=args.device, weights_only=False)
    model.load_state_dict(saved['state'])
    _, y, p = ref.collect_epoch(model, loaders['Test'], args.device,
                                pos_weight=pos_weight, scaler=scaler, amp=False)
    test = ref.metrics(y, p)
    result = dict(method=method, model=kind, best_epoch=saved['epoch'], best_val_mAP=best,
                  test_mAP=test['mean_average_precision'], test_AUROC=test['mean_auroc'],
                  test_F1_micro=test['f1_micro_at_0_5'], training_minutes=(time.time()-started)/60,
                  train_graphs=len(datasets['Fold1']), val_graphs=len(datasets['Fold2']),
                  test_graphs=len(datasets['Test']), test_metrics=test, metadata_digest=digest,
                  train='selected Fold1', validation='original Fold2', test='original Test',
                  prot_policy='full-sequence frozen ProtT5 vector' if kind=='prott5_gine' else 'none',
                  args={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()})
    (output/'results.json').write_text(json.dumps(result,indent=2))
    print(f'[{method}/{kind}] TEST mAP={result["test_mAP"]:.4f} AUROC={result["test_AUROC"]:.4f}',flush=True)
    return {key: result[key] for key in ('method','model','best_epoch','best_val_mAP','test_mAP','test_AUROC','test_F1_micro','training_minutes','train_graphs','val_graphs','test_graphs')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--selection-dir', type=Path, required=True)
    p.add_argument('--metadata-dir', type=Path)
    p.add_argument('--prot-cache', type=Path)
    p.add_argument('--prot-model', default='Rostlab/prot_t5_xl_uniref50')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--methods', nargs='+', choices=('random','degree','pagerank','kcore','betweenness'), default=['betweenness'])
    p.add_argument('--models', nargs='+', choices=('gcn','gat','gine','prott5_gine'), default=['gcn','gat','gine','prott5_gine'])
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--patience', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--hidden', type=int, default=192)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--dropout', type=float, default=.35)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=2e-4)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.metadata_dir is None:
        args.metadata_dir = args.data_dir/'lrgb_sequence_metadata'
    records, audit, digest = ref.load_records(args.metadata_dir)
    print('Sequence audit:', json.dumps(audit), flush=True)
    lookup, prot_dim = load_cache(args.prot_cache, digest, args.prot_model, records,
                                  'prott5_gine' in args.models)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows=[]
    for method in args.methods:
        for model in args.models:
            rows.append(one_run(args,method,model,records,digest,lookup,prot_dim))
            with (args.out_dir/'summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader(); w.writerows(rows)
    print('Saved:',args.out_dir/'summary.csv')


if __name__=='__main__':
    main()
