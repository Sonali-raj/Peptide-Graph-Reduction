import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,GATConv,GINEConv,global_add_pool
from ogb.graphproppred.mol_encoder import AtomEncoder

class TunedNet(nn.Module):
    def __init__(self,kind,hidden,layers,dropout,atom_encoding,pool_mode,outputs=10):
        super().__init__();self.kind=kind;self.dropout=dropout;self.atom_encoding=atom_encoding;self.pool_mode=pool_mode
        self.node=AtomEncoder(hidden) if atom_encoding=='categorical' else nn.Sequential(nn.Linear(9,hidden),nn.LayerNorm(hidden),nn.ReLU())
        self.edge=nn.Linear(14,hidden) if kind in ('gine','prott5_gine') else None
        self.convs=nn.ModuleList();self.norms=nn.ModuleList()
        for _ in range(layers):
            if kind=='gcn':conv=GCNConv(hidden,hidden)
            elif kind=='gat':conv=GATConv(hidden,hidden//4,heads=4)
            else:conv=GINEConv(nn.Sequential(nn.Linear(hidden,2*hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(2*hidden,hidden)),edge_dim=hidden)
            self.convs.append(conv);self.norms.append(nn.BatchNorm1d(hidden))
        self.projection=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,hidden),nn.ReLU(),nn.Dropout(dropout)) if kind=='prott5_gine' else None
        width=hidden*(1 if pool_mode=='mean' else 2)+(hidden if self.projection is not None else 0)
        head=[nn.Linear(width,2*hidden),nn.ReLU(),nn.Dropout(dropout)]
        if self.projection is not None:head.extend([nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,outputs)])
        else:head.append(nn.Linear(2*hidden,outputs))
        self.head=nn.Sequential(*head)
    def forward(self,b):
        if self.atom_encoding=='categorical' and b.x.shape[1]!=9:
            # Average the original categorical atom embeddings within each saved cluster.
            start=0;x=0
            for emb in self.node.atom_embedding_list:
                stop=start+emb.num_embeddings
                x=x+b.x[:,start:stop]@emb.weight
                start=stop
            if start!=b.x.shape[1]:raise ValueError('Atom composition width mismatch')
        else:
            x=self.node(b.x.long() if self.atom_encoding=='categorical' else b.x)
        edge=self.edge(b.edge_attr) if self.edge is not None else None
        for c,n in zip(self.convs,self.norms):
            z=c(x,b.edge_index,edge) if edge is not None else c(x,b.edge_index)
            x=x+F.dropout(F.relu(n(z)),p=self.dropout,training=self.training)
        total=global_add_pool(x*b.node_mass,b.batch)
        mean=total/global_add_pool(b.node_mass,b.batch).clamp_min(1)
        parts=[mean] if self.pool_mode=='mean' else [mean,total]
        if self.projection is not None:parts.append(self.projection(b.prot))
        return self.head(torch.cat(parts,-1))
