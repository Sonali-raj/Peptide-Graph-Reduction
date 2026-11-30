from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,GATConv,GINEConv,global_mean_pool
from ogb.utils.features import get_atom_feature_dims,get_bond_feature_dims

class FeatureEncoder(nn.Module):
    def __init__(self,hidden,edge=False):
        super().__init__()
        self.dims=get_bond_feature_dims() if edge else get_atom_feature_dims()
        self.edge=edge
        self.linear=nn.Linear(sum(self.dims)+int(edge),hidden)
    def forward(self,data):
        raw=data.edge_attr if self.edge else data.x
        if raw.is_floating_point():
            if raw.shape[1]!=self.linear.in_features:
                raise ValueError('Continuous features must be concatenated one-hot features')
            encoded=raw.float()
        else:
            encoded=torch.cat([F.one_hot(raw[:,j].long(),dim).float() for j,dim in enumerate(self.dims)],dim=1)
            if self.edge:
                encoded=torch.cat([encoded,torch.ones((len(raw),1),device=raw.device)],dim=1)
        out=self.linear(encoded)
        residual=getattr(data,'edge_attr_cont' if self.edge else 'x_cont',None)
        # Synthetic latent residual is a custom condensation parameter, not a new encoder.
        if residual is not None: out=out+residual
        return out

class GraphPredictor(nn.Module):
    def __init__(self,architecture,hidden=64,layers=3,dropout=0.,use_prott5=False):
        super().__init__()
        if dropout!=0: raise ValueError('Matched CAMP protocol requires dropout=0')
        self.architecture=architecture.lower();self.use_prott5=use_prott5
        self.node_encoder=FeatureEncoder(hidden)
        self.edge_encoder=FeatureEncoder(hidden,True)
        self.convs=nn.ModuleList()
        for _ in range(layers):
            if self.architecture=='gcn': conv=GCNConv(hidden,hidden)
            elif self.architecture=='gat': conv=GATConv(hidden,hidden,heads=1,edge_dim=hidden)
            elif self.architecture=='gine': conv=GINEConv(nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,hidden)))
            else: raise ValueError(architecture)
            self.convs.append(conv)
        self.prot=nn.Sequential(nn.Linear(1024,hidden),nn.ReLU()) if use_prott5 else None
        self.head=nn.Sequential(nn.Linear(hidden*(2 if use_prott5 else 1),hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,data,return_embedding=False):
        x=self.node_encoder(data);e=self.edge_encoder(data)
        for conv in self.convs:
            x=F.relu(conv(x,data.edge_index) if self.architecture=='gcn' else conv(x,data.edge_index,e))
        z=global_mean_pool(x,data.batch)
        if self.use_prott5: z=torch.cat([z,self.prot(data.prot_emb.view(len(z),1024).float())],dim=-1)
        return z if return_embedding else self.head(z)

def build_model(name,hidden,layers,dropout):
    key=name.lower().replace('+','_').replace('-','_')
    return GraphPredictor('gine' if key in ('prott5_gine','frozen_prott5_gine') else key,
                          hidden,layers,dropout,key in ('prott5_gine','frozen_prott5_gine'))
