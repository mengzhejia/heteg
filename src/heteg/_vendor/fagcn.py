# Source: H2GB/H2GB/network/fagcn_model.py; pinned commit in sources.json.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn import MessagePassing, GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import degree


class FALayer(MessagePassing):
    def __init__(self, num_hidden, dropout):
        super(FALayer, self).__init__(aggr='add')
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(2 * num_hidden, 1)
        nn.init.xavier_normal_(self.gate.weight, gain=1.414)

    def forward(self, h, edge_index):
        row, col = edge_index
        norm_degree = degree(row, num_nodes=h.shape[0]).clamp(min=1)
        norm_degree = torch.pow(norm_degree, -0.5)
        h2 = torch.cat([h[row], h[col]], dim=1)
        g = torch.tanh(self.gate(h2)).squeeze()
        norm = g * norm_degree[row] * norm_degree[col]
        norm = self.dropout(norm)
        return self.propagate(edge_index, size=(h.size(0), h.size(0)), x=h, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1,1) * x_j

    def update(self, aggr_out):
        return aggr_out

