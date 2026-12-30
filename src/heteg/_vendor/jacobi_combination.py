# Source: JacobiConv/impl/models.py; pinned commit in sources.json.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn import MessagePassing, GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import degree
from torch import Tensor


class Combination(nn.Module):
    '''
    A mod combination the bases of polynomial filters.
    Args:
        channels (int): number of feature channels.
        depth (int): number of bases to combine.
        sole (bool): whether or not use the same filter for all output channels.
    '''
    def __init__(self, channels: int, depth: int, sole=False):
        super().__init__()
        if sole:
            self.comb_weight = nn.Parameter(torch.ones((1, depth, 1)))
        else:
            self.comb_weight = nn.Parameter(torch.ones((1, depth, channels)))

    def forward(self, x: Tensor):
        '''
        x: node features filtered by bases, of shape (number of nodes, depth, channels).
        '''
        x = x * self.comb_weight
        x = torch.sum(x, dim=1)
        return x

