"""Unified full-graph models. Upstream cores and adaptations are documented."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import (GCNConv, SAGEConv, ChebConv, APPNP, GATv2Conv,
                                GeneralConv, GINEConv, TransformerConv, PDNConv, PNAConv)
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import degree, add_self_loops, remove_self_loops
from torch_sparse import SparseTensor

from .registry import canonical_model,EDGE_MODELS,model_spec,validate_parameters,normalize_model_parameters
from .utils import read_config,seed_everything,config_values


class StandardGNN(nn.Module):
    def __init__(self, name, data, c):
        super().__init__()
        self.name, self.dropout = name, c["dropout"]
        self.checkpoint_convs=c.get('checkpoint_convs',False)
        self.use_edge_attr = c["use_edge_attr"] and name in EDGE_MODELS
        h, depth, heads = c["hidden_channels"], c["num_layers"], c["heads"]
        d, out = data.num_node_features, data.num_classes
        self.convs = nn.ModuleList()
        edge_dim = data.edge_attr.shape[1] if data.edge_attr is not None else 768
        self.edge_encoder = nn.Linear(edge_dim, h) if self.use_edge_attr else None
        if name in {"APPNP", "GPR-GNN"}:
            self.mlp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(h, out))
            if name == "APPNP":
                self.propagation = APPNP(**(dict(K=c.get('K',10),alpha=c.get('alpha',0.1))|c.get('conv_kwargs',{})))
            else:
                from ._vendor.gprgnn import GPR_prop
                self.propagation = GPR_prop(c.get("K", 10), c.get("alpha", 0.1), "PPR")
            return
        deg_hist = torch.bincount(degree(data.edge_index[1], data.num_nodes, dtype=torch.long))
        dims = [d] + [h] * (depth - 1) + [out]
        kw=c.get("conv_kwargs",{})
        actual_in=d
        for i in range(depth):
            a,b=actual_in,dims[i+1]
            if name == "GCN":
                conv = GCNConv(a, b, **(dict(cached=True)|kw))
            elif name == "GraphSAGE":
                conv = SAGEConv(a, b, **kw)
            elif name == "ChebNet":
                conv = ChebConv(a, b, **(dict(K=c.get("K",3))|kw))
            elif name == "GATv2":
                conv = GATv2Conv(a, b, **(dict(heads=heads,concat=False,dropout=self.dropout,
                                 edge_dim=h if self.use_edge_attr else None)|kw))
            elif name == "GeneralConv":
                conv = GeneralConv(a, b, **(dict(in_edge_channels=h if self.use_edge_attr else None,
                                   heads=heads,attention=c.get('general_attention',True))|kw))
            elif name == "GINE":
                conv = GINEConv(nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, b)),
                                **(dict(edge_dim=h,train_eps=True)|kw))
            elif name == "UniMP":
                conv = TransformerConv(a, b, **(dict(heads=heads,concat=False,beta=True,
                                       dropout=self.dropout,edge_dim=h if self.use_edge_attr else None)|kw))
            elif name == "PDN":
                conv = PDNConv(a, b, **(dict(edge_dim=h if self.use_edge_attr else 1,
                               hidden_channels=h,add_self_loops=True)|kw))
            elif name == "PNA":
                conv = PNAConv(a, b, **(dict(aggregators=["mean", "min", "max", "std"],
                               scalers=["identity", "amplification", "attenuation"],
                               deg=deg_hist,edge_dim=h if self.use_edge_attr else None,
                               towers=1,pre_layers=1,post_layers=1)|kw))
            else:
                raise ValueError(name)
            self.convs.append(conv)
            actual_in=b*conv.heads if name in {'GATv2','UniMP'} and conv.concat else b
        self.checkpoint_convs=c.get('checkpoint_convs',False)
        self.classifier=nn.Linear(actual_in,out) if actual_in!=out else nn.Identity()

    def forward(self, data):
        x = F.dropout(data.x, self.dropout, training=self.training)
        if hasattr(self, "propagation"):
            if self.checkpoint_convs and self.training:
                from torch.utils.checkpoint import checkpoint
                return checkpoint(lambda value:self.propagation(self.mlp(value),data.edge_index),x,use_reentrant=False)
            return self.propagation(self.mlp(x), data.edge_index)
        if self.use_edge_attr:
            if data.edge_attr is None:
                raise ValueError(f"{self.name} requires edge embeddings; load_edge_attr=True")
            edge = self.edge_encoder(data.edge_attr)
        else:
            edge = None
        for i, conv in enumerate(self.convs):
            if self.name in EDGE_MODELS:
                value = edge
                if not self.use_edge_attr and self.name in {"GINE", "PDN"}:
                    width = (conv.lin.in_channels if conv.lin is not None else x.shape[1]) if self.name == "GINE" else 1
                    value = x.new_zeros((data.num_edges, width))
                if self.checkpoint_convs and self.training:
                    from torch.utils.checkpoint import checkpoint
                    x=checkpoint(lambda a,b,op=conv:op(a,data.edge_index,b),x,value,use_reentrant=False)
                else:x = conv(x, data.edge_index, value)
            else:
                if self.checkpoint_convs and self.training:
                    from torch.utils.checkpoint import checkpoint
                    x=checkpoint(lambda a,op=conv:op(a,data.edge_index),x,use_reentrant=False)
                else:x = conv(x, data.edge_index)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), self.dropout, training=self.training)
        return self.classifier(x)


class GPRGNN(nn.Module):
    """Direct adapter of the pinned original GPRGNN model (two MLP maps, K hops)."""
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.gprgnn import GPRGNN as Core
        init = c.get("Init", "PPR")
        alpha = c.get("alpha", 0.1)
        k = c.get("K", 10)
        if init == "SGC":
            if int(alpha) != alpha or not 0 <= alpha <= k:
                raise ValueError("SGC alpha is an integer initial hop index in [0, K]")
            alpha = int(alpha)
        gamma = c.get("Gamma")
        if init == "WS":
            if gamma is None or len(gamma) != k+1:
                raise ValueError("WS initialization requires Gamma with K+1 values")
            gamma = np.asarray(gamma, dtype=np.float32)
        args = SimpleNamespace(hidden=c["hidden_channels"], K=k, alpha=alpha,
                               Init=init, Gamma=gamma, ppnp=c.get("ppnp", "GPR_prop"),
                               dprate=c.get("dprate", 0.5), dropout=c["dropout"])
        dataset = SimpleNamespace(num_features=data.num_node_features, num_classes=data.num_classes)
        self.core = Core(dataset, args)

    def forward(self, data):
        return self.core(data)

    def optimizer_groups(self, config):
        # Original src/train_model.py excludes propagation coefficients from decay.
        return [dict(params=list(self.core.lin1.parameters())+list(self.core.lin2.parameters()),
                     lr=config["lr"], weight_decay=config["weight_decay"]),
                dict(params=self.core.prop1.parameters(), lr=config.get("prop_lr", config["lr"]),
                     weight_decay=config.get("prop_weight_decay", 0.0))]


class FAGCN(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.fagcn import FALayer
        h = c["hidden_channels"]
        self.encoder = nn.Linear(data.num_node_features, h)
        self.convs = nn.ModuleList(FALayer(h, c["dropout"]) for _ in range(c["num_layers"]))
        self.head = nn.Linear(h, data.num_classes)
        self.dropout, self.eps = c["dropout"], c.get("eps", 0.3)

    def forward(self, data):
        x = F.dropout(F.relu(self.encoder(data.x)), self.dropout, training=self.training)
        raw = x
        for conv in self.convs:
            x = conv(x, data.edge_index) + self.eps * raw
        return self.head(x)


class MixHop(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.mixhop import MixHopLayer
        h, depth, hops = c["hidden_channels"], c["num_layers"], c.get("hops", 2)
        self.encoder = nn.Linear(data.num_node_features, h)
        self.convs = nn.ModuleList([MixHopLayer(h if i == 0 else h*(hops+1), h, hops) for i in range(depth)])
        self.norms = nn.ModuleList(nn.BatchNorm1d(h*(hops+1)) for _ in range(depth-1))
        self.head, self.dropout = nn.Linear(h*(hops+1), data.num_classes), c["dropout"]

    def forward(self, data):
        x = self.encoder(data.x)
        edges, weights = gcn_norm(data.edge_index, num_nodes=data.num_nodes, dtype=x.dtype)
        adj = SparseTensor(row=edges[1], col=edges[0], value=weights, sparse_sizes=(data.num_nodes, data.num_nodes))
        for i, conv in enumerate(self.convs):
            x = conv(x, adj)
            if i < len(self.norms):
                x = F.dropout(F.relu(self.norms[i](x)), self.dropout, training=self.training)
        return self.head(x)


class LINKX(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.linkx import MLP
        h = c["hidden_channels"]
        self.encoder = nn.Linear(data.num_node_features, h)
        self.mlpA = MLP(data.num_nodes, h, h, c.get('init_layers_A',1), dropout=0)
        self.mlpX = MLP(h, h, h, c.get('init_layers_X',1), dropout=0)
        self.W = nn.Linear(2*h, h)
        self.head = MLP(h, h, data.num_classes, c["num_layers"], c["dropout"])
        self.inner_activation=c.get('inner_activation',False)
        self.inner_dropout=c.get('inner_dropout',False)

    def forward(self, data):
        adj = torch.sparse_coo_tensor(data.edge_index, data.x.new_ones(data.num_edges),
                                     (data.num_nodes, data.num_nodes)).coalesce()
        xa = self.mlpA(adj, input_tensor=True)
        xx = self.mlpX(self.encoder(data.x), input_tensor=True)
        x=self.W(torch.cat((xa,xx),-1))
        if self.inner_dropout:x=F.dropout(x,training=self.training)
        if self.inner_activation:x=F.relu(x)
        return self.head(F.relu(x + xa + xx), input_tensor=True)


def normalized_sparse(matrix):
    matrix = sp.csr_matrix(matrix, dtype=np.float32)
    deg = np.asarray(matrix.sum(1)).ravel()
    inv = np.zeros_like(deg)
    inv[deg > 0] = deg[deg > 0] ** -0.5
    matrix = (sp.diags(inv) @ matrix @ sp.diags(inv)).tocoo()
    return torch.sparse_coo_tensor(torch.from_numpy(np.vstack([matrix.row, matrix.col]).astype(np.int64)),
                                   torch.from_numpy(matrix.data), matrix.shape).coalesce()


class H2GCN(nn.Module):
    """PyTorch port of the original H2GCN ego/strict-hop/jumping-knowledge design."""
    def __init__(self, data, c):
        super().__init__()
        h, self.depth, self.dropout = c["hidden_channels"], c["num_layers"], c["dropout"]
        edge = data.edge_index.cpu().numpy()
        n = data.num_nodes
        adj = sp.csr_matrix((np.ones(edge.shape[1], np.float32), edge), shape=(n, n))
        adj.setdiag(0)
        adj.eliminate_zeros()
        adj.data[:] = 1
        # Strict distance two: remove BOTH distance-one edges and the diagonal.
        two = adj @ adj
        two.data[:] = 1
        two = two - two.multiply(adj)
        two.setdiag(0)
        two.eliminate_zeros()
        self.register_buffer("one", normalized_sparse(adj), persistent=False)
        self.register_buffer("two", normalized_sparse(two), persistent=False)
        self.encoder = nn.Linear(data.num_node_features, h, bias=False)
        self.head = nn.Linear(h * (2 ** (self.depth + 1) - 1), data.num_classes, bias=False)

    def forward(self, data):
        h = F.relu(self.encoder(data.x))
        outputs = [h]
        for _ in range(self.depth):
            h = torch.cat((torch.sparse.mm(self.one, h), torch.sparse.mm(self.two, h)), -1)
            outputs.append(h)
        return self.head(F.dropout(torch.cat(outputs, -1), self.dropout, training=self.training))


class JacobiGNN(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.jacobiconv import JacobiConv, PolyConvFrame
        from ._vendor.jacobi_combination import Combination
        self.dropout = c["dropout"]
        self.encoder = nn.Linear(data.num_node_features, data.num_classes)
        k = c.get("K", 10)
        self.conv = PolyConvFrame(partial(JacobiConv, a=c.get("jacobi_a", 1.0), b=c.get("jacobi_b", 1.0)),
                                  depth=k,alpha=c.get("pcd_alpha",1.0),aggr=c.get('aggr','gcn'),fixed=c.get('fixed',False))
        self.combination = Combination(data.num_classes,k+1,sole=c.get('sole',False))

    def forward(self, data):
        x = self.encoder(F.dropout(data.x, self.dropout, training=self.training))
        return self.combination(self.conv(x, data.edge_index, x.new_ones(data.num_edges)))


class NodeFormer(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.nodeformer import NodeFormer as Core,softmax_kernel_transformation,relu_kernel_transformation
        if c['kernel'] not in {'softmax','relu'}:raise ValueError('kernel must be softmax or relu')
        if c['kernel']=='softmax' and c['projection_matrix_type'] is None:raise ValueError('softmax kernel requires a random projection')
        self.core = Core(data.num_node_features, c["hidden_channels"], data.num_classes,
                         num_layers=c["num_layers"], num_heads=c["heads"], dropout=c["dropout"],
                         nb_random_features=c.get("random_features",30),rb_order=c.get('rb_order',1),rb_trans=c.get('rb_trans','sigmoid'),
                         nb_gumbel_sample=c.get("gumbel_samples",10),
                         kernel_transformation=softmax_kernel_transformation if c['kernel']=='softmax' else relu_kernel_transformation,
                         **{k:c[k] for k in ('use_bn','use_gumbel','use_residual','use_act','use_jk','use_edge_loss')})
        for conv in self.core.convs:conv.projection_matrix_type=c['projection_matrix_type']
        self.core.reset_parameters()
        self.tau = c.get("tau", 1.0)
        self.loss_weight = c.get("edge_loss_weight", 0.1)
        self.extra_loss = None

    def forward(self, data):
        edges, _ = remove_self_loops(data.edge_index)
        edges, _ = add_self_loops(edges, num_nodes=data.num_nodes)
        adjs=[edges]
        if self.core.convs[0].rb_order>1:
            adj=SparseTensor(row=edges[0],col=edges[1],sparse_sizes=(data.num_nodes,data.num_nodes))
            for _ in range(1,self.core.convs[0].rb_order):
                adj=adj@adj;row,col,_=adj.coo();adjs.append(torch.stack([row,col]))
        result=self.core(data.x,adjs,tau=self.tau)
        if self.core.use_edge_loss:
            out,losses=result
            self.extra_loss=-self.loss_weight*torch.stack(losses).mean()
        else:out=result;self.extra_loss=None
        return out


class SGFormer(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.sgformer import SGFormer as Core
        from ._vendor.sgformer_gcn import GCN
        h, d, out = c["hidden_channels"], data.num_node_features, data.num_classes
        graph = GCN(d,h,h,c["num_layers"],c["dropout"],use_bn=c.get('gnn_use_bn',True),save_mem=c['gnn_save_mem'])
        self.core = Core(d,h,out,num_layers=c['trans_layers'],num_heads=c["heads"],
                         dropout=c["dropout"],gnn=graph,
                         **{k:c[k] for k in ('alpha','graph_weight','use_bn','use_residual','use_weight','use_graph','use_act','aggregate')})
        self.core.trans_conv.use_act=c['use_act']

    def forward(self, data):
        return self.core(SimpleNamespace(graph={"node_feat": data.x, "edge_index": data.edge_index}))


class GrokFormer(nn.Module):
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.grokformer import GrokFormer as Core
        self.core = Core(data.num_classes, data.num_node_features, nlayer=c["num_layers"],
                         hidden_dim=c["hidden_channels"],nheads=c['heads'],k=c.get("spectral_order",10),dim=c['dim'],
                         feat_dropout=c.get('feat_dropout',c["dropout"]),prop_dropout=c.get('prop_dropout',c["dropout"]),
                         tran_dropout=c['tran_dropout'],norm=c['norm'])
        cache = Path(c.get("cache_dir", os.environ.get("HETEG_CACHE", Path.home() / ".cache/heteg")))
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"spectrum_{data.fingerprint}_v1.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                values, vectors = stored["values"], stored["vectors"]
        else:
            from scipy.linalg import eigh
            edge = data.edge_index.cpu().numpy()
            n = data.num_nodes
            adj = sp.csr_matrix((np.ones(data.num_edges, np.float32), edge), shape=(n, n))
            adj.data[:] = 1  # Official normalize_graph binarizes reciprocal links.
            laplacian = sp.csgraph.laplacian(adj, normed=True).toarray().astype(np.float32)
            print(f"Computing full GrokFormer spectrum for {data.name} ({n} nodes)", flush=True)
            values, vectors = eigh(laplacian, check_finite=False, driver="evd", overwrite_a=True)
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.savez(f, values=values, vectors=vectors)
            os.replace(tmp, path)
        if values.shape != (data.num_nodes,) or vectors.shape != (data.num_nodes, data.num_nodes):
            raise ValueError("Invalid cached GrokFormer spectrum")
        self.register_buffer("values", torch.from_numpy(values), persistent=False)
        self.register_buffer("vectors", torch.from_numpy(vectors), persistent=False)

    def forward(self, data):
        return self.core(self.values, self.vectors, data.x)


class G2Former(nn.Module):
    """Original CosGNN class; only its DGL graph aggregation is adapted."""
    def __init__(self, data, c):
        super().__init__()
        from ._vendor.g2former import CosGNN
        class CoreGCN(CosGNN):
            def wconv(self,graph,feat,lg=False):
                return graph.adjacency @ feat
        self.core=CoreGCN(data.name,c['num_layers'],c['filter_order'],data.num_node_features,
            c['hidden_channels'],data.num_classes,c.get('indropout',c['dropout']),c['dropout'],'gcn',
            dot=c['dot'],norm=c['norm'],res=c['res'],mlp_in=c['mlp_in'],mlp_out=True,mode=c['mode'])
        self.channel_logits=None
        self.loss_weight=c['channel_loss_weight']

    def forward(self, data):
        edge, _ = add_self_loops(*remove_self_loops(data.edge_index), num_nodes=data.num_nodes)
        edge, weights = gcn_norm(edge, num_nodes=data.num_nodes, add_self_loops=False, dtype=data.x.dtype)
        adj = SparseTensor(row=edge[1], col=edge[0], value=weights, sparse_sizes=(data.num_nodes, data.num_nodes))
        output,channels=self.core(SimpleNamespace(ndata={'feat':data.x},adjacency=adj),lg=True)
        self.channel_logits=channels[0]
        return output


def load_model(name, data, *, config=None, **overrides):
    name = canonical_model(name)
    spec = model_spec(name)
    explicit = normalize_model_parameters(name,config_values(config)|overrides)
    c = read_config(**spec.defaults)
    c.update(explicit)
    if "seed" not in explicit:
        c["seed"] = data.split_seed
    usage = validate_parameters(name,c)
    seed_everything(c["seed"])
    custom = {"GPR-GNN": GPRGNN, "FAGCN": FAGCN, "MixHop": MixHop, "LINKX": LINKX, "H2GCN": H2GCN,
              "JacobiGNN": JacobiGNN, "NodeFormer": NodeFormer, "SGFormer": SGFormer,
              "GrokFormer": GrokFormer, "G2Former": G2Former}
    model = spec.factory(data,c) if spec.factory else custom[name](data, c) if name in custom else StandardGNN(name, data, c)
    if c.get('checkpoint_convs') and not isinstance(model,StandardGNN):
        raise ValueError('checkpoint_convs currently applies to the PyG stacked/APPNP adapters; use false for this source model')
    model.model_name, model.heteg_config = name, c
    model.graph_fingerprint, model.split_hash = data.fingerprint, data.split_hash
    model.parameter_usage = usage
    model.requested_parameters=dict(explicit)
    return model.float()
