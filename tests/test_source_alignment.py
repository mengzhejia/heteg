"""Check retained source definitions and important parameter bindings."""
import ast
from pathlib import Path
from types import SimpleNamespace,MethodType

import pytest
import torch
from torch_geometric.data import Data
import heteg

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('upstream,retained,names',[
 ('H2GB/H2GB/network/fagcn_model.py','fagcn.py',['FALayer']),
 ('H2GB/H2GB/network/mixhop_model.py','mixhop.py',['MixHopLayer']),
 ('H2GB/H2GB/network/linkx_model.py','linkx.py',['MLP']),
 ('GPRGNN/src/GNN_models.py','gprgnn.py',['GPR_prop','GPRGNN']),
 ('JacobiConv/impl/PolyConv.py','jacobiconv.py',['buildAdj','PolyConvFrame','JacobiConv']),
 ('JacobiConv/impl/models.py','jacobi_combination.py',['Combination']),
 ('SGFormer/medium/ours.py','sgformer.py',['full_attention_conv','TransConvLayer','TransConv','SGFormer']),
 ('SGFormer/medium/models.py','sgformer_gcn.py',['GCN']),
 ('GrokFormer/model.py','grokformer.py',['SineEncoding','FeedForwardNetwork','MultiHeadAttention','GrokFormer']),
 ('G2Former/models.py','g2former.py',['init_proj','MultiFConv','CosGNN']),
 ('NodeFormer/nodeformer.py','nodeformer.py',['NodeFormer','softmax_kernel_transformation','kernelized_softmax','kernelized_gumbel_softmax','add_conv_relational_bias']),
])
def test_retained_model_definitions_match_pinned_sources(upstream,retained,names):
    original=ROOT/'vendor'/upstream
    if not original.exists():pytest.skip('Optional upstream checkout is absent from an installed wheel')
    def definitions(path):
        tree=ast.parse(path.read_text())
        return {node.name:ast.dump(node,include_attributes=False) for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef))}
    old=definitions(original);new=definitions(ROOT/'src/heteg/_vendor'/retained)
    for name in names:assert old[name]==new[name],name


@pytest.fixture
def graph():
    from heteg.data import prepare_data
    torch.manual_seed(9)
    return prepare_data(Data(x=torch.randn(12,8),y=torch.arange(12)%3,
        edge_index=torch.tensor([[0,1,1,2,2,3,3,0],[1,0,2,1,3,2,0,3]])),name='SourceCheck')


def test_g2_original_network_with_equivalent_graph_aggregation(graph):
    from heteg._vendor.g2former import CosGNN
    model=heteg.load_model('G2Former',graph,hidden_channels=16,num_layers=2,dropout=0,indropout=0,filter_order=3)
    reference=CosGNN(graph.name,2,3,8,16,3,0,0,'gcn',norm=None)
    reference.load_state_dict(model.core.state_dict())
    adjacency=torch.zeros(12,12)
    adjacency[graph.edge_index[1],graph.edge_index[0]]=1
    adjacency+=torch.eye(12)
    degree=adjacency.sum(1).pow(-0.5)
    normalized=degree[:,None]*adjacency*degree[None,:]
    reference.wconv=MethodType(lambda self,g,x,lg=False:normalized@x,reference)
    model.eval();reference.eval()
    expected,_=reference(SimpleNamespace(ndata={'feat':graph.x}),lg=True)
    assert torch.allclose(model(graph),expected,atol=1e-5)


def test_transformer_flags_are_bound_to_the_upstream_core(graph):
    model=heteg.load_model('SGFormer',graph,hidden_channels=16,trans_layers=2,use_graph=False,use_act=True,alpha=0.2)
    assert len(model.core.trans_conv.convs)==2
    assert model.core.trans_conv.alpha==0.2 and model.core.trans_conv.use_act
    assert not model.core.use_graph
    node=heteg.load_model('NodeFormer',graph,hidden_channels=8,num_layers=2,heads=1,nb_random_features=12,
        rb_order=0,use_gumbel=False,use_jk=True,kernel='relu',projection_matrix_type=None)
    assert node.core.convs[0].nb_random_features==12 and node.core.convs[0].rb_order==0
    assert node.core.use_jk
    assert node(graph).shape==(12,3)


@pytest.mark.parametrize('name',['GATv2','UniMP'])
def test_native_concat_keeps_classifier_dimensions_valid(name,graph):
    # These methods require edge features only if edge text is enabled.
    model=heteg.load_model(name,graph,use_edge_attr=False,hidden_channels=8,num_layers=2,heads=2,conv_kwargs={'concat':True})
    assert model(graph).shape==(12,3)
