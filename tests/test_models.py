import pytest
import torch
from torch_geometric.data import Data
from heteg import load_model, list_models
from heteg.registry import EDGE_MODELS


@pytest.fixture
def graph():
    torch.manual_seed(7)
    edges = torch.tensor([[0,1,1,2,2,3,3,4,4,5,5,0], [1,0,2,1,3,2,4,3,5,4,0,5]])
    data = Data(x=torch.randn(6, 8), edge_index=edges, edge_attr=torch.randn(12, 4), y=torch.tensor([0,1,2,0,1,2]))
    data.train_mask = torch.tensor([1,1,1,0,0,0], dtype=torch.bool)
    data.val_mask = torch.tensor([0,0,0,1,0,0], dtype=torch.bool)
    data.test_mask = torch.tensor([0,0,0,0,1,1], dtype=torch.bool)
    data.name, data.num_classes, data.split_seed = "toy", 3, 42
    data.fingerprint, data.split_hash = "toy_graph_v1", "toy_split_v1"
    data.class_names, data.input_hashes = ["a","b","c"], {}
    return data


@pytest.mark.parametrize("name", list_models())
def test_all_models_train_and_evaluate_finitely(name, graph, tmp_path):
    torch.set_num_threads(2)
    model = load_model(name, graph, hidden_channels=16, num_layers=2, heads=2,
                       cache_dir=str(tmp_path), dropout=0.2)
    model.train()
    out = model(graph)
    assert out.shape == (6, 3)
    loss = torch.nn.functional.cross_entropy(out[graph.train_mask], graph.y[graph.train_mask])
    if getattr(model, "extra_loss", None) is not None:
        loss = loss + model.extra_loss
    if getattr(model, "channel_logits", None) is not None:
        loss = loss + torch.nn.functional.cross_entropy(model.channel_logits[graph.train_mask], graph.y[graph.train_mask])
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    if name in EDGE_MODELS:
        assert model.edge_encoder.weight.grad is not None
        assert model.edge_encoder.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        first, second = model(graph), model(graph)
    assert torch.isfinite(first).all()
    assert torch.allclose(first, second, atol=1e-6)


@pytest.mark.parametrize("name", sorted(EDGE_MODELS))
def test_no_edge_mode_cannot_read_edge_embeddings(name, graph):
    model = load_model(name, graph, use_edge_attr=False, hidden_channels=16, num_layers=2)
    model.eval()
    with torch.no_grad():
        first = model(graph)
        graph.edge_attr = torch.randn_like(graph.edge_attr) * 1000
        second = model(graph)
    assert torch.allclose(first, second)


def test_h2gcn_uses_strict_second_neighbors(graph):
    model = load_model("H2GCN", graph, hidden_channels=8, num_layers=2)
    one, two = model.one.to_dense(), model.two.to_dense()
    assert torch.equal(one.diag(), torch.zeros(6))
    assert torch.equal(two.diag(), torch.zeros(6))
    assert not ((one > 0) & (two > 0)).any()
    assert two[0, 2] > 0 and two[0, 4] > 0 and two[0, 3] == 0


def test_validation_only_training_and_resume(graph, tmp_path):
    from heteg.training import SingleRunTrainer as Trainer
    model = load_model("GCN", graph, hidden_channels=8, num_layers=2, epochs=2, device="cpu")
    trainer = Trainer(model, graph, output_dir=tmp_path, device="cpu")
    result = trainer.fit(evaluate_test=False)
    assert result["test_accuracy"] is None
    resumed = Trainer(load_model("GCN", graph, hidden_channels=8, num_layers=2, epochs=3, device="cpu"), graph, output_dir=tmp_path)
    result = resumed.fit(resume=True)
    assert result["epochs_run"] == 3
    assert 0 <= result["test_accuracy"] <= 1
