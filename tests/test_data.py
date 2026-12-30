import json
import numpy as np
import pytest
import torch
from heteg import load_dataset


def bundle(tmp_path):
    folder = tmp_path / "WebKB"
    (folder / "embeddings").mkdir(parents=True)
    np.save(folder / "embeddings/node_embeddings.npy", np.arange(24, dtype=np.float16).reshape(8, 3))
    np.save(folder / "embeddings/edge_embeddings.npy", np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float16))
    np.save(folder / "labels.npy", np.arange(8, dtype=np.int16) % 2)
    # Deliberately interleave and reverse the stored adjacency arc order.
    edges = np.array([[2, 1, 0, 3, 2, 1], [3, 0, 1, 2, 1, 2]], dtype=np.int32)
    np.save(folder / "connections_edge_index.npy", edges)
    (folder / "node_text.jsonl").write_text("".join(json.dumps(dict(index=i, label=["a", "b"][i % 2], text="node"))+"\n" for i in range(8)))
    (folder / "edge_text.jsonl").write_text("".join(json.dumps(dict(endpoints=e, text="edge"))+"\n" for e in [[0, 1], [1, 2], [2, 3]]))
    (folder / "embeddings/node_embedding_metadata.json").write_text(json.dumps(dict(classes=["a", "b"])))
    (folder / "embeddings/edge_embedding_metadata.json").write_text("{}")
    return folder


def test_edge_features_follow_endpoints_and_splits_are_shared(tmp_path):
    bundle(tmp_path)
    first = load_dataset("WebKB", root=tmp_path, seed=42, split_dir=tmp_path / "splits")
    second = load_dataset("webkb", root=tmp_path, seed=42)
    assert torch.equal(first.edge_attr, torch.tensor([[5.,6.],[1.,2.],[1.,2.],[5.,6.],[3.,4.],[3.,4.]]))
    masks = torch.stack([first.train_mask, first.val_mask, first.test_mask])
    assert masks.sum(1).tolist() == [4, 2, 2]
    assert torch.equal(masks.sum(0), torch.ones(8, dtype=torch.long))
    assert first.split_hash == second.split_hash
    assert first.fingerprint == second.fingerprint


def test_bad_source_mapping_is_rejected(tmp_path):
    folder = bundle(tmp_path)
    np.save(folder / "edge_source_row.npy", np.zeros(6, dtype=np.int64))
    with pytest.raises(ValueError, match="edge_source_row"):
        load_dataset("WebKB", root=tmp_path)


def test_asymmetric_graph_is_rejected(tmp_path):
    folder = bundle(tmp_path)
    path = folder / "connections_edge_index.npy"
    edges = np.load(path)
    edges[:, 0] = [3, 2]
    np.save(path, edges)
    with pytest.raises(ValueError, match="symmetric|forward and one reverse"):
        load_dataset("WebKB", root=tmp_path)


def test_parallel_text_edges_keep_distinct_features(tmp_path):
    folder = bundle(tmp_path)
    pairs = np.array([[0,1], [1,0], [2,3]])
    (folder / "edge_text.jsonl").write_text("".join(json.dumps(dict(endpoints=p.tolist(), text=str(i)))+"\n" for i,p in enumerate(pairs)))
    np.save(folder / "connections_edge_index.npy", np.concatenate([pairs.T, pairs[:, ::-1].T], axis=1))
    data = load_dataset("WebKB", root=tmp_path)
    assert data.num_unique_node_pairs == 2 and data.parallel_text_records == 1
    assert torch.equal(data.edge_attr[:3], torch.tensor([[1.,2.],[3.,4.],[5.,6.]]))
    assert torch.equal(data.edge_attr[:3], data.edge_attr[3:])
