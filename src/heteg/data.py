"""Strict migration-bundle loader; source files are never rewritten."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from .utils import atomic_json, file_hash


def _default_root():
    supplied = os.environ.get("HETEG_DATA_ROOT")
    if supplied:
        return Path(supplied).expanduser()
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "WebKB_DDInter2_migration"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Set HETEG_DATA_ROOT or pass root= to the migration bundle")


def _load_migration_dataset(name, root=None, *, seed=42, split_dir=None, load_edge_attr=True):
    names = {"webkb": "WebKB", "ddinter2": "DDInter2"}
    if name.lower() not in names:
        raise ValueError("Supported datasets: WebKB, DDInter2")
    name = names[name.lower()]
    root = Path(root).expanduser().resolve() if root is not None else _default_root()
    folder = root if root.name == name else root / name
    arrays = {"x": folder / "embeddings/node_embeddings.npy",
              "y": folder / "labels.npy", "edges": folder / "connections_edge_index.npy",
              "edge_features": folder / "embeddings/edge_embeddings.npy"}
    nodes = [json.loads(line) for line in (folder / "node_text.jsonl").open()]
    node_meta = json.loads((folder / "embeddings/node_embedding_metadata.json").read_text())
    x = np.load(arrays["x"], allow_pickle=False)
    y = np.load(arrays["y"], allow_pickle=False).astype(np.int64)
    edges = np.load(arrays["edges"], allow_pickle=False).astype(np.int64)
    n = x.shape[0]
    if x.ndim != 2 or y.shape != (n,) or len(nodes) != n or not np.isfinite(x).all():
        raise ValueError("Invalid node features, labels, or node text alignment")
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.min() < 0 or edges.max() >= n:
        raise ValueError("Invalid COO adjacency")
    if not np.array_equal(np.unique(y), np.arange(y.max() + 1)):
        raise ValueError("Labels must be contiguous nonnegative class IDs")
    classes = node_meta.get("classes") or [None] * (int(y.max()) + 1)
    for i, node in enumerate(nodes):
        if node.get("index") != i:
            raise ValueError(f"Node text index mismatch at row {i}")
        label_id = int(y[i])
        if classes[label_id] is None:
            classes[label_id] = node["label"]
        if classes[label_id] != node["label"]:
            raise ValueError(f"Node label mismatch at row {i}")
    text_edges = [json.loads(line) for line in (folder / "edge_text.jsonl").open()]
    if name == "WebKB":
        endpoints = np.asarray([e["endpoints"] for e in text_edges], dtype=np.int64)
    else:
        endpoints = np.asarray([(e["source"], e["target"]) for e in text_edges], dtype=np.int64)
    m = len(text_edges)
    if endpoints.shape != (m, 2) or endpoints.min() < 0 or endpoints.max() >= n:
        raise ValueError("Invalid text-edge endpoints")
    # Some WebKB records are reciprocal hyperlinks with distinct text. Preserve
    # both records as parallel undirected connections, rather than collapse text.
    keys = np.minimum(endpoints[:, 0], endpoints[:, 1]) * n + np.maximum(endpoints[:, 0], endpoints[:, 1])
    supplied_map = folder / "edge_source_row.npy"
    if supplied_map.exists():
        mapping = np.load(supplied_map, allow_pickle=False).astype(np.int64)
        if mapping.shape != (edges.shape[1],) or mapping.min() < 0 or mapping.max() >= m:
            raise ValueError("Invalid edge_source_row mapping")
    elif (edges.shape[1] == 2*m and np.array_equal(edges[:, :m].T, endpoints)
          and np.array_equal(edges[:, m:].T, endpoints[:, ::-1])):
        # Use the metadata's row correspondence only after verifying every arc.
        mapping = np.tile(np.arange(m), 2)
    elif np.unique(keys).size == m:
        order = np.argsort(keys)
        arc_keys = np.minimum(edges[0], edges[1]) * n + np.maximum(edges[0], edges[1])
        positions = np.searchsorted(keys[order], arc_keys)
        if (positions >= m).any() or not np.array_equal(keys[order][positions], arc_keys):
            raise ValueError("Adjacency arc has no matching text/embedding row")
        mapping = order[positions]
    else:
        raise ValueError("Parallel text edges require an explicit edge_source_row or verified forward/reverse block order")
    mapped_pairs = endpoints[mapping]
    valid_arcs = np.all(mapped_pairs == edges.T, axis=1) | np.all(mapped_pairs[:, ::-1] == edges.T, axis=1)
    if not valid_arcs.all():
        raise ValueError("edge_source_row does not match text-edge endpoints")
    if edges.shape[1] != 2 * m or not np.all(np.bincount(mapping, minlength=m) == 2):
        raise ValueError("Expected exactly two arcs per undirected text edge")
    forward = np.all(mapped_pairs == edges.T, axis=1)
    non_loop = endpoints[:, 0] != endpoints[:, 1]
    if not np.all(np.bincount(mapping[forward], minlength=m)[non_loop] == 1):
        raise ValueError("Each text record must map to one forward and one reverse arc")
    if not np.array_equal(np.sort(edges[0] * n + edges[1]), np.sort(edges[1] * n + edges[0])):
        raise ValueError("Adjacency is not symmetric")
    edge_attr = None
    embeddings = np.load(arrays["edge_features"], mmap_mode="r", allow_pickle=False)
    if embeddings.ndim != 2 or embeddings.shape[0] != m or not np.isfinite(embeddings).all():
        raise ValueError("Invalid edge embeddings")
    if load_edge_attr:
        edge_attr = torch.from_numpy(embeddings[mapping].astype(np.float32))
    input_files = list(arrays.values()) + [folder / "node_text.jsonl", folder / "edge_text.jsonl",
                   folder / "embeddings/node_embedding_metadata.json", folder / "embeddings/edge_embedding_metadata.json"]
    if supplied_map.exists():
        input_files.append(supplied_map)
    hashes = {str(p.relative_to(folder)): file_hash(p) for p in input_files}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    permutation = np.random.default_rng(seed).permutation(n)
    n_train, n_val = int(n * 0.5), int(n * 0.25)
    indices = {"train": permutation[:n_train], "val": permutation[n_train:n_train+n_val],
               "test": permutation[n_train+n_val:]}
    split_hash = hashlib.sha256(permutation.tobytes()).hexdigest()
    data = Data(x=torch.from_numpy(x.astype(np.float32)), y=torch.from_numpy(y),
                edge_index=torch.from_numpy(np.ascontiguousarray(edges)), edge_attr=edge_attr)
    for split, idx in indices.items():
        mask = torch.zeros(n, dtype=torch.bool)
        mask[torch.from_numpy(idx)] = True
        data[f"{split}_mask"] = mask
    data.name, data.num_classes, data.class_names = name, len(classes), classes
    data.split_seed, data.split_hash, data.fingerprint = int(seed), split_hash, fingerprint
    data.source_root, data.input_hashes = str(folder), hashes
    data.num_undirected_edges = m
    data.num_unique_node_pairs = int(np.unique(keys).size)
    data.parallel_text_records = m - data.num_unique_node_pairs
    if split_dir is not None:
        record = dict(dataset=name, seed=seed, fingerprint=fingerprint, split_hash=split_hash,
                      algorithm="numpy.default_rng(seed).permutation; floor 50%, floor 25%, remainder",
                      indices={s: idx.tolist() for s, idx in indices.items()})
        path = Path(split_dir) / f"{name}_seed{seed}_{fingerprint[:12]}.json"
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError(f"Existing split record disagrees with data: {path}")
        atomic_json(path, record)
    return data


def prepare_data(data, *, name=None, seed=42):
    """Validate a user-supplied PyG Data and add reproducible experiment metadata."""
    data = data.clone().cpu()
    data.x = data.x.float()
    data.y = data.y.long().flatten()
    data.edge_index = data.edge_index.long()
    if data.x.ndim != 2 or data.y.shape != (data.num_nodes,) or not torch.isfinite(data.x).all():
        raise ValueError("Expected finite x[N,F] and y[N]")
    if data.edge_index.ndim != 2 or data.edge_index.shape[0] != 2:
        raise ValueError("Expected edge_index[2,E]")
    if data.num_edges and (data.edge_index.min()<0 or data.edge_index.max()>=data.num_nodes):
        raise ValueError("Edge index outside node range")
    if data.edge_attr is not None:
        data.edge_attr = data.edge_attr.float()
        if data.edge_attr.ndim != 2 or len(data.edge_attr)!=data.num_edges or not torch.isfinite(data.edge_attr).all():
            raise ValueError("Expected finite edge_attr[E,D]")
    classes = torch.unique(data.y)
    if not torch.equal(classes,torch.arange(len(classes))):
        raise ValueError("Custom dataset labels must be contiguous class IDs starting at zero")
    masks = [getattr(data,f"{s}_mask",None) for s in ("train","val","test")]
    if all(mask is None for mask in masks):
        n=data.num_nodes
        perm=torch.from_numpy(np.random.default_rng(seed).permutation(n))
        for split,idx in zip(("train","val","test"),(perm[:n//2],perm[n//2:n//2+n//4],perm[n//2+n//4:])):
            mask=torch.zeros(n,dtype=torch.bool);mask[idx]=True
            data[f"{split}_mask"]=mask
    elif any(mask is None for mask in masks):
        raise ValueError("Supply all three split masks or none")
    for split in ("train","val","test"):
        mask=data[f"{split}_mask"]
        if mask.dtype!=torch.bool or mask.shape!=(data.num_nodes,) or not mask.any():
            raise ValueError("Split masks must be nonempty boolean vectors of length N")
    if (data.train_mask.int()+data.val_mask.int()+data.test_mask.int()>1).any():
        raise ValueError("Split masks overlap")
    hashes={}
    for key in ("x","y","edge_index","edge_attr"):
        value=getattr(data,key,None)
        if value is not None:
            hashes[key]=hashlib.sha256(str((tuple(value.shape),str(value.dtype))).encode()+value.contiguous().numpy().tobytes()).hexdigest()
    data.fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    indices={s:getattr(data,f"{s}_mask").nonzero().flatten().tolist() for s in ("train","val","test")}
    data.split_hash=hashlib.sha256(json.dumps(indices,sort_keys=True).encode()).hexdigest()
    data.name=name or getattr(data,"name",None) or "custom"
    data.num_classes=len(classes)
    data.class_names=getattr(data,"class_names",None) or [str(i) for i in range(len(classes))]
    data.split_seed=int(seed)
    data.input_hashes=hashes
    return data


def load_dataset(name, root=None, *, seed=42, split_dir=None, load_edge_attr=True, **kwargs):
    source = kwargs.pop('feature_source', 'embeddings')
    if source not in {'embeddings', 'text'}:
        raise ValueError("feature_source must be embeddings or text")
    if source == 'text':
        from .text import prepare_text_dataset
        root = prepare_text_dataset(name, root=root, **kwargs)
        kwargs = {}
    from .registry import canonical_dataset,DATASET_LOADERS
    if not isinstance(name,str):
        return prepare_data(name,seed=seed)
    name=canonical_dataset(name)
    if name in DATASET_LOADERS:
        data=DATASET_LOADERS[name](root=root,seed=seed,**kwargs)
        return prepare_data(data,name=name,seed=seed)
    return _load_migration_dataset(name,root=root,seed=seed,split_dir=split_dir,load_edge_attr=load_edge_attr)
