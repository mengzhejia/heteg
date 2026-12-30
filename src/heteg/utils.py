import hashlib
import json
import os
import random
from datetime import datetime
from pathlib import Path


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_hash():
    root = Path(__file__).resolve().parent
    files = sorted(root.rglob("*.py"))
    content = {str(p.relative_to(root)): file_hash(p) for p in files}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Sparse CUDA reductions can remain nondeterministic; record this limitation.


def read_config(path=None, **overrides):
    import yaml
    config = dict(seed=42, device="auto", epochs=500, patience=50, lr=0.001,
                  weight_decay=0.0001, hidden_channels=128, num_layers=3,
                  dropout=0.5, heads=4, use_edge_attr=True, threads=4,
                  warmup_epochs=5, eval_period=4)
    if path is not None:
        values = dict(path) if isinstance(path, dict) else (yaml.safe_load(Path(path).read_text()) or {})
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a YAML mapping")
        model = values.pop("model", {})
        training = values.pop("training", {})
        if not isinstance(model, dict) or not isinstance(training, dict):
            raise ValueError("model and training sections must be mappings")
        config.update(model | training | values)
    nested_model = overrides.pop("model", {})
    nested_training = overrides.pop("training", {})
    config.update(nested_model | nested_training | overrides)
    return config


def config_values(config):
    if config is None:return {}
    import yaml
    values=dict(config) if isinstance(config,dict) else (yaml.safe_load(Path(config).read_text()) or {})
    model=values.pop('model',{});training=values.pop('training',{})
    if not isinstance(model,dict) or not isinstance(training,dict):
        raise ValueError('model and training must be mappings')
    return model | training | values
