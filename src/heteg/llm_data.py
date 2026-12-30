"""Text-only node classification data, with exactly the existing node split."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from .utils import file_hash


@dataclass
class TextDataset:
    name: str
    texts: list
    labels: np.ndarray
    classes: list
    indices: dict
    seed: int
    fingerprint: str
    split_hash: str


def load_text_dataset(name,root=None,*,seed=42):
    from .data import _default_root
    from .registry import canonical_dataset
    name=canonical_dataset(name)
    if name not in {'WebKB','DDInter2'}:raise ValueError('Supply TextDataset directly for a custom schema')
    root=Path(root).expanduser().resolve() if root is not None else _default_root()
    folder=root if root.name==name else root/name
    rows=[json.loads(line) for line in (folder/'node_text.jsonl').open(encoding='utf-8')]
    y=np.load(folder/'labels.npy',allow_pickle=False)
    if y.shape!=(len(rows),) or not np.array_equal(np.unique(y),np.arange(y.max()+1)):
        raise ValueError('Labels must be contiguous and match node rows')
    classes=[None]*(int(y.max())+1)
    for i,row in enumerate(rows):
        if row.get('index')!=i or not isinstance(row.get('text'),str):raise ValueError('Invalid node row')
        label=row['label'];index=int(y[i])
        if classes[index] is not None and classes[index]!=label:raise ValueError('Label map mismatch')
        classes[index]=label
    if len(set(classes))!=len(classes):raise ValueError('Ambiguous class names')
    permutation=np.random.default_rng(seed).permutation(len(rows))
    n=len(rows);a=n//2;b=n//4
    if min(a,b,n-a-b)<1:raise ValueError('Need nonempty train/validation/test sets')
    fingerprint=hashlib.sha256(json.dumps({f:file_hash(folder/f) for f in ['node_text.jsonl','labels.npy']},sort_keys=True).encode()).hexdigest()
    return TextDataset(name,[r['text'] for r in rows],y,classes,
        dict(train=permutation[:a].tolist(),val=permutation[a:a+b].tolist(),test=permutation[a+b:].tolist()),
        seed,fingerprint,hashlib.sha256(permutation.tobytes()).hexdigest())
