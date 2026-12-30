"""Frozen text encoders and resumable, independent embedding datasets.

Extensions register a factory returning an object with an `identity` JSON mapping,
`encode(texts, max_length=...) -> ndarray[B,D]`, and optionally `close()`.
Only the JSONL text field is ever sent to encode().
"""
import fcntl
import hashlib
import inspect
import json
import shutil
from pathlib import Path

import numpy as np

from .utils import atomic_json, file_hash, now

ENCODERS = {}
DEBERTA_REVISION = '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'


def register_text_encoder(name, factory=None, *, replace=False):
    def install(fn):
        if name in ENCODERS and not replace:
            raise ValueError(f'Text encoder already registered: {name}')
        ENCODERS[name] = fn
        return fn
    return install(factory) if factory is not None else install


@register_text_encoder('deberta-v3-base')
class DebertaEncoder:
    def __init__(self, model='microsoft/deberta-v3-base', revision=None,
                 model_cache=None, local_files_only=False, device='auto'):
        try:
            import transformers
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError('Install requirements.txt to enable DeBERTa encoding') from exc
        import torch
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
        local = Path(model).expanduser()
        if local.is_dir():
            self.path = local.resolve()
            resolved = None
            provenance=self.path/'download_provenance.json'
            if provenance.exists():
                resolved=json.loads(provenance.read_text()).get('revision')
        else:
            # The official default is pinned; alternate repos must specify a revision.
            revision = revision or (DEBERTA_REVISION if model == 'microsoft/deberta-v3-base' else None)
            if revision is None:
                raise ValueError('Specify revision for an alternate model repository')
            try:
                self.path = Path(snapshot_download(model, revision=revision, cache_dir=model_cache,
                    local_files_only=local_files_only,
                    allow_patterns=['config.json', 'tokenizer_config.json', 'special_tokens_map.json',
                                    'spm.model', 'pytorch_model.bin', 'model.safetensors']))
            except OSError as exc:
                raise RuntimeError('Hugging Face download/cache lookup failed. Check connectivity, or run '
                    'scripts/download_deberta.py models/deberta-v3-base and pass '
                    'encoder_config={"model": "models/deberta-v3-base"}. Existing embeddings remain usable.') from exc
            resolved = self.path.name
        files = {p.name: file_hash(p) for p in sorted(self.path.iterdir())
                 if p.name in {'config.json', 'tokenizer_config.json', 'special_tokens_map.json',
                               'spm.model', 'pytorch_model.bin', 'model.safetensors'}}
        if not files or not any(k in files for k in ('model.safetensors', 'pytorch_model.bin')):
            raise FileNotFoundError(f'No model weights found in {self.path}')
        self.identity = dict(backend='deberta-v3-base', model=model if not local.is_dir() else 'local',
            revision=resolved, files=files, transformers=transformers.__version__, torch=torch.__version__,
            pooling='last_hidden_state masked mean including special tokens',
            tokenizer='slow sentencepiece', frozen=True, inference_dtype='float32', device_type=self.device.type)
        self.tokenizer = self.model = None

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoModel, AutoTokenizer
        import torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, use_fast=False, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.path, local_files_only=True, torch_dtype=torch.float32)
        self.model.requires_grad_(False).eval().to(self.device)

    def encode(self, texts, *, max_length):
        import torch
        self._load()
        if max_length > self.model.config.max_position_embeddings:
            raise ValueError('max_length exceeds model maximum positions')
        tokens = self.tokenizer(list(texts), padding=True, truncation=True,
                                max_length=max_length, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return vectors.float().cpu().numpy()

    def close(self):
        import torch
        self.model = self.tokenizer = None
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


def _texts(path):
    values = []
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            item = json.loads(line)
            if not isinstance(item.get('text'), str):
                raise ValueError(f'{path}: row {i} must contain a string text field')
            values.append(item['text'])
    if not values:
        raise ValueError(f'Empty text file: {path}')
    return values


def prepare_text_dataset(name, root=None, *, encoder='deberta-v3-base', encoder_config=None,
                         cache_dir='runs/text_cache', node_max_length=None, edge_max_length=512,
                         batch_size=16, storage_dtype='float16'):
    """Return a cache root readable by the existing load_dataset(name, root=...).

The input may contain raw texts/labels/adjacency only. No precomputed embeddings
are required. Completed batches survive interruption; repeated calls reuse the
same immutable manifest. New texts/weights/settings receive a different cache.
"""
    from .data import _default_root
    from .registry import canonical_dataset
    name = canonical_dataset(name)
    if name not in {'WebKB', 'DDInter2'}:
        raise ValueError('Raw migration parsing currently supports WebKB/DDInter2; register a dataset loader for other schemas')
    root = Path(root).expanduser().resolve() if root is not None else _default_root()
    source = root if root.name == name else root / name
    node_max_length = node_max_length if node_max_length is not None else (256 if name == 'WebKB' else 512)
    if batch_size < 1 or node_max_length < 2 or edge_max_length < 2:
        raise ValueError('batch_size >= 1 and text maximum lengths >= 2 required')
    if storage_dtype not in ('float16', 'float32'):
        raise ValueError('storage_dtype must be float16 or float32')
    nodes, edges = _texts(source/'node_text.jsonl'), _texts(source/'edge_text.jsonl')
    labels = np.load(source/'labels.npy', allow_pickle=False)
    if len(nodes) != len(labels):
        raise ValueError('Node text and label lengths differ')
    required = ['node_text.jsonl', 'edge_text.jsonl', 'labels.npy', 'connections_edge_index.npy']
    required += [f for f in ('node_ids.npy', 'edge_source_row.npy') if (source/f).exists()]
    inputs = {f: file_hash(source/f) for f in required}
    own = isinstance(encoder, str)
    if own:
        if encoder not in ENCODERS:
            raise ValueError(f'Unknown encoder: {encoder}; use register_text_encoder()')
        backend = ENCODERS[encoder](**(encoder_config or {}))
    else:
        backend = encoder
    try:
        identity = dict(backend.identity)
        try:
            factory_file = inspect.getsourcefile(type(backend))
        except TypeError:
            factory_file = None
        manifest = dict(schema=1, dataset=name, encoder=identity, input_files=inputs,
            encoder_source_hash=file_hash(factory_file) if factory_file else None,
            node_max_length=node_max_length, edge_max_length=edge_max_length,
            batch_size=batch_size, storage_dtype=storage_dtype, text_field='text')
        key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        folder = Path(cache_dir).expanduser().resolve()/name/key
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'encoding.lock').open('w') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Encoding already active: {folder}') from exc
            saved = folder/'manifest.json'
            if saved.exists() and json.loads(saved.read_text()) != manifest:
                raise ValueError('Encoding manifest mismatch')
            atomic_json(saved, manifest)
            output = folder/name
            (output/'embeddings').mkdir(parents=True, exist_ok=True)
            for f in required:
                if not (output/f).exists():
                    shutil.copy2(source/f, output/f)
                elif file_hash(output/f) != inputs[f]:
                    raise ValueError(f'Cached graph file was changed: {output/f}')
            try:
                for kind, texts, length in [('node', nodes, node_max_length), ('edge', edges, edge_max_length)]:
                    _encode_rows(backend, kind, texts, length, batch_size, storage_dtype, output, folder, identity)
                atomic_json(folder/'progress.json', dict(status='complete', updated_at=now(), output_root=str(folder)))
            except BaseException as exc:
                atomic_json(folder/'progress.json', dict(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                    updated_at=now(), error=f'{type(exc).__name__}: {exc}'))
                raise
        return folder
    finally:
        if own and hasattr(backend, 'close'):
            backend.close()


def _encode_rows(backend, kind, texts, length, batch_size, dtype, output, folder, identity):
    state_path = folder/f'{kind}_state.json'
    array_path = output/'embeddings'/f'{kind}_embeddings.npy'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(completed_rows=0)
    done = state['completed_rows']
    if done < 0 or done > len(texts):
        raise ValueError('Invalid encoding row checkpoint')
    if state.get('status') == 'complete':
        if not array_path.exists() or file_hash(array_path) != state['sha256']:
            raise ValueError('Completed embedding cache was changed; use a new cache_dir')
        return
    array = None
    if done:
        array = np.lib.format.open_memmap(array_path, mode='r+')
        if array.shape != (len(texts), state['feature_dim']) or str(array.dtype) != dtype:
            raise ValueError('Embedding checkpoint shape/dtype mismatch')
    for start in range(done, len(texts), batch_size):
        stop = min(len(texts), start+batch_size)
        vectors = np.asarray(backend.encode(texts[start:stop], max_length=length))
        if vectors.ndim != 2 or vectors.shape[0] != stop-start or vectors.shape[1] < 1 or not np.isfinite(vectors).all():
            raise ValueError('Encoder must return finite [batch, feature_dim] vectors')
        if array is None:
            array = np.lib.format.open_memmap(array_path, mode='w+', dtype=dtype, shape=(len(texts), vectors.shape[1]))
        if vectors.shape[1] != array.shape[1]:
            raise ValueError('Encoder feature dimension changed between batches')
        with np.errstate(over='ignore'):
            stored = vectors.astype(dtype)
        if not np.isfinite(stored).all():
            raise ValueError('Embedding values overflow storage dtype; use float32')
        array[start:stop] = stored
        array.flush()
        state = dict(status='encoding', kind=kind, completed_rows=stop, total_rows=len(texts),
                     feature_dim=array.shape[1], updated_at=now())
        atomic_json(state_path, state)
        atomic_json(folder/'progress.json', state)
        if start == done or stop == len(texts) or (start//batch_size)%25 == 0:
            print(f'{kind} text encoding: {stop}/{len(texts)}', flush=True)
    dim = array.shape[1]
    del array
    atomic_json(output/'embeddings'/f'{kind}_embedding_metadata.json', dict(
        model=identity, pooling=identity.get('pooling'), frozen=True, feature_dim=dim,
        max_length=length, dtype=dtype, num_rows=len(texts), text_field='text',
        row_order='original JSONL order', dynamic_batch_padding=True))
    atomic_json(state_path, dict(state, status='complete', sha256=file_hash(array_path)))
