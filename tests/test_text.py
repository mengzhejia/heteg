import json
from pathlib import Path

import numpy as np
import pytest

import heteg


@pytest.fixture
def raw(tmp_path):
    folder=tmp_path/'raw'/'WebKB'
    folder.mkdir(parents=True)
    nodes=[dict(index=i,label=f'LABEL_SECRET_{i%2}',text=f'node {i}') for i in range(8)]
    edges=[dict(endpoints=[i,(i+1)%8],text=f'edge {i}') for i in range(8)]
    for name,rows in [('node',nodes),('edge',edges)]:
        (folder/f'{name}_text.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    pairs=np.array([r['endpoints'] for r in edges]).T
    np.save(folder/'connections_edge_index.npy',np.concatenate([pairs,pairs[::-1]],axis=1))
    np.save(folder/'labels.npy',np.arange(8)%2)
    return folder.parent


class TestEncoder:
    __test__=False
    identity={'test_encoder':1, 'pooling':'test'}
    def __init__(self):self.calls=[];self.fail=False
    def encode(self,texts,*,max_length):
        if self.fail and len(self.calls)==2:raise RuntimeError('simulated interruption')
        self.calls.append(list(texts))
        assert all(s.startswith(('node ','edge ')) and 'SECRET' not in s for s in texts)
        return np.array([[int(s.split()[-1]),max_length,1.] for s in texts],dtype=np.float32)


def test_raw_only_to_existing_loader_and_cache(raw,tmp_path):
    backend=TestEncoder()
    options=dict(encoder=backend,cache_dir=tmp_path/'cache',batch_size=2)
    data=heteg.load_dataset('WebKB',root=raw,feature_source='text',**options)
    assert data.x.shape==(8,3) and data.edge_attr.shape==(16,3)
    assert len(backend.calls)==8
    assert (data.edge_attr[:8]==data.edge_attr[8:]).all()
    assert not (raw/'WebKB'/'embeddings').exists()
    other=heteg.load_dataset('WebKB',root=raw,feature_source='text',**options)
    assert len(backend.calls)==8 and data.fingerprint==other.fingerprint
    p=heteg.prepare_text_dataset('WebKB',root=raw,node_max_length=128,**options)
    assert str(p/'WebKB')!=data.source_root


def test_resume_batches_and_refuse_corruption(raw,tmp_path):
    backend=TestEncoder();backend.fail=True
    options=dict(encoder=backend,cache_dir=tmp_path/'cache',batch_size=2)
    with pytest.raises(RuntimeError,match='simulated'):
        heteg.prepare_text_dataset('WebKB',root=raw,**options)
    backend.fail=False
    p=heteg.prepare_text_dataset('WebKB',root=raw,**options)
    assert len(backend.calls)==8  # First two durable batches were reused.
    array=p/'WebKB/embeddings/node_embeddings.npy'
    with array.open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError,match='cache was changed'):
        heteg.prepare_text_dataset('WebKB',root=raw,**options)


def test_registered_encoder(raw,tmp_path):
    heteg.register_text_encoder('unit_encoder',lambda:TestEncoder(),replace=True)
    p=heteg.prepare_text_dataset('WebKB',root=raw,encoder='unit_encoder',cache_dir=tmp_path/'cache')
    assert (p/'WebKB/embeddings/edge_embeddings.npy').exists()
