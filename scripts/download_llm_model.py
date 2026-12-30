"""Revision-pinned Qwen shard download with official size/SHA checks."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import requests

from heteg.utils import atomic_json,now


def verify(path,meta):
    if not path.exists() or path.stat().st_size!=meta['size']:return False
    h=hashlib.sha256() if 'lfs' in meta else hashlib.sha1(f"blob {meta['size']}\0".encode())
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()==(meta['lfs']['sha256'] if 'lfs' in meta else meta['blobId'])


def run(spec,status_path):
    folder=Path(spec['path']);folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'download.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    repo=spec['repo'];revision=spec['revision']
    manifest_path=folder/'hf_pinned_manifest.json'
    if manifest_path.exists():manifest=json.loads(manifest_path.read_text())
    else:
        r=requests.get(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true',timeout=120)
        r.raise_for_status();manifest=r.json()
        if manifest['sha']!=revision:raise ValueError('Model revision mismatch')
        atomic_json(manifest_path,manifest)
    if manifest['sha']!=revision:raise ValueError('Model revision mismatch')
    direct=requests.Session();direct.trust_env=False
    wanted=[x for x in manifest['siblings'] if x['rfilename'] not in {'.gitattributes','README.md'}
            and (x['rfilename'].endswith(('.json','.safetensors','.model')) or x['rfilename'] in {'LICENSE','merges.txt'})]
    # Tokenizer files first, then weights; never expose a partial shard as complete.
    wanted.sort(key=lambda x:(x['rfilename'].endswith('.safetensors'),x['rfilename']))
    for meta in wanted:
        name=meta['rfilename'];target=folder/name
        if verify(target,meta):continue
        atomic_json(status_path,dict(status='downloading',model=repo,file=name,updated_at=now()))
        if meta['size']<32*1024*1024:
            for attempt in range(5):
                try:
                    try:
                        r=direct.get(f'https://modelscope.cn/models/{repo}/resolve/master/{name}',timeout=120);r.raise_for_status()
                    except requests.RequestException:
                        r=requests.get(f'https://huggingface.co/{repo}/resolve/{revision}/{name}',timeout=120);r.raise_for_status()
                    temp=target.with_suffix(target.suffix+'.part');temp.write_bytes(r.content)
                    if not verify(temp,meta):raise ValueError('Metadata/tokenizer hash mismatch')
                    temp.replace(target);break
                except Exception:
                    if attempt==4:raise
                    time.sleep(3)
        else:
            chunk=16*1024*1024;size=meta['size'];count=(size+chunk-1)//chunk
            parts=folder/'download_parts'/name;parts.mkdir(parents=True,exist_ok=True)
            def fetch(i):
                start=i*chunk;end=min(size,start+chunk)-1;path=parts/f'{i:05d}'
                if path.exists() and path.stat().st_size==end-start+1:return
                for attempt in range(5):
                    try:
                        with direct.get(f'https://modelscope.cn/models/{repo}/resolve/master/{name}',
                             headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(30,120)) as response:
                            response.raise_for_status()
                            if response.status_code!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                                raise ValueError('Mirror did not honor Range')
                            temp=path.with_suffix('.part')
                            with temp.open('wb') as f:
                                for block in response.iter_content(1024*1024):f.write(block)
                        if temp.stat().st_size!=end-start+1:raise ValueError('Incomplete shard range')
                        temp.replace(path);print(repo,name,'part',i,'/',count,flush=True);return
                    except Exception:
                        if attempt==4:raise
                        time.sleep(3)
            with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,range(count)))
            temp=target.with_suffix('.verified.part')
            with temp.open('wb') as out:
                for i in range(count):
                    with (parts/f'{i:05d}').open('rb') as f:
                        for block in iter(lambda:f.read(8*1024*1024),b''):out.write(block)
            if not verify(temp,meta):raise ValueError('Official shard SHA256 mismatch; mirror version may differ')
            temp.replace(target)
        print('verified',repo,name,flush=True)
    atomic_json(folder/'download_provenance.json',dict(model=repo,revision=revision,
        transport='Official Qwen ModelScope mirror for shards; verified against pinned HF manifest',files=wanted))
    atomic_json(status_path,dict(status='complete',model=repo,revision=revision,path=str(folder),updated_at=now()))


if __name__=='__main__':
    plan=json.loads(Path(sys.argv[1]).read_text());key=sys.argv[2];status=Path(sys.argv[3])
    try:run(plan['models'][key],status)
    except BaseException as exc:
        atomic_json(status,dict(status='failed',updated_at=now(),error=f'{type(exc).__name__}: {exc}'))
        raise
