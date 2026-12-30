"""HTTPS GET fallback for proxies that strip Hugging Face HEAD metadata.

Downloads official, revision-pinned files and verifies Hub size/hash metadata.
Incomplete .part files are resumed when the server honors Range.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
import requests

REVISION='8ccc9b6f36199bec6961081d44eb72fb3f7353f3'
MODEL='microsoft/deberta-v3-base'


def verify(path,meta):
    if not path.exists() or path.stat().st_size!=meta['size']:return False
    if 'lfs' in meta:
        h=hashlib.sha256()
    else:
        h=hashlib.sha1();h.update(f"blob {meta['size']}\0".encode())
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()==(meta['lfs']['sha256'] if 'lfs' in meta else meta['blobId'])


def main(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true'
    response=requests.get(url,timeout=120);response.raise_for_status()
    manifest=response.json()
    assert manifest['sha']==REVISION
    wanted={'config.json','pytorch_model.bin','spm.model','tokenizer_config.json'}
    for meta in manifest['siblings']:
        name=meta['rfilename']
        if name not in wanted:continue
        final=folder/name;partial=folder/(name+'.part')
        if verify(final,meta):continue
        for attempt in range(5):
            try:
                if verify(partial,meta):partial.replace(final);break
                start=partial.stat().st_size if partial.exists() else 0
                with requests.get(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}',
                    headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(30,120)) as r:
                    r.raise_for_status()
                    append=start and r.status_code==206
                    if append and not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                        raise ValueError('Invalid resume Content-Range')
                    total=start if append else 0
                    with partial.open('ab' if append else 'wb') as out:
                        last=time.monotonic()
                        for block in r.iter_content(1024*1024):
                            out.write(block);total+=len(block)
                            if time.monotonic()-last>10:
                                print(name,total,'/',meta['size'],flush=True);last=time.monotonic()
                if not verify(partial,meta):
                    partial.rename(folder/(name+f'.invalid.{time.time_ns()}'))
                    raise ValueError(f'Official size/hash verification failed for {name}')
                partial.replace(final)
                print('verified',name,flush=True);break
            except Exception:
                if attempt==4:raise
                time.sleep(3)
    (folder/'download_provenance.json').write_text(json.dumps(dict(model=MODEL,revision=REVISION,files=manifest['siblings']),indent=2))


if __name__=='__main__':main(sys.argv[1])
