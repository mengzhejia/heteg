"""Range download the identical official Qwen weight via ModelScope.

The final bytes must match the SHA256 from the revision-pinned Hugging Face repo.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
import threading
import time
from download_qwen05 import MODEL,REVISION

root=Path('models/Qwen2.5-0.5B-Instruct');root.mkdir(parents=True,exist_ok=True)
r=requests.get(f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true',timeout=120)
r.raise_for_status();manifest=r.json()
meta=next(x for x in manifest['siblings'] if x['rfilename']=='model.safetensors')
size=meta['size'];chunk=16*1024*1024
parts=root/'mirror_parts';parts.mkdir(exist_ok=True)
def download(i):
    start=i*chunk;end=min(size,start+chunk)-1
    path=parts/f'{i:04d}'
    if path.exists() and path.stat().st_size==end-start+1:return
    for attempt in range(5):
        try:
            with requests.get(f'https://modelscope.cn/models/{MODEL}/resolve/master/model.safetensors',
                 headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(30,120)) as r:
                r.raise_for_status()
                if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    raise ValueError('Mirror does not honor requested range')
                temp=path.with_suffix('.part')
                with temp.open('wb') as f:
                    for block in r.iter_content(1024*1024):f.write(block)
            if temp.stat().st_size!=end-start+1:raise ValueError('Incomplete range')
            temp.replace(path);print('range complete',i,flush=True);return
        except Exception:
            if attempt==4:raise
            time.sleep(2)

count=(size+chunk-1)//chunk
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(download,range(count)))
final=root/'model.safetensors';temp=root/'model.safetensors.mirror_verified_part';h=hashlib.sha256()
with temp.open('wb') as out:
    for i in range(count):
        with (parts/f'{i:04d}').open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):out.write(block);h.update(block)
assert temp.stat().st_size==size and h.hexdigest()==meta['lfs']['sha256'],'Official weight hash mismatch'
temp.replace(final)
(root/'download_provenance.json').write_text(json.dumps(dict(model=MODEL,revision=REVISION,
 weight_transport='Official Qwen ModelScope mirror; verified against Hugging Face SHA256',files=manifest['siblings']),indent=2))
print('official weight verified',h.hexdigest(),flush=True)
