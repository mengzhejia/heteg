"""Download only official revision-pinned Qwen files, with size/hash checks."""
from pathlib import Path
import json
import time
import requests
from download_deberta import verify

MODEL='Qwen/Qwen2.5-0.5B-Instruct'
REVISION='7ae557604adf67be50417f59c2c2f167def9a775'

def main():
    folder=Path('models/Qwen2.5-0.5B-Instruct');folder.mkdir(parents=True,exist_ok=True)
    response=requests.get(f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true',timeout=120)
    response.raise_for_status();manifest=response.json();assert manifest['sha']==REVISION
    files={'config.json','generation_config.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json','model.safetensors','LICENSE'}
    for meta in manifest['siblings']:
        name=meta['rfilename']
        if name not in files:continue
        final=folder/name;partial=folder/(name+'.part')
        if verify(final,meta):continue
        for attempt in range(5):
            try:
                if verify(partial,meta):partial.replace(final);break
                start=partial.stat().st_size if partial.exists() else 0
                with requests.get(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}',
                    headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(30,120)) as r:
                    r.raise_for_status();append=start and r.status_code==206
                    if append and not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):raise ValueError('Bad Range')
                    total=start if append else 0;last=time.monotonic()
                    with partial.open('ab' if append else 'wb') as out:
                        for block in r.iter_content(1024*1024):
                            out.write(block);total+=len(block)
                            if time.monotonic()-last>15:print(name,total,'/',meta['size'],flush=True);last=time.monotonic()
                if not verify(partial,meta):
                    partial.rename(folder/(name+f'.invalid.{time.time_ns()}'));raise ValueError('Hash mismatch')
                partial.replace(final);print('verified',name,flush=True);break
            except Exception:
                if attempt==4:raise
                time.sleep(3)
    (folder/'download_provenance.json').write_text(json.dumps(dict(model=MODEL,revision=REVISION,files=manifest['siblings']),indent=2))

if __name__=='__main__':main()
