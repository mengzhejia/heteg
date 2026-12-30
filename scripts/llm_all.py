"""Queue all remaining four-model/two-dataset LLM experiments, one pair per GPU.

launch/status/stop operate detached snapshots. Large models wait for free memory.
Each worker validates ordinary LoRA, evaluates base, searches seed42, reuses for43.
"""
import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

from heteg.utils import atomic_json,now
from heteg.llm import default_prompt,register_llm_prompt
try:from pilot_helpers import summary as pair_summary
except ImportError:from llm_pilot import summary as pair_summary


@register_llm_prompt('atc_node_classification_v1',replace=True)
def atc_prompt(text,classes,dataset):
    return [default_prompt(text,classes,dataset)[0],dict(role='user',content=
        'Task: classify the drug into exactly one WHO ATC level-1 anatomical main group. '
        'Each allowed category is a first-level ATC letter code.\n'
        f'Allowed categories: {", ".join(classes)}\nDrug description:\n{text}\nATC category:')]


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default


def stop_signal(signum,frame):raise KeyboardInterrupt('Stop requested; checkpoints and prediction caches retained')


def worker(root,key):
    import heteg
    import torch
    plan=read(root/'plan.json');task=next(t for t in plan['tasks'] if t['key']==key)
    folder=root/'tasks'/key;folder.mkdir(parents=True,exist_ok=True)
    status=folder/'status.json';model=plan['models'][task['model']]['path']
    config=dict(plan['config'])|plan.get('dataset_overrides',{}).get(task['dataset'],{})|plan['models'][task['model']].get('training_overrides',{})|dict(device='cuda:0')
    signal.signal(signal.SIGTERM,stop_signal)
    try:
        # Stress the configured context budget, using only repeated raw text.
        if read(folder/'preflight/result.json',{}).get('status')!='complete':
            atomic_json(status,dict(status='preflight',updated_at=now()))
            data=heteg.load_text_dataset(task['dataset'],root=plan['data_root'],seed=42)
            texts=list(data.texts)
            ids=data.indices['train'][:2]+data.indices['val'][:8]+data.indices['test'][:8]
            for index in ids:texts[index]=(texts[index]+' ')*100
            fingerprint=hashlib.sha256((data.fingerprint+'stress-v1'+json.dumps(ids)).encode()).hexdigest()
            stress=replace(data,texts=texts,fingerprint=fingerprint)
            small=dict(config,seed=42,epochs=1,gradient_accumulation_steps=1,limits=dict(train=2,val=8,test=8))
            pre=heteg.LLMTrainer(model,stress,config=small,output_dir=folder/'preflight')
            pre.fit(tune=False,resume=True)
            del pre,stress,texts,data
        baseline=read(folder/'baseline_results.json',[])
        for seed in [42,43]:
            atomic_json(status,dict(status='baseline',seed=seed,updated_at=now()))
            data=heteg.load_text_dataset(task['dataset'],root=plan['data_root'],seed=seed)
            runner=heteg.LLMTrainer(model,data,config=dict(config,seed=seed),output_dir=folder/f'baseline_seed{seed}')
            validation=runner.evaluate('val');test=runner.evaluate('test');runner.release()
            baseline=[x for x in baseline if x['seed']!=seed]+[dict(seed=seed,validation=validation,test=test)]
            atomic_json(folder/'baseline_results.json',sorted(baseline,key=lambda x:x['seed']))
        atomic_json(status,dict(status='search',seed=42,updated_at=now()))
        data=heteg.load_text_dataset(task['dataset'],root=plan['data_root'],seed=42)
        runner=heteg.LLMTrainer(model,data,config=dict(config,seed=42),output_dir=folder/'search_seed42')
        runner.fit(resume=True)
        atomic_json(status,dict(status='sft',seed=43,updated_at=now()))
        selected=read(folder/'search_seed42/best_config.json')
        data=heteg.load_text_dataset(task['dataset'],root=plan['data_root'],seed=43)
        runner=heteg.LLMTrainer(model,data,config=dict(selected,seed=43,device='cuda:0'),output_dir=folder/'sft_seed43')
        runner.fit(tune=False,resume=True)
        pair_summary(folder)
        atomic_json(status,dict(status='complete',updated_at=now()))
    except BaseException as exc:
        import traceback
        oom=isinstance(exc,torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower()
        atomic_json(status,dict(status='blocked_oom' if oom else 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
            error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),updated_at=now(),
            quantization_switched=False,requires_user_report=oom))
        raise


def available_gpus():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    return {int(line.split(',')[0]):int(line.split(',')[1]) for line in output.strip().splitlines()}


def summary(root):
    plan=read(root/'plan.json');rows=[]
    for reused in plan['reused']:
        value=read(Path(reused['path'])/'summary.json')
        rows.append(dict(model=reused['model'],dataset=reused['dataset'],reused=True,results=value))
    for task in plan['tasks']:
        folder=root/'tasks'/task['key']
        rows.append(dict(model=task['model'],dataset=task['dataset'],reused=False,
            status=read(folder/'status.json',{}),results=pair_summary(folder) if folder.exists() else None))
    atomic_json(root/'summary.json',rows)
    return rows


def controller(root):
    from heteg.jobs import gpu_map
    plan=read(root/'plan.json');mapping=gpu_map([1,2,3]);active={};downloads={}
    lock=(root/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    states={}
    signal.signal(signal.SIGTERM,lambda s,f:(root/'STOP').touch())
    signal.signal(signal.SIGINT,lambda s,f:(root/'STOP').touch())
    def spawn(args,log,extra=None):
        stream=log.open('a',buffering=1);env=os.environ.copy()
        env.update(PYTHONPATH=str(root/'source_snapshot'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
        env.update(extra or {})
        proc=subprocess.Popen([sys.executable,'-u']+args,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        return dict(process=proc,stream=stream)
    for key,spec in plan['models'].items():
        p=root/'downloads'/f'{key}.json';p.parent.mkdir(exist_ok=True)
        if spec.get('download') and read(p,{}).get('status')!='complete':
            previous=read(p,{})
            if previous.get('status')=='failed':atomic_json(root/'downloads'/f'{key}.previous_failure.json',previous)
            atomic_json(p,dict(status='queued',model=spec['repo'],updated_at=now()))
            downloads[key]=spawn([str(root/'download_model.py'),str(root/'plan.json'),key,str(p)],root/'downloads'/f'{key}.log')
        elif not spec.get('download'):
            atomic_json(p,dict(status='complete',path=spec['path'],local_existing=True,updated_at=now()))
    pending=[]
    for task in plan['tasks']:
        status=read(root/'tasks'/task['key']/'status.json',{}).get('status')
        if status=='complete':states[task['key']]=dict(status='complete',resumed=True)
        elif status in {'blocked_oom','failed'}:
            states[task['key']]=dict(status=status,reason='Preserved failure; inspect before explicit retry')
        else:pending.append(task);states[task['key']]=dict(status='pending')
    try:
        while pending or active or downloads:
            if (root/'STOP').exists():break
            for key,item in list(downloads.items()):
                code=item['process'].poll()
                if code is not None:
                    item['stream'].close();del downloads[key]
                    state=read(root/'downloads'/f'{key}.json',{})
                    if code!=0 and state.get('status')!='failed':atomic_json(root/'downloads'/f'{key}.json',dict(status='failed',returncode=code,updated_at=now()))
            for gpu,item in list(active.items()):
                code=item['process'].poll()
                if code is not None:
                    state=read(root/'tasks'/item['key']/'status.json',{})
                    states[item['key']].update(state,returncode=code)
                    if code!=0 and state.get('status') not in {'blocked_oom','failed','interrupted'}:states[item['key']]['status']='failed'
                    item['stream'].close();del active[gpu]
            free=available_gpus()
            for task in list(pending):
                key=task['key'];spec=plan['models'][task['model']]
                weight_status=read(root/'downloads'/f'{task["model"]}.json',{}).get('status')
                if weight_status=='failed':states[key]=dict(status='blocked_download');pending.remove(task);continue
                if weight_status!='complete':states[key]=dict(status='waiting_weights');continue
                gpu=next((g for g in [1,2,3] if g not in active and free.get(g,0)>=spec['min_free_mib']),None)
                if gpu is None:states[key]=dict(status='waiting_gpu',required_free_mib=spec['min_free_mib']);continue
                folder=root/'tasks'/key;folder.mkdir(parents=True,exist_ok=True)
                item=spawn([str(root/'run_pipeline.py'),'worker','--run-dir',str(root),'--task',key],folder/'worker.log',
                    dict(CUDA_VISIBLE_DEVICES=mapping[gpu],PYTHONHASHSEED='42',
                         PYTHONPATH=spec.get('source_snapshot',str(root/'source_snapshot'))))
                active[gpu]=dict(item,key=key);pending.remove(task)
                states[key]=dict(status='running',gpu=gpu,pid=item['process'].pid,started_at=now())
            counts=dict(Counter(v['status'] for v in states.values()))
            atomic_json(root/'queue.json',dict(updated_at=now(),counts=counts,tasks=states,free_gpu_memory_mib=free))
            summary(root)
            atomic_json(root/'controller.json',dict(status='running',updated_at=now(),counts=counts,
                active={str(g):i['key'] for g,i in active.items()},downloads=list(downloads)))
            if pending or active or downloads:time.sleep(10)
        if not (root/'STOP').exists():
            atomic_json(root/'controller.json',dict(status='complete' if all(s['status']=='complete' for s in states.values()) else 'finished_with_issues',updated_at=now(),counts=dict(Counter(s['status'] for s in states.values()))))
    finally:
        stopped=bool(active or downloads)
        for item in list(active.values())+list(downloads.values()):
            proc=item['process']
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            item['stream'].close()
        if stopped:atomic_json(root/'controller.json',dict(status='stopped',updated_at=now(),counts=dict(Counter(s['status'] for s in states.values()))))
        summary(root)


def launch(root,args):
    from heteg.jobs import gpu_map
    gpu_map([1,2,3]);root.mkdir(parents=True,exist_ok=True);name='heteg_'+root.name
    if subprocess.run(['tmux','has-session','-t',name],capture_output=True).returncode==0:raise RuntimeError('Queue already active')
    if not (root/'plan.json').exists():
        import heteg
        shutil.copy2(args.plan,root/'plan.json')
        shutil.copytree(Path(heteg.__file__).parent,root/'source_snapshot/heteg',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(__file__,root/'run_pipeline.py')
        shutil.copy2(Path(__file__).with_name('llm_pilot.py'),root/'pilot_helpers.py')
        shutil.copy2(Path(__file__).with_name('download_llm_model.py'),root/'download_model.py')
    if (root/'STOP').exists():(root/'STOP').unlink()
    command=shlex.join(['env',f'PYTHONPATH={root}/source_snapshot',sys.executable,'-u',str(root/'run_pipeline.py'),'controller','--run-dir',str(root)])+' >> '+shlex.quote(str(root/'controller.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(Path.cwd()),command],check=True)
    atomic_json(root/'launch.json',dict(tmux_session=name,updated_at=now()))
    print(json.dumps(dict(run_dir=str(root),tmux_session=name),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['launch','status','stop','controller','worker'])
    parser.add_argument('--run-dir',required=True);parser.add_argument('--plan',default='configs/llm_server.json');parser.add_argument('--task')
    args=parser.parse_args();root=Path(args.run_dir).resolve()
    if args.command=='launch':launch(root,args)
    elif args.command=='controller':controller(root)
    elif args.command=='worker':worker(root,args.task)
    elif args.command=='stop':(root/'STOP').touch();print('Stop requested; repeat launch to resume')
    else:
        value={name:read(root/f'{name}.json') for name in ['controller','queue','summary']}
        value['downloads']={key:read(root/'downloads'/f'{key}.json') for key in read(root/'plan.json',{}).get('models',{})}
        value['progress']={str(p.relative_to(root)):read(p) for pattern in ['tasks/*/*/status.json','tasks/*/*/search_seed42/search_state.json','tasks/*/*/search_seed42/trials/*/progress.json','tasks/*/*/sft_seed43/progress.json'] for p in root.glob(pattern)}
        print(json.dumps(value,indent=2))


if __name__=='__main__':main()
