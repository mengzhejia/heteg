"""Detached Qwen/WebKB pilot manager. Standard LoRA; no silent quantization.

launch/status/stop are user commands. controller/worker are internal commands.
Every run stores immutable settings and a source snapshot. One GPU per worker.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time

from heteg.utils import atomic_json,now


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def worker(root,phase):
    import heteg
    settings=read(root/'settings.json');config=dict(settings['config'])
    config['device']='cuda:0'
    status=root/f'{phase}_status.json'
    atomic_json(status,dict(status='running',phase=phase,updated_at=now()))
    def interrupted(signum,frame):raise KeyboardInterrupt('Stop requested; saved checkpoints/predictions can resume')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        if phase=='baseline':
            results=[]
            for seed in [42,43]:
                data=heteg.load_text_dataset('WebKB',root=settings['data_root'],seed=seed)
                runner=heteg.LLMTrainer(settings['model'],data,config=config|dict(seed=seed),output_dir=root/f'baseline_seed{seed}')
                validation=runner.evaluate('val');test=runner.evaluate('test');runner.release()
                results.append(dict(seed=seed,validation=validation,test=test))
                atomic_json(root/'baseline_results.json',results)
        elif phase=='search':
            data=heteg.load_text_dataset('WebKB',root=settings['data_root'],seed=42)
            runner=heteg.LLMTrainer(settings['model'],data,config=config|dict(seed=42),output_dir=root/'search_seed42')
            runner.fit(resume=True)
        elif phase=='seed43':
            config=read(root/'search_seed42/best_config.json')|dict(seed=43,device='cuda:0')
            data=heteg.load_text_dataset('WebKB',root=settings['data_root'],seed=43)
            runner=heteg.LLMTrainer(settings['model'],data,config=config,output_dir=root/'sft_seed43')
            runner.fit(tune=False,resume=True)
        atomic_json(status,dict(status='complete',phase=phase,updated_at=now()))
    except BaseException as exc:
        import traceback
        atomic_json(status,dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',phase=phase,
            error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),updated_at=now()))
        raise


def summary(root):
    baseline=read(root/'baseline_results.json',[])
    fine=[]
    for seed,file in [(42,'search_seed42/result.json'),(43,'sft_seed43/result.json')]:
        value=read(root/file)
        if value:fine.append(dict(seed=seed,test=value['test'],validation=value['validation'],
            best_epoch=value['best_epoch'],peak_memory_gib=value['peak_memory_bytes']/1024**3,adapter=value['adapter']))
    def aggregate(values):
        if not values:return None
        accuracy=[100*x['test']['accuracy'] for x in values]
        return dict(completed_seeds=len(values),mean_test_percent=statistics.mean(accuracy),
            std_test_percent=statistics.pstdev(accuracy),
            mean_invalid_output_percent=statistics.mean(100*x['test']['invalid_output_rate'] for x in values))
    value=dict(updated_at=now(),baseline=baseline,sft=fine,baseline_summary=aggregate(baseline),sft_summary=aggregate(fine),
        comparison='Same node texts, split seeds and fixed prompt. Hyperparameters selected on seed42 validation only.')
    atomic_json(root/'summary.json',value)
    return value


def controller(root):
    from heteg.jobs import gpu_map
    settings=read(root/'settings.json');mapping=gpu_map([1,2,3])
    lock=(root/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={};finished={}
    def launch_phase(phase,gpu):
        if read(root/f'{phase}_status.json',{}).get('status')=='complete':finished[phase]='complete';return
        log=(root/f'{phase}.log').open('a',buffering=1)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=mapping[gpu],PYTHONUNBUFFERED='1',
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONHASHSEED='42',
            PYTHONPATH=str(root/'source_snapshot'))
        command=[sys.executable,'-u',str(root/'run_pipeline.py'),'worker','--run-dir',str(root),'--phase',phase]
        proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        active[phase]=dict(process=proc,stream=log,gpu=gpu)
    def stop_signal(signum,frame):(root/'STOP').touch()
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    try:
        launch_phase('baseline',1);launch_phase('search',2)
        while active or 'seed43' not in finished:
            if (root/'STOP').exists():
                atomic_json(root/'controller.json',dict(status='stopping',updated_at=now()))
                break
            for phase,info in list(active.items()):
                code=info['process'].poll()
                if code is not None:
                    state=read(root/f'{phase}_status.json',{})
                    finished[phase]='complete' if code==0 and state.get('status')=='complete' else 'failed'
                    info['stream'].close();del active[phase]
            if finished.get('search')=='complete' and 'seed43' not in active and 'seed43' not in finished:
                launch_phase('seed43',3)
            if finished.get('search')=='failed':finished['seed43']='blocked'
            summary(root)
            status='running' if active else ('complete' if all(finished.get(p)=='complete' for p in ['baseline','search','seed43']) else 'finished_with_issues')
            atomic_json(root/'controller.json',dict(status=status,updated_at=now(),finished=finished,
                active={p:dict(pid=x['process'].pid,gpu=x['gpu']) for p,x in active.items()}))
            if not active:break
            time.sleep(5)
    finally:
        stopped=bool(active)
        for phase,info in active.items():
            proc=info['process']
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            info['stream'].close()
        if stopped:atomic_json(root/'controller.json',dict(status='stopped',updated_at=now(),finished=finished))
        summary(root)


def launch(root,args):
    import yaml
    from heteg.jobs import gpu_map
    gpu_map([1,2,3])
    root.mkdir(parents=True,exist_ok=True)
    name='heteg_'+root.name
    if subprocess.run(['tmux','has-session','-t',name],capture_output=True).returncode==0:
        raise RuntimeError('Pilot already running; use status')
    if not (root/'settings.json').exists():
        config=yaml.safe_load(Path(args.config).read_text())
        if config.get('limits'):raise ValueError('Production pilot must use full splits')
        model=Path(args.model).resolve()
        if not (model/'model.safetensors').exists():raise FileNotFoundError('Finish model download first')
        settings=dict(model=str(model),data_root=str(Path(args.data_root).resolve()),config=config,
            gpus=[1,2,3],seeds=[42,43],created_at=now(),ordinary_lora=True)
        atomic_json(root/'settings.json',settings)
        import heteg
        shutil.copytree(Path(heteg.__file__).parent,root/'source_snapshot/heteg',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(__file__,root/'run_pipeline.py')
        shutil.copy2(args.config,root/'config.yaml')
    if (root/'STOP').exists():(root/'STOP').unlink()
    command=shlex.join(['env',f'PYTHONPATH={root}/source_snapshot',sys.executable,'-u',str(root/'run_pipeline.py'),
        'controller','--run-dir',str(root)])+' >> '+shlex.quote(str(root/'controller.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(Path.cwd()),command],check=True)
    atomic_json(root/'launch.json',dict(tmux_session=name,updated_at=now()))
    print(json.dumps(dict(run_dir=str(root),tmux_session=name),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['launch','status','stop','controller','worker'])
    p.add_argument('--run-dir',required=True);p.add_argument('--phase',choices=['baseline','search','seed43'])
    p.add_argument('--config',default='configs/llm_grid.yaml');p.add_argument('--model',default='models/Qwen2.5-0.5B-Instruct')
    p.add_argument('--data-root',default='data');args=p.parse_args();root=Path(args.run_dir).resolve()
    if args.command=='launch':launch(root,args)
    elif args.command=='stop':(root/'STOP').touch();print('Stop requested; completed checkpoints and predictions are retained.')
    elif args.command=='status':
        value={k:read(root/f'{k}.json') for k in ['controller','baseline_status','search_status','seed43_status','summary']}
        value['search_state']=read(root/'search_seed42/search_state.json')
        value['trial_progress']={str(p.parent.relative_to(root)):read(p) for p in sorted((root/'search_seed42/trials').glob('*/progress.json'))}
        value['trial_inference']={str(p.parent.relative_to(root)):read(p) for p in sorted((root/'search_seed42/trials').glob('*/inference_progress.json'))}
        value['baseline_progress']={str(p.parent.relative_to(root)):read(p) for p in sorted(root.glob('baseline_seed*/inference_progress.json'))}
        for key,path in [('sft_seed43','sft_seed43/progress.json')]:value[key]=read(root/path)
        print(json.dumps(value,indent=2))
    elif args.command=='controller':controller(root)
    else:worker(root,args.phase)


if __name__=='__main__':main()
