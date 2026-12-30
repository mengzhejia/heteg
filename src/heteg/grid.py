"""Exhaustive, resumable grid search. Trials never evaluate the test split."""
import gc
import itertools
import json
import time
from pathlib import Path

from .registry import model_spec,validate_parameters,normalize_model_parameters
from .utils import atomic_json,now,read_config,implementation_hash


def grid_candidates(name,dataset,base,search):
    spec=model_spec(name)
    settings=dict(search)
    if settings.get('strategy','grid')!='grid':raise ValueError('Reader training supports exhaustive grid search; strategy must be grid')
    settings.update(search.get("by_model",{}).get(name,{}))
    settings.update(search.get("by_dataset_model",{}).get(f"{dataset}/{name}",{}))
    space=settings.get("space",spec.search_space)
    if 'space' not in settings and name=='GPR-GNN' and base.get('Init')=='SGC':
        space=dict(space,alpha=[0,1,2])
    branches=settings.get("grids",[{}])
    candidates=[];seen=set();invalid=[]
    def add(point,*,anchor=False):
        point=normalize_model_parameters(name,point)
        merged=base | point
        try:
            validate_parameters(name,merged,searched=point)
        except (ValueError,TypeError) as exc:
            invalid.append(dict(candidate=point,error=str(exc),anchor=anchor))
            return
        identity=json.dumps(merged,sort_keys=True)
        if identity not in seen:
            seen.add(identity);candidates.append(dict(point))
    if settings.get("include_reference",True):
        path=Path(__file__).with_name("reference_candidates.json")
        if path.exists():
            for point in json.loads(path.read_text()).get(f"{dataset}/{name}",[]):
                add(point,anchor=True)
    for point in settings.get("initial_candidates",[]):
        add(point,anchor=True)
    for branch in branches:
        axes=space | branch
        if any(not isinstance(v,list) or not v for v in axes.values()):
            raise ValueError("Grid values must be nonempty lists; put fixed values in model/training config")
        keys=list(axes)
        for values in itertools.product(*(axes[k] for k in keys)):
            add(dict(zip(keys,values)))
    if not candidates:
        raise ValueError(f"No valid candidates remain: {invalid[:3]}")
    return candidates,invalid,settings


def run_grid(model_name,data,config,search,folder,*,resume=False,evaluate_test=True,retry_failed=False):
    import torch
    from .models import load_model
    from .training import SingleRunTrainer
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    candidates,invalid,settings=grid_candidates(model_name,data.name,config,search)
    import inspect,sys
    from .utils import file_hash
    source_files={}
    factory=model_spec(model_name).factory
    sources=[]
    if factory is not None:
        try:path=inspect.getsourcefile(factory)
        except (TypeError,OSError):path=None
        if path:sources.append(Path(path))
    for module in config.get('plugins',[]):
        if str(module).endswith('.py'):sources.append(Path(module).expanduser().resolve())
        elif module in sys.modules and getattr(sys.modules[module],'__file__',None):sources.append(Path(sys.modules[module].__file__))
    for path in sources:
        if path.is_file():source_files[str(path.resolve())]=file_hash(path)
    trial_epochs=settings.get("trial_epochs",300)
    trial_patience=settings.get("patience",config["patience"])
    # Budget fields are deliberately outside the immutable plan, so a paused run
    # can receive additional time/trials without changing its search experiment.
    plan=dict(model=model_name,dataset=data.name,fingerprint=data.fingerprint,split_hash=data.split_hash,
              implementation_hash=implementation_hash(),
              plugin_source_hashes=source_files,
              base_config={k:v for k,v in config.items() if k not in {"search","device","threads"}},
              strategy="grid",trial_epochs=trial_epochs,trial_patience=trial_patience,
              candidates=candidates,invalid_candidates=invalid)
    manifest=folder/'search_plan.json'
    if manifest.exists():
        if not resume:
            raise FileExistsError("Existing grid experiment: use resume=True or a new output directory")
        if json.loads(manifest.read_text())!=plan:
            raise ValueError("Search data/config/space differs from saved plan")
    else:
        atomic_json(manifest,plan)
    started=time.monotonic();new_trials=0;results=[];failed=[];paused=False
    def progress(status):
        value=dict(status=status,updated_at=now(),model=model_name,dataset=data.name,
            output_dir=str(folder.resolve()),
            total_trials=len(candidates),completed_trials=len(results),failed_trials=len(failed),
            pending_trials=len(candidates)-len(results)-len(failed),
            best_validation_accuracy=max((r['val_accuracy'] for r in results),default=None),
            invalid_candidates=len(invalid))
        atomic_json(folder/'search_state.json',value)
        return value
    print(f"Grid search {data.name}/{model_name}: {len(candidates)} candidates, {len(invalid)} invalid combinations excluded",flush=True)
    for i,candidate in enumerate(candidates):
        task=folder/'trials'/f'trial{i:05d}'
        result_path=task/'result.json';error_path=task/'error.json'
        c=config | candidate | dict(epochs=trial_epochs,patience=trial_patience)
        if result_path.exists():
            record=json.loads(result_path.read_text())
            if record['fingerprint']!=data.fingerprint or record['split_hash']!=data.split_hash or record['config']!=c:
                raise ValueError(f"Cached trial mismatch: {task}")
            results.append(dict(index=i,candidate=candidate,val_accuracy=record['val_accuracy'],val_loss=record['val_loss']))
            continue
        if error_path.exists() and not retry_failed:
            failed.append(i);continue
        if ((settings.get('max_new_trials') is not None and new_trials>=settings['max_new_trials']) or
            (settings.get('max_seconds') is not None and time.monotonic()-started>=settings['max_seconds'])):
            paused=True
            # Count all durable later results, e.g. a retry of an earlier failure.
            for j in range(i,len(candidates)):
                saved=folder/'trials'/f'trial{j:05d}'/'result.json'
                if saved.exists():
                    r=json.loads(saved.read_text());results.append(dict(index=j,candidate=candidates[j],val_accuracy=r['val_accuracy'],val_loss=r['val_loss']))
            break
        progress('searching');new_trials+=1
        model=runner=None
        try:
            model=load_model(model_name,data,config=c)
            runner=SingleRunTrainer(model,data,config=c,output_dir=task)
            record=runner.fit(resume=resume,evaluate_test=False)
            results.append(dict(index=i,candidate=candidate,val_accuracy=record['val_accuracy'],val_loss=record['val_loss']))
            if error_path.exists():
                error_path.rename(task/f'error.recovered.{time.time_ns()}.json')
        except Exception as exc:
            import traceback
            atomic_json(error_path,dict(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(),updated_at=now()))
            failed.append(i)
        finally:
            del model,runner
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        progress('searching')
    if paused:
        return progress('paused'),None
    if not results:
        progress('failed');raise RuntimeError('All grid candidates failed; inspect trials/*/error.json')
    selected=max(results,key=lambda r:(r['val_accuracy'],-r['val_loss']))
    atomic_json(folder/'selection.json',dict(criterion='validation accuracy; validation loss breaks ties',
        selected=selected,trials=results,failed_trials=failed))
    final_config=config | selected['candidate']
    final_dir=folder/'full'
    atomic_json(folder/'best_config.json',dict(model=model_name,dataset=data.name,config=final_config,
        selected_trial=selected['index'],validation_accuracy=selected['val_accuracy'],source='validation-only grid selection'))
    progress('training')
    model=load_model(model_name,data,config=final_config)
    runner=SingleRunTrainer(model,data,config=final_config,output_dir=final_dir)
    result_path=final_dir/'result.json'
    if resume and result_path.exists():
        result=json.loads(result_path.read_text())
        checkpoint=torch.load(final_dir/'best.pt',map_location=runner.device,weights_only=False)
        if checkpoint['identity']!=runner.identity:
            raise ValueError('Saved final checkpoint identity does not match this experiment')
        runner.model.load_state_dict(checkpoint['model']);runner.best_epoch=checkpoint['epoch']
    else:
        result=runner.fit(resume=resume,evaluate_test=evaluate_test)
    result.update(search=dict(strategy='grid',total_trials=len(candidates),successful_trials=len(results),failed_trials=failed),
                  output_dir=str(folder.resolve()))
    atomic_json(folder/'result.json',result)
    progress('complete')
    return result,runner
