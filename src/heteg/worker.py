"""One model/dataset pipeline; launched with exactly one visible physical GPU."""
import argparse
import itertools
import gc
import json
import traceback
import time
from pathlib import Path

from .utils import atomic_json, now, read_config
from .search import search_candidates
from .registry import load_plugins


def run(args):
    import numpy as np
    import torch
    from .data import load_dataset
    from .models import load_model
    from .training import SingleRunTrainer as Trainer
    run_dir = Path(args.run_dir).resolve()
    task_dir = run_dir / "tasks" / args.dataset / args.model / f"seed{args.seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads((run_dir / "settings.json").read_text())
    load_plugins(settings.get('plugins',[]))
    torch.set_num_threads(settings.get("threads", 4))
    if not torch.cuda.is_available():
        raise RuntimeError("GPU worker cannot access CUDA; refusing silent CPU fallback")
    atomic_json(task_dir / f"{args.phase}_status.json", dict(status="loading", updated_at=now(), gpu=args.gpu))
    data = load_dataset(args.dataset, root=settings["data_root"], seed=args.seed,
                        split_dir=run_dir / "splits")
    if settings.get("baseline_run"):
        baseline = Path(settings["baseline_run"]) / "tasks" / args.dataset / args.model / f"seed{args.seed}" / "full/data.json"
        old_data = json.loads(baseline.read_text())
        if old_data["fingerprint"] != data.fingerprint or old_data["split_hash"] != data.split_hash:
            raise ValueError("Expanded search must use the same data and split as the baseline run")
    config = read_config(seed=args.seed, device="cuda:0", threads=settings.get("threads", 4),
                         cache_dir=str(run_dir / "cache"), timeout_seconds=settings.get("timeout_seconds", 7200))
    config.update(settings.get("model_defaults", {}).get(args.model, {}))
    config.update(settings.get("training_defaults", {}))
    config.update(settings.get("task_defaults", {}).get(f"{args.dataset}/{args.model}", {}))
    if args.phase == "smoke":
        config.update(hidden_channels=32, num_layers=2, epochs=settings["smoke_epochs"], patience=2)
        model = load_model(args.model, data, config=config)
        trainer = Trainer(model, data, config=config, output_dir=task_dir / "smoke")
        result = trainer.fit(resume=True, evaluate_test=False)
        atomic_json(task_dir / "smoke_status.json", dict(status="complete", updated_at=now(), result=result))
        return
    if settings.get("mode") == "fixed":
        config.update(epochs=settings["epochs"], patience=settings["patience"])
        model = load_model(args.model, data, config=config)
        trainer = Trainer(model, data, config=config, output_dir=task_dir / "full")
        result = trainer.fit(resume=True, evaluate_test=True)
        atomic_json(task_dir / "full_status.json", dict(status="complete", updated_at=now(), result=result, failed_trials=0))
        return
    if settings.get('search_strategy')=='grid':
        from .training import Trainer as SearchTrainer
        config.update(epochs=settings['epochs'],patience=settings['patience'],plugins=settings.get('plugins',[]))
        search_trainer=SearchTrainer(args.model,data,config=config,search_config=settings.get('search',{}),output_dir=task_dir)
        result=search_trainer.fit(resume=True)
        atomic_json(task_dir/'full_status.json',dict(status=result['status'],updated_at=now(),result=result))
        if result['status']=='paused':raise SystemExit(75)
        return
    candidates = search_candidates(settings, args.dataset, args.model, args.seed, config, task_dir)
    trials = []
    for i, candidate in enumerate(candidates):
        trial_dir = task_dir / "trials" / f"trial{i:02d}"
        path = trial_dir / "result.json"
        trial_config = config | candidate | dict(epochs=settings["trial_epochs"], patience=settings["trial_patience"])
        atomic_json(task_dir / "full_status.json", dict(status="tuning", trial=i, trials=len(candidates), updated_at=now()))
        try:
            if path.exists():
                result = json.loads(path.read_text())
                if result["config"] != trial_config or result["fingerprint"] != data.fingerprint:
                    raise ValueError("Saved trial data/config mismatch")
            else:
                model = load_model(args.model, data, config=trial_config)
                trainer = Trainer(model, data, config=trial_config, output_dir=trial_dir)
                result = trainer.fit(resume=True, evaluate_test=False)
            trials.append(dict(index=i, candidate=candidate, val_accuracy=result["val_accuracy"], val_loss=result["val_loss"]))
        except Exception as exc:
            atomic_json(trial_dir / "error.json", dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(), updated_at=now()))
            print(traceback.format_exc(), flush=True)
        finally:
            if "trainer" in locals():
                del trainer
            if "model" in locals():
                del model
            gc.collect()
            torch.cuda.empty_cache()
    if not trials:
        raise RuntimeError("All validation-only trials failed; inspect trials/*/error.json")
    selected = max(trials, key=lambda t: (t["val_accuracy"], -t["val_loss"]))
    atomic_json(task_dir / "selection.json", dict(criterion="validation accuracy; validation loss breaks ties", trials=trials, selected=selected,
                    planned_trials=len(candidates), failed_trials=len(candidates)-len(trials)))
    full_config = config | selected["candidate"] | dict(epochs=settings["epochs"], patience=settings["patience"])
    atomic_json(task_dir / "full_status.json", dict(status="training", updated_at=now(), selected_trial=selected["index"]))
    final_dir = task_dir / "full"
    if (final_dir / "result.json").exists():
        result = json.loads((final_dir / "result.json").read_text())
    else:
        model = load_model(args.model, data, config=full_config)
        trainer = Trainer(model, data, config=full_config, output_dir=final_dir)
        result = trainer.fit(resume=True, evaluate_test=True)
    atomic_json(task_dir / "full_status.json", dict(status="complete", updated_at=now(), result=result,
                                                   failed_trials=len(candidates)-len(trials)))


def main():
    p = argparse.ArgumentParser()
    for field in ("run-dir", "dataset", "model", "phase", "gpu"):
        p.add_argument(f"--{field}", required=True)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    folder = Path(args.run_dir) / "tasks" / args.dataset / args.model / f"seed{args.seed}"
    previous_error = folder / f"{args.phase}_error.json"
    if previous_error.exists():
        archive = folder / "previous_errors"
        archive.mkdir(parents=True, exist_ok=True)
        previous_error.rename(archive / f"{args.phase}_{time.time_ns()}.json")
    try:
        run(args)
    except Exception as exc:
        atomic_json(folder / f"{args.phase}_error.json", dict(error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(), updated_at=now()))
        raise


if __name__ == "__main__":
    main()
