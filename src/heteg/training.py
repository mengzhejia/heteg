import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .utils import atomic_json, now, read_config, seed_everything, implementation_hash


def _save(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


class SingleRunTrainer:
    def __init__(self, model, data, *, output_dir=None, config=None, **overrides):
        config_values = model.heteg_config.copy()
        if config is not None:
            if isinstance(config, dict):
                config_values.update(config)
            else:
                import yaml
                config_values.update(yaml.safe_load(Path(config).read_text()) or {})
        config_values.update(overrides)
        from .registry import normalize_model_parameters
        self.config=read_config(**normalize_model_parameters(model.model_name,config_values))
        if model.graph_fingerprint != data.fingerprint or model.split_hash != data.split_hash:
            raise ValueError("Model and data belong to different graphs or splits")
        if self.config["seed"] != data.split_seed:
            raise ValueError("Training seed must match the dataset split seed")
        for key in ("hidden_channels", "num_layers", "dropout", "heads", "use_edge_attr"):
            if self.config[key] != model.heteg_config[key]:
                raise ValueError(f"Pass architecture option {key} to load_model(), before creating Trainer")
        torch.set_num_threads(self.config["threads"])
        seed_everything(self.config["seed"])
        device = self.config["device"]
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.amp_enabled=bool(self.config.get('mixed_precision',False))
        if self.amp_enabled and self.device.type!='cuda':
            raise ValueError('mixed_precision requires CUDA')
        self.amp_dtype=getattr(torch,self.config.get('amp_dtype','bfloat16'))
        if self.amp_dtype not in {torch.float16,torch.bfloat16}:raise ValueError('amp_dtype must be float16 or bfloat16')
        self.scaler=torch.amp.GradScaler('cuda',enabled=self.amp_enabled and self.amp_dtype==torch.float16)
        self.model = model.to(self.device)
        self.data = data.clone().to(self.device)
        self.output_dir = Path(output_dir or f"runs/api/{data.name}/{model.model_name}/seed{data.split_seed}").resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_epoch = 0
        self.best_score = (-1.0, float("-inf"))
        groups = self.model.optimizer_groups(self.config) if hasattr(self.model, "optimizer_groups") else self.model.parameters()
        self.optimizer = torch.optim.Adam(groups, lr=self.config["lr"], weight_decay=self.config["weight_decay"])
        self.base_lrs = [g["lr"] for g in self.optimizer.param_groups]
        self.identity = dict(dataset=data.name, model=model.model_name, fingerprint=data.fingerprint,
                             split_hash=data.split_hash, config={k: v for k, v in self.config.items()
                             if k not in {"device", "epochs", "patience", "threads"}})
        if self.config["epochs"] < 1 or self.config["patience"] < 1:
            raise ValueError("epochs and patience must be positive")
        if self.config["warmup_epochs"] < 0 or self.config["eval_period"] < 1:
            raise ValueError("warmup_epochs >= 0 and eval_period >= 1 required")
        self.history = self.output_dir / "history.jsonl"

    def _progress(self, **fields):
        atomic_json(self.output_dir / "progress.json", dict(updated_at=now(), pid=os.getpid(),
                    model=self.model.model_name, dataset=self.data.name, device=str(self.device),
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), **fields))

    @torch.no_grad()
    def _validation(self):
        self.model.eval()
        logits = self.model(self.data)
        mask = self.data.val_mask
        loss = F.cross_entropy(logits[mask], self.data.y[mask]).item()
        if not np.isfinite(loss) or not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits or loss")
        acc = (logits[mask].argmax(-1) == self.data.y[mask]).float().mean().item()
        return acc, loss

    def fit(self, *, resume=False, evaluate_test=True):
        start = time.monotonic()
        epoch_start, stale = 1, 0
        latest = self.output_dir / "latest.pt"
        if resume and latest.exists():
            checkpoint = torch.load(latest, map_location=self.device, weights_only=False)
            if checkpoint["identity"] != self.identity:
                raise ValueError("Checkpoint data/split/config mismatch; use a new output directory")
            self.model.load_state_dict(checkpoint["model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if 'scaler' in checkpoint:self.scaler.load_state_dict(checkpoint['scaler'])
            self.best_score = tuple(checkpoint["best_score"])
            self.best_epoch, stale = checkpoint["best_epoch"], checkpoint["stale"]
            epoch_start = checkpoint["epoch"] + 1
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
            if self.device.type == "cuda":
                torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng"]])
            # Discard metrics after the last durable training checkpoint.
            if self.history.exists():
                records = [json.loads(line) for line in self.history.read_text().splitlines()]
                self.history.write_text("".join(json.dumps(r)+"\n" for r in records if r["epoch"] < epoch_start))
        elif resume and self.history.exists():
            # An interrupted run before epoch ten has no durable latest.pt yet.
            # Keep its log, then restart from the reproducibly initialized model.
            self.history.rename(self.output_dir / f"history.interrupted.{time.time_ns()}.jsonl")
        elif self.history.exists():
            raise FileExistsError(f"Existing training history at {self.output_dir}; pass resume=True or use a new directory")
        import torch_geometric
        env = dict(python=platform.python_version(), torch=torch.__version__, pyg=torch_geometric.__version__,
                   cuda=torch.version.cuda, device=str(self.device), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                   cuda_sparse_reductions_may_be_nondeterministic=True)
        env["implementation_hash"] = implementation_hash()
        atomic_json(self.output_dir / "config.json", self.config)
        atomic_json(self.output_dir / "environment.json", env)
        atomic_json(self.output_dir/'model_parameters.json',getattr(self.model,'parameter_usage',{}))
        atomic_json(self.output_dir / "data.json", dict(fingerprint=self.data.fingerprint, split_hash=self.data.split_hash,
                    input_hashes=self.data.input_hashes, classes=self.data.class_names,
                    indices={s: getattr(self.data, f"{s}_mask").nonzero().flatten().cpu().tolist() for s in ("train", "val", "test")}))
        epoch = epoch_start - 1
        self._progress(status="running", epoch=epoch, best_epoch=self.best_epoch)
        try:
            for epoch in range(epoch_start, self.config["epochs"]+1):
                if time.monotonic() - start > self.config.get("timeout_seconds", 7200):
                    raise TimeoutError("Training exceeded its configured wall-clock budget")
                self.model.train()
                warmup = self.config["warmup_epochs"]
                multiplier = min(1.0, epoch/warmup) if warmup else 1.0
                for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                    group["lr"] = base_lr * multiplier
                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type,dtype=self.amp_dtype,enabled=self.amp_enabled):
                    logits = self.model(self.data)
                    mask = self.data.train_mask
                    loss = F.cross_entropy(logits[mask], self.data.y[mask])
                    auxiliary = getattr(self.model, "extra_loss", None)
                    if auxiliary is not None:
                        loss = loss + auxiliary
                    channels = getattr(self.model, "channel_logits", None)
                    if channels is not None:
                        loss = loss + self.model.loss_weight * F.cross_entropy(channels[mask], self.data.y[mask])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                self.scaler.scale(loss).backward()
                if not self.scaler.is_enabled() and any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                    raise FloatingPointError("Non-finite gradients")
                self.scaler.step(self.optimizer)
                self.scaler.update()
                validate = epoch % self.config["eval_period"] == 0 or epoch == self.config["epochs"]
                val_acc = val_loss = None
                if validate:
                    val_acc, val_loss = self._validation()
                    score = (val_acc, -val_loss)
                    if score > self.best_score:
                        self.best_score, self.best_epoch = score, epoch
                        _save(self.output_dir / "best.pt", dict(identity=self.identity, model=self.model.state_dict(), epoch=epoch,
                                                               val_accuracy=val_acc, val_loss=val_loss))
                stale = epoch - self.best_epoch if self.best_epoch else 0
                stop = validate and stale >= self.config["patience"]
                elapsed = time.monotonic() - start
                row = dict(epoch=epoch, train_loss=loss.item(), val_accuracy=val_acc, val_loss=val_loss,
                           best_epoch=self.best_epoch, elapsed_seconds=elapsed,
                           validation_performed=validate, lr=self.optimizer.param_groups[0]["lr"])
                with self.history.open("a", buffering=1) as f:
                    f.write(json.dumps(row, allow_nan=False)+"\n")
                self._progress(status="running", **row)
                # A durable checkpoint every ten epochs, and on early-stop/final epoch.
                if epoch % 10 == 0 or epoch == self.config["epochs"] or stop:
                    _save(latest, dict(identity=self.identity, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                          epoch=epoch,best_epoch=self.best_epoch,best_score=self.best_score,stale=stale,scaler=self.scaler.state_dict(),
                          python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else []))
                if epoch == 1 or epoch % 25 == 0:
                    value = f"{100*val_acc:.2f}%" if val_acc is not None else "not scheduled"
                    print(f"{self.data.name}/{self.model.model_name} epoch={epoch} loss={loss.item():.4f} val={value} best={self.best_epoch}", flush=True)
                if stop:
                    break
            best = torch.load(self.output_dir / "best.pt", map_location=self.device, weights_only=False)
            self.model.load_state_dict(best["model"])
            self.best_epoch = best["epoch"]
            result = dict(status="complete", dataset=self.data.name, model=self.model.model_name, seed=self.data.split_seed,
                          best_epoch=self.best_epoch, epochs_run=epoch, val_accuracy=best["val_accuracy"], val_loss=best["val_loss"],
                          test_accuracy=None, duration_seconds=time.monotonic()-start, fingerprint=self.data.fingerprint,
                          split_hash=self.data.split_hash, config=self.config, environment=env, finished_at=now())
            if evaluate_test:
                result["test_accuracy"] = self.evaluate()["accuracy"]
            atomic_json(self.output_dir / "result.json", result)
            self._progress(status="complete", epoch=epoch, best_epoch=self.best_epoch,
                           val_accuracy=result["val_accuracy"], test_accuracy=result["test_accuracy"])
            return result
        except BaseException as exc:
            self._progress(status="failed", epoch=epoch, best_epoch=self.best_epoch,
                           error=f"{type(exc).__name__}: {exc}")
            raise

    @torch.no_grad()
    def evaluate(self, split="test"):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        self.model.eval()
        logits = self.model(self.data)
        mask = getattr(self.data, f"{split}_mask")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        predictions = logits[mask].argmax(-1)
        target = self.data.y[mask]
        return dict(split=split, accuracy=(predictions == target).float().mean().item(),
                    num_nodes=int(mask.sum()), best_epoch=self.best_epoch)


def _mapping(config):
    from .utils import config_values
    return config_values(config)


class Trainer:
    """Reader API: exhaustive config-driven tuning by default, explicit reuse."""
    def __init__(self,model,data,*,output_dir=None,config=None,search_config=None,**overrides):
        from .registry import canonical_model,model_spec,load_plugins
        explicit=_mapping(config) | overrides
        load_plugins(explicit.get('plugins',[]))
        self.model_name=canonical_model(model if isinstance(model,str) else model.model_name)
        from .registry import normalize_model_parameters
        explicit=normalize_model_parameters(self.model_name,explicit)
        if not hasattr(data,'fingerprint') or not hasattr(data,'split_hash'):
            from .data import prepare_data
            data=prepare_data(data,seed=explicit.get('seed',42))
        self.data=data
        spec=model_spec(self.model_name)
        base=read_config(**spec.defaults) if isinstance(model,str) else dict(model.heteg_config)
        installed_defaults=_mapping(Path(__file__).with_name('default_grid.yaml'))
        base.update({k:v for k,v in installed_defaults.items() if k!='search'})
        if not isinstance(model,str):
            from .registry import TRAINING_PARAMETERS
            base.update({k:v for k,v in getattr(model,'requested_parameters',{}).items() if k in TRAINING_PARAMETERS})
        self.config=base | explicit
        self._explicit=explicit
        if 'seed' not in explicit:self.config['seed']=data.split_seed
        self.search_config=_mapping(search_config).get('search',_mapping(search_config)) if search_config is not None else self.config.get('search',installed_defaults['search'])
        self._requested_dir=Path(output_dir).expanduser().resolve() if output_dir is not None else None
        self.output_dir=self._requested_dir
        self.model=None if isinstance(model,str) else model
        self._runner=None

    def fit(self,*,resume=False,tune=None,reuse_config=None,evaluate_test=True,retry_failed=False):
        from .models import load_model
        from .grid import run_grid
        original=self.output_dir
        config={k:v for k,v in self.config.items() if k!='search'}
        if reuse_config not in (None,False):
            source=(original/'best_config.json') if reuse_config is True and original is not None else reuse_config
            value=json.loads(Path(source).read_text()) if not isinstance(source,dict) else source
            if value.get('model',self.model_name)!=self.model_name:
                raise ValueError('Reusable configuration belongs to a different model')
            config.update(value.get('config',value))
            config.update({k:v for k,v in self._explicit.items() if k!='search'})
            # Data always supplies dimensions and masks; seed must match this data.
            config['seed']=self.data.split_seed
            tune=False
        if tune is None:tune=self.search_config.get('enabled',True)
        if resume:
            if self.output_dir is None or not self.output_dir.exists():
                raise FileNotFoundError('resume=True requires an existing output_dir')
            folder=self.output_dir
        else:
            stamp=time.strftime('%Y%m%d_%H%M%S')+f'_{time.time_ns()%1000000000:09d}'
            folder=self._requested_dir or Path('runs/api')/self.data.name/self.model_name/stamp
            if folder.exists() and any(folder.iterdir()):folder=folder/f'run_{stamp}'
        self.output_dir=folder.resolve()
        self.output_dir.mkdir(parents=True,exist_ok=True)
        if tune:
            result,self._runner=run_grid(self.model_name,self.data,config,self.search_config,self.output_dir,
                resume=resume,evaluate_test=evaluate_test,retry_failed=retry_failed)
        else:
            model=load_model(self.model_name,self.data,config=config)
            self._runner=SingleRunTrainer(model,self.data,config=config,output_dir=self.output_dir)
            result=self._runner.fit(resume=resume,evaluate_test=evaluate_test)
            result['output_dir']=str(self.output_dir)
        if self._runner is not None:self.model=self._runner.model
        self.result=result
        return result

    def evaluate(self,split='test'):
        if self._runner is None:
            raise RuntimeError('Complete training before evaluation; a paused search has no final model')
        return self._runner.evaluate(split)

    def plan(self):
        from .grid import grid_candidates
        base={k:v for k,v in self.config.items() if k!='search'}
        candidates,invalid,_=grid_candidates(self.model_name,self.data.name,base,self.search_config)
        return dict(strategy='grid',model=self.model_name,dataset=self.data.name,
                    total_trials=len(candidates),invalid_candidates=invalid,candidates=candidates)

    def export_config(self,path=None):
        if not hasattr(self,'result') or self.result.get('status')!='complete':
            raise RuntimeError('Complete training before exporting a reusable config')
        destination=Path(path) if path else self.output_dir/'best_config.json'
        if not destination.exists() or path is not None:
            atomic_json(destination,dict(model=self.model_name,dataset=self.data.name,config=self._runner.config))
        return destination
