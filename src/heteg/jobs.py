"""Detached tmux controller and durable per-experiment state. No torch imports."""
import csv
import fcntl
import itertools
import json
import os
import re
import shlex
import signal
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from .registry import MODELS,canonical_model,load_plugins
from .search import task_grid
from .utils import atomic_json, now


def gpu_map(gpus):
    if not gpus or len(gpus) != len(set(gpus)) or any(g not in (1, 2, 3) for g in gpus):
        raise ValueError("Server jobs require unique physical GPU IDs chosen from 1,2,3; GPU 0 is reserved")
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    mapping = {int(line.split(",")[0]): line.split(",")[1].strip() for line in output.strip().splitlines()}
    return {g: mapping[g] for g in gpus}


def launch(run_dir, config_path, data_root, phase="all", models=None, datasets=None, gpus=None):
    import yaml
    folder = Path(run_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    settings_path = folder / "settings.json"
    if settings_path.exists():
        settings = json.loads(settings_path.read_text())
        if any(x is not None for x in (models, datasets, gpus)):
            raise ValueError("A resumed run keeps its saved settings; use a new run directory to change the grid")
    else:
        settings = yaml.safe_load(Path(config_path).read_text())
        load_plugins(settings.get('plugins',[]))
        settings["data_root"] = str(Path(data_root or settings.get('data_root','../WebKB_DDInter2_migration')).expanduser().resolve())
        if models is not None:
            settings["models"] = [canonical_model(m) for m in models]
        if datasets is not None:
            settings["datasets"] = datasets
        if gpus is not None:
            settings["gpus"] = gpus
        if settings.get("snapshot_code"):
            snapshot = folder / "source_snapshot"
            shutil.copytree(Path(__file__).resolve().parent, snapshot / "heteg",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            settings["source_snapshot"] = str(snapshot)
        atomic_json(settings_path, settings)
    gpu_map(settings["gpus"])
    if settings.get("trials",1) < 1:
        raise ValueError("trials must be >= 1")
    task_grid(settings)
    if any(dataset in {'WebKB','DDInter2'} for dataset,_,_ in task_grid(settings)) and not Path(settings['data_root']).is_dir():
        raise FileNotFoundError(settings["data_root"])
    name = "heteg_" + re.sub(r"[^a-zA-Z0-9_-]", "_", folder.name)
    exists = subprocess.run(["tmux", "has-session", "-t", name], capture_output=True).returncode == 0
    if exists:
        raise RuntimeError(f"tmux session {name} already exists; query status instead")
    stop = folder / "STOP"
    if stop.exists():
        stop.unlink()
    args = [sys.executable, "-u", "-m", "heteg.jobs", "--run-dir", str(folder), "--phase", phase]
    if settings.get("source_snapshot"):
        paths=settings['source_snapshot']+(os.pathsep+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')
        args = ["env", f"PYTHONPATH={paths}"] + args
    command = shlex.join(args) + " >> " + shlex.quote(str(folder / "controller.log")) + " 2>&1"
    subprocess.run(["tmux", "new-session", "-d", "-s", name, "-c", str(folder), command], check=True)
    atomic_json(folder / "launch.json", dict(tmux_session=name, run_dir=str(folder), launched_at=now(), phase=phase))
    return dict(tmux_session=name, run_dir=str(folder), phase=phase)


def _stop_child(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _run_phase(folder, settings, phase, mapping):
    pending = []
    states = {}
    for dataset, model, seed in task_grid(settings):
        key = f"{dataset}/{model}/seed{seed}"
        task = folder / "tasks" / key
        record = task / f"{phase}_status.json"
        if record.exists() and json.loads(record.read_text()).get("status") == "complete":
            states[key] = dict(status="complete", resumed=True)
            continue
        if phase == "full":
            smoke = task / "smoke_status.json"
            if not smoke.exists() or json.loads(smoke.read_text()).get("status") != "complete":
                states[key] = dict(status="blocked", reason="smoke check has not passed")
                continue
        pending.append((key, dataset, model, seed))
        states[key] = dict(status="pending")
    active = {}
    statefile = folder / f"{phase}_queue.json"
    stop_requested = False
    try:
        while pending or active:
            if (folder / "STOP").exists():
                stop_requested = True
                break
            for gpu in mapping:
                if gpu in active or not pending:
                    continue
                key, dataset, model, seed = pending.pop(0)
                task = folder / "tasks" / key
                task.mkdir(parents=True, exist_ok=True)
                stream = (task / f"{phase}.log").open("a", buffering=1)
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=mapping[gpu], CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1",
                           PYTHONHASHSEED=str(seed), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
                cmd = [sys.executable, "-u", "-m", "heteg.worker", "--run-dir", str(folder), "--phase", phase,
                       "--dataset", dataset, "--model", model, "--seed", str(seed), "--gpu", str(gpu)]
                process = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, start_new_session=True)
                active[gpu] = dict(process=process, stream=stream, key=key, started=time.monotonic(), task=task)
                states[key] = dict(status="running", gpu=gpu, gpu_uuid=mapping[gpu], pid=process.pid, started_at=now())
            for gpu, info in list(active.items()):
                proc, key, task = info["process"], info["key"], info["task"]
                multiplier=1 if phase=='smoke' else settings.get('trials',1)+1
                if phase=='full' and settings.get('search_strategy')=='grid':
                    plan=info['task']/'search_plan.json'
                    multiplier=len(json.loads(plan.read_text())['candidates'])+1 if plan.exists() else 1000000
                timed_out = time.monotonic()-info["started"] > settings.get("timeout_seconds",7200)*multiplier
                if timed_out:
                    _stop_child(proc)
                code = proc.poll()
                if code is not None:
                    states[key].update(status="timeout" if timed_out else "complete" if code == 0 else "paused" if code==75 else "failed",
                                       returncode=code, finished_at=now(), log=str(task / f"{phase}.log"))
                    if code != 0 or timed_out:
                        error_path = task / f"{phase}_error.json"
                        if error_path.exists():
                            states[key]["error"] = json.loads(error_path.read_text())["error"]
                            states[key]["traceback_file"] = str(error_path)
                        atomic_json(task / f"{phase}_status.json", states[key])
                    info["stream"].close()
                    del active[gpu]
            atomic_json(statefile, dict(phase=phase, updated_at=now(), counts=dict(Counter(s["status"] for s in states.values())), tasks=states))
            atomic_json(folder / "controller.json", dict(status="running", phase=phase, pid=os.getpid(), updated_at=now(), active=len(active)))
            time.sleep(1)
    finally:
        for info in active.values():
            _stop_child(info["process"])
            info["stream"].close()
            states[info["key"]].update(status="interrupted", updated_at=now())
        atomic_json(statefile, dict(phase=phase, updated_at=now(), counts=dict(Counter(s["status"] for s in states.values())), tasks=states))
    return stop_requested


def controller(folder, phase):
    folder = Path(folder).resolve()
    lock = (folder / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    settings = json.loads((folder / "settings.json").read_text())
    mapping = gpu_map(settings["gpus"])
    def handle_signal(signum, frame):
        (folder / "STOP").touch()
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    try:
        for current in (["smoke", "full"] if phase == "all" else [phase]):
            if _run_phase(folder, settings, current, mapping):
                atomic_json(folder / "controller.json", dict(status="stopped", phase=current, updated_at=now()))
                return
        report(folder)
        failures = {}
        for current in ("smoke", "full"):
            path = folder / f"{current}_queue.json"
            if path.exists():
                counts = json.loads(path.read_text())["counts"]
                failures[current] = {k: v for k, v in counts.items() if k != "complete"}
        has_paused=any(v.get('paused',0) for v in failures.values())
        status_value='paused' if has_paused else "finished_with_issues" if any(failures.values()) else "complete"
        atomic_json(folder / "controller.json", dict(status=status_value, phase=phase, updated_at=now(), issues=failures))
    except BaseException as exc:
        atomic_json(folder / "controller.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}", updated_at=now()))
        raise


def status(folder):
    folder = Path(folder).resolve()
    output = {"run_dir": str(folder)}
    for name in ("launch", "controller", "smoke_queue", "full_queue"):
        path = folder / f"{name}.json"
        if path.exists():
            value = json.loads(path.read_text())
            if name.endswith("queue"):
                output[name] = dict(counts=value["counts"], updated_at=value["updated_at"],
                                    active={k: v for k, v in value["tasks"].items() if v["status"] == "running"},
                                    issues={k: v for k, v in value["tasks"].items() if v["status"] in {"failed", "blocked", "timeout", "interrupted","paused"}})
                if name == "full_queue":
                    tuning = {}
                    for key in output[name]["active"]:
                        task = folder / "tasks" / key
                        current = task / "full_status.json"
                        trials = list((task / "trials").glob("trial*/result.json"))
                        records = [json.loads(p.read_text()) for p in trials]
                        tuning[key] = dict(completed_trials=len(records),
                            best_validation_accuracy=max((r["val_accuracy"] for r in records), default=None),
                            failed_trials=len(list((task / "trials").glob("trial*/error.json"))),
                            state=json.loads(current.read_text()) if current.exists() else {})
                        search_state=task/'search_state.json'
                        if search_state.exists():tuning[key]['grid']=json.loads(search_state.read_text())
                    output[name]["tuning_progress"] = tuning
            else:
                output[name] = value
    # Progress comes from durable files; never infer liveness from a sandbox PID namespace.
    progress = []
    active_keys = {key for name in ("smoke_queue", "full_queue")
                   for key in output.get(name, {}).get("active", {})}
    for path in folder.glob("tasks/*/*/seed*/**/progress.json"):
        record = json.loads(path.read_text())
        key = "/".join(path.relative_to(folder / "tasks").parts[:3])
        if record["status"] == "running" and key in active_keys:
            progress.append(dict(path=str(path), **record))
    output["last_running_progress"] = progress
    return output


def report(folder):
    folder = Path(folder).resolve()
    settings_file = folder / "settings.json"
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    baseline_root = Path(settings["baseline_run"]) if settings.get("baseline_run") else None
    reference_path = Path(__file__).with_name("paper_table2.json")
    references = json.loads(reference_path.read_text())
    rows = []
    for path in sorted(folder.glob("tasks/*/*/seed*/full/result.json")):
        result = json.loads(path.read_text())
        accuracy = result["test_accuracy"]
        if accuracy is None:continue
        reference = references.get(result['dataset'],{}).get(result['model'])
        gap=accuracy*100-reference if reference is not None else None
        rows.append(dict(dataset=result["dataset"], model=result["model"], seed=result["seed"],
                         test_accuracy_percent=round(accuracy*100, 4), val_accuracy_percent=round(result["val_accuracy"]*100, 4),
                         paper_mean_percent=reference,gap_percentage_points=round(gap,4) if gap is not None else None,
                         needs_investigation=abs(gap)>5 if gap is not None else None,best_epoch=result['best_epoch'],result_file=str(path)))
        if baseline_root is not None:
            previous_path = baseline_root / "tasks" / result["dataset"] / result["model"] / f"seed{result['seed']}" / "full/result.json"
            previous = json.loads(previous_path.read_text())
            rows[-1].update(baseline_test_accuracy_percent=round(previous["test_accuracy"]*100,4),
                            baseline_val_accuracy_percent=round(previous["val_accuracy"]*100,4),
                            test_gain_percentage_points=round((accuracy-previous["test_accuracy"])*100,4),
                            val_gain_percentage_points=round((result["val_accuracy"]-previous["val_accuracy"])*100,4))
    atomic_json(folder / "results.json", rows)
    fields = ["dataset", "model", "seed", "test_accuracy_percent", "val_accuracy_percent", "paper_mean_percent",
              "gap_percentage_points", "needs_investigation", "best_epoch", "result_file"]
    if baseline_root is not None:
        fields += ["baseline_test_accuracy_percent", "baseline_val_accuracy_percent", "test_gain_percentage_points", "val_gain_percentage_points"]
    temp = folder / "results.csv.tmp"
    with temp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, folder / "results.csv")
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--phase", choices=["smoke", "full", "all"], default="all")
    args = parser.parse_args()
    controller(args.run_dir, args.phase)
