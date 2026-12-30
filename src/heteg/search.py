"""Bounded, deterministic validation-only search plans and explicit task grids."""
import hashlib
import itertools
import json
import random
from pathlib import Path

from .registry import MODELS,MODEL_SPECS,canonical_model,canonical_dataset,load_plugins
from .utils import atomic_json


def task_grid(settings):
    load_plugins(settings.get('plugins',[]))
    if "tasks" in settings:
        pairs = [(t["dataset"], canonical_model(t["model"])) for t in settings["tasks"]]
    else:
        models = list(MODEL_SPECS) if settings["models"] == "all" else settings["models"]
        pairs = list(itertools.product(settings["datasets"], models))
    pairs=[(canonical_dataset(dataset),canonical_model(model)) for dataset,model in pairs]
    result = [(dataset, model, seed) for (dataset, model), seed in itertools.product(pairs, settings["seeds"])]
    if not result or len(result) != len(set(result)):
        raise ValueError("The experiment grid must be nonempty and contain no duplicate tasks")
    return result


def expanded_candidates(settings, dataset, model, seed, defaults):
    space = settings.get("search_space_by_model", {}).get(model, settings["search_space"])
    if not space or any(not isinstance(values, list) or not values for values in space.values()):
        raise ValueError("Each search parameter needs a nonempty list of choices")
    keys = list(space)
    if any(key not in defaults for key in keys):
        raise ValueError("Define a model default for every searched parameter")
    budget = int(settings["trials"])
    candidates, seen = [], set()

    def add(values):
        candidate = {key: values.get(key, defaults[key]) for key in keys}
        for key, value in candidate.items():
            if value not in space[key]:
                raise ValueError(f"Candidate {key}={value!r} lies outside its declared search space")
        identity = json.dumps(candidate, sort_keys=True)
        if identity not in seen and len(candidates) < budget:
            candidates.append(candidate)
            seen.add(identity)

    # Both anchors are defined without inspecting prior test accuracy.
    add(defaults)
    baseline = settings.get("baseline_run")
    if baseline:
        path = Path(baseline) / "tasks" / dataset / model / f"seed{seed}" / "selection.json"
        previous = json.loads(path.read_text())
        add(previous["selected"]["candidate"])
    for values in settings.get("initial_candidates", {}).get(model, []):
        add(values)
    rng_seed = int.from_bytes(hashlib.sha256(f"{settings.get('search_seed', seed)}:{dataset}:{model}".encode()).digest()[:8])
    rng = random.Random(rng_seed)
    total = 1
    for choices in space.values():
        total *= len(choices)
    wanted = min(budget, total)
    # Balanced batches cover small discrete parameter ranges while avoiding a
    # potentially huge materialized Cartesian product. The complete plan is saved.
    for _ in range(100):
        remaining = wanted - len(candidates)
        if remaining <= 0:
            break
        columns = {}
        for key, values in space.items():
            column = (values * ((remaining + len(values)-1)//len(values)))[:remaining]
            rng.shuffle(column)
            columns[key] = column
        for i in range(remaining):
            add({key: columns[key][i] for key in keys})
    if len(candidates) < wanted:
        for values in itertools.product(*space.values()):
            add(dict(zip(keys, values)))
            if len(candidates) >= wanted:
                break
    return candidates


def search_candidates(settings, dataset, model, seed, defaults, task_dir):
    path = Path(task_dir) / "search_plan.json"
    if settings.get("search_strategy") == "expanded_random_v1":
        candidates = expanded_candidates(settings, dataset, model, seed, defaults)
    else:
        # Preserve the first release's exact candidate ordering on old runs.
        import numpy as np
        keys = list(settings["search_space"])
        combinations = list(itertools.product(*(settings["search_space"][k] for k in keys)))
        indices = np.random.default_rng(seed).choice(len(combinations), size=min(settings["trials"], len(combinations)), replace=False)
        candidates = [dict(zip(keys, combinations[int(index)])) for index in indices]
        candidates[0] = {key: defaults[key] for key in keys}
    plan = dict(dataset=dataset, model=model, seed=seed,
                strategy=settings.get("search_strategy", "legacy_random_v1"),
                trial_epochs=settings["trial_epochs"], trial_patience=settings["trial_patience"],
                selection="validation accuracy; validation loss breaks ties", candidates=candidates)
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Saved search plan differs from requested settings; use a new run directory")
    else:
        atomic_json(path, plan)
    return candidates
