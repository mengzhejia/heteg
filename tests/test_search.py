import copy
import json
from pathlib import Path

import pytest
import yaml

from heteg.search import expanded_candidates, search_candidates, task_grid
from heteg.utils import read_config


def settings(tmp_path):
    result = yaml.safe_load((Path(__file__).resolve().parents[1] / 'tests/fixtures/expanded_search_legacy.yaml').read_text())
    result['baseline_run'] = str(tmp_path / 'baseline')
    for dataset, model, seed in task_grid(result):
        path = Path(result['baseline_run']) / 'tasks' / dataset / model / f'seed{seed}' / 'selection.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'selected': {'candidate': dict(lr=0.0005, weight_decay=0.0001, hidden_channels=64, dropout=0.2, num_layers=2)}}))
    return result


def test_grid_covers_only_the_five_requested_pairs(tmp_path):
    config = settings(tmp_path)
    grid = task_grid(config)
    assert set(grid) == {('WebKB','GINE',42),('DDInter2','GINE',42),('DDInter2','PDN',42),
                         ('DDInter2','GPR-GNN',42),('DDInter2','JacobiGNN',42)}
    config['tasks'].append(config['tasks'][0])
    with pytest.raises(ValueError, match='duplicate'):
        task_grid(config)


def test_expanded_plans_are_unique_reproducible_and_cover_the_range(tmp_path):
    config = settings(tmp_path)
    for dataset, model, seed in task_grid(config):
        defaults = read_config(**config.get('model_defaults', {}).get(model, {}))
        space = config.get('search_space_by_model', {}).get(model, config['search_space'])
        first = expanded_candidates(config, dataset, model, seed, defaults)
        assert len(first) == 24 and len({json.dumps(c, sort_keys=True) for c in first}) == 24
        assert first == expanded_candidates(config, dataset, model, seed, defaults)
        for key, values in space.items():
            assert set(values) <= {c[key] for c in first}
        previous = json.loads((Path(config['baseline_run'])/'tasks'/dataset/model/f'seed{seed}'/'selection.json').read_text())
        anchor = {key: previous['selected']['candidate'].get(key, defaults[key]) for key in space}
        assert anchor in first
        if model == 'JacobiGNN':
            assert all('hidden_channels' not in c and 'num_layers' not in c for c in first)


def test_saved_plan_cannot_silently_change_on_resume(tmp_path):
    config = settings(tmp_path)
    task = tmp_path/'task'
    defaults = read_config()
    candidates = search_candidates(config,'WebKB','GINE',42,defaults,task)
    assert candidates == search_candidates(config,'WebKB','GINE',42,defaults,task)
    changed = copy.deepcopy(config)
    changed['trial_epochs'] += 1
    with pytest.raises(ValueError, match='new run directory'):
        search_candidates(changed,'WebKB','GINE',42,defaults,task)


def test_legacy_grid_is_unchanged():
    config = dict(datasets=['WebKB','DDInter2'], models='all', seeds=[42])
    grid = task_grid(config)
    assert len(grid) == 40
