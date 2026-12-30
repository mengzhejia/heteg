import pytest
from heteg.jobs import gpu_map


@pytest.mark.parametrize("gpus", [[0], [0,1], [], [1,1], [4]])
def test_server_queue_reserves_gpu_zero(gpus):
    with pytest.raises(ValueError, match="GPU 0 is reserved"):
        gpu_map(gpus)


def test_expanded_report_compares_against_preserved_baseline(tmp_path):
    import json
    from heteg.jobs import report
    root = tmp_path / 'expanded'
    baseline = tmp_path / 'baseline'
    target = root / 'tasks/WebKB/GINE/seed42/full/result.json'
    previous = baseline / 'tasks/WebKB/GINE/seed42/full/result.json'
    target.parent.mkdir(parents=True)
    previous.parent.mkdir(parents=True)
    (root / 'settings.json').write_text(json.dumps({'baseline_run': str(baseline)}))
    target.write_text(json.dumps(dict(dataset='WebKB', model='GINE', seed=42,
                     test_accuracy=0.7, val_accuracy=0.8, best_epoch=123)))
    previous.write_text(json.dumps(dict(test_accuracy=0.6, val_accuracy=0.65)))
    rows = report(root)
    assert rows[0]['test_gain_percentage_points'] == 10
    assert rows[0]['val_gain_percentage_points'] == 15
    assert previous.exists()
    assert 'baseline_test_accuracy_percent' in (root / 'results.csv').read_text()
