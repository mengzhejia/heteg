"""Packaging changes must preserve device choice and direct DDInter2 prompting."""
import json
import os
import subprocess
import sys


def test_import_preserves_device_visibility():
    environment = dict(os.environ)
    environment.pop('CUDA_VISIBLE_DEVICES', None)
    output = subprocess.check_output([
        sys.executable, '-c',
        'import os, json, heteg; print(json.dumps(os.environ.get("CUDA_VISIBLE_DEVICES")))',
    ], env=environment, text=True)
    assert json.loads(output) is None


def test_ddinter_atc_prompt_available_to_python_callers():
    from heteg.llm import PROMPTS
    messages = PROMPTS['atc_node_classification_v1']('raw drug description', ['A', 'B'], 'DDInter2')
    assert messages[0]['role'] == 'system'
    assert messages[1]['role'] == 'user'
    assert 'WHO ATC level-1' in messages[1]['content']
    assert 'Allowed categories: A, B' in messages[1]['content']
    assert 'raw drug description' in messages[1]['content']
