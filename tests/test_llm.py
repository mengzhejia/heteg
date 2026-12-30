"""Tiny local causal LM checks: no downloaded 0.5B weights needed."""
import json
from pathlib import Path
import shutil
import numpy as np
import pytest
import torch

import heteg
from heteg.llm_data import TextDataset


@pytest.fixture(scope='module')
def tiny_model(tmp_path_factory):
    from transformers import Qwen2Config,Qwen2ForCausalLM,AutoTokenizer
    from tokenizers import Tokenizer,models,pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    root=tmp_path_factory.mktemp('tiny_llm')
    vocabulary={'[PAD]':0,'[EOS]':1,'[UNK]':2,'course':3,'student':4,'Text':5}
    tokenizer=Tokenizer(models.WordLevel(vocabulary,unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,pad_token='[PAD]',eos_token='[EOS]',unk_token='[UNK]')
    tok.chat_template="{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    tok.save_pretrained(root)
    torch.manual_seed(0)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=6,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512,bos_token_id=1,eos_token_id=1,pad_token_id=0,tie_word_embeddings=True))
    model.save_pretrained(root)
    return root


@pytest.fixture
def text_data():
    return TextDataset('WebKB',['raw node text']*8,np.arange(8)%2,['course','student'],
        dict(train=[0,1,2,3],val=[4,5],test=[6,7]),42,'toy-fingerprint','toy-split')


def settings():
    return dict(device='cpu',dtype='float32',epochs=2,batch_size=1,eval_batch_size=2,
        gradient_accumulation_steps=2,max_length=128,max_new_tokens=4,
        lr=0.001,lora_r=2,lora_alpha=4,lora_dropout=0.1,threads=2,checkpoint_steps=1)


def test_raw_loader_split_matches_gnn():
    import os
    root=os.environ.get('HETEG_TEST_DATA_ROOT', 'data')
    if not (Path(root)/'WebKB/node_text.jsonl').exists():
        pytest.skip('Optional supplied WebKB data absent; set HETEG_TEST_DATA_ROOT')
    data=heteg.load_text_dataset('WebKB',root=root,seed=43)
    graph=heteg.load_dataset('WebKB',root=root,seed=43,load_edge_attr=False)
    assert data.split_hash==graph.split_hash
    assert set(data.indices['train'])==set(graph.train_mask.nonzero().flatten().tolist())
    assert data.texts[0].startswith('CS414')


def test_assistant_only_labels_and_no_test_target(tiny_model,text_data,tmp_path):
    runner=heteg.LLMTrainer(tiny_model,text_data,config=settings(),output_dir=tmp_path/'mask')
    example=runner.training_example(0)
    prompt=runner.prompt_ids(0)
    assert example['labels'][:len(prompt)]==[-100]*len(prompt)
    assert example['labels'][len(prompt):]==[3,1]
    assert len(example['input_ids'])<=runner.config['max_length']
    with pytest.raises(ValueError,match='Only training'):runner.training_example(6)


def test_real_lora_optimizer_resume_and_adapter_reload(tiny_model,text_data,tmp_path):
    from peft import get_peft_model_state_dict
    cfg=settings()
    paused=heteg.LLMTrainer(tiny_model,text_data,config=cfg,output_dir=tmp_path/'resume')
    assert paused.fit(tune=False,max_new_steps=1)['status']=='paused'
    saved=torch.load(tmp_path/'resume/latest.pt',weights_only=False)
    assert saved['step']==1 and saved['cursor']==2
    resumed=paused.fit(tune=False,resume=True)
    reference=heteg.LLMTrainer(tiny_model,text_data,config=cfg,output_dir=tmp_path/'reference').fit(tune=False)
    assert resumed['status']=='complete' and resumed['optimizer_steps']==4
    a=torch.load(tmp_path/'resume/latest.pt',weights_only=False)['adapter']
    b=torch.load(tmp_path/'reference/latest.pt',weights_only=False)['adapter']
    assert a.keys()==b.keys()
    for k in a:assert torch.equal(a[k],b[k]),k
    reloaded=heteg.LLMTrainer(tiny_model,text_data,config=cfg,output_dir=tmp_path/'inference')
    metric=reloaded.evaluate(adapter=resumed['adapter'])
    assert metric['num_examples']==2
    reloaded.release()


def test_grid_trials_do_not_test_and_resume_skips(tiny_model,text_data,tmp_path):
    cfg=settings()|dict(epochs=1,search={'space':{'lr':[0.001,0.002],'epochs':[1]}})
    runner=heteg.LLMTrainer(tiny_model,text_data,config=cfg,output_dir=tmp_path/'grid')
    result=runner.fit()
    trials=list((tmp_path/'grid/trials').glob('*/result.json'))
    assert len(trials)==2 and all(json.loads(p.read_text())['test'] is None for p in trials)
    mtimes=[p.stat().st_mtime_ns for p in trials]
    runner.fit(resume=True)
    assert mtimes==[p.stat().st_mtime_ns for p in trials]
    assert result['test']['num_examples']==2
    assert runner._last_adapter==result['adapter']
    assert runner.evaluate()['accuracy']==result['test']['accuracy']
    runner.release()


def test_gpu_memory_gate_rechecks_and_waits(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from heteg.llm import LLMTrainer
    import heteg.llm as module
    runner=object.__new__(LLMTrainer)
    runner.device=SimpleNamespace(type='cuda')
    runner.output_dir=tmp_path
    runner.config=dict(gpu_min_free_mib=22528,gpu_wait_seconds=1)
    observations=iter([(8000*1024**2,24576*1024**2),(23000*1024**2,24576*1024**2)])
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:next(observations))
    sleeps=[]
    monkeypatch.setattr(module.time,'sleep',lambda seconds:sleeps.append(seconds))
    runner._wait_for_gpu()
    assert sleeps==[1]
    state=json.loads((tmp_path/'resource_wait.json').read_text())
    assert state['status']=='ready_for_placement' and state['free_mib']==23000
