import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch_geometric.data import Data

import heteg
from heteg.registry import MODEL_SPECS,DATASET_LOADERS,ALIASES
from heteg.training import SingleRunTrainer


@pytest.fixture
def extension():
    old_models=dict(MODEL_SPECS);old_data=dict(DATASET_LOADERS);old_alias=dict(ALIASES)
    @heteg.register_dataset('UnitGraph')
    def loader(root=None,seed=42):
        g=torch.Generator().manual_seed(8)
        return Data(x=torch.randn(12,4,generator=g),y=torch.arange(12)%2,
                    edge_index=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]]))
    class Custom(nn.Module):
        def __init__(self,data,c):
            super().__init__();self.net=nn.Sequential(nn.Linear(data.num_node_features,c['width']),nn.ReLU(),nn.Linear(c['width'],data.num_classes))
        def forward(self,data):return self.net(data.x)
    @heteg.register_model('UnitMLP',defaults={'width':4},parameters=['width'],search_space={'width':[4,8],'lr':[0.01,0.02]})
    def factory(data,c):return Custom(data,c)
    try:yield heteg.load_dataset('UnitGraph')
    finally:
        MODEL_SPECS.clear();MODEL_SPECS.update(old_models)
        DATASET_LOADERS.clear();DATASET_LOADERS.update(old_data)
        ALIASES.clear();ALIASES.update(old_alias)


def config(**search):
    return dict(training=dict(device='cpu',epochs=3,patience=3,threads=2),
                search=dict(include_reference=False,trial_epochs=2,patience=2,**search))


def test_default_fit_exhausts_grid_without_test_selection(extension,tmp_path):
    trainer=heteg.Trainer('UnitMLP',extension,config=config(),output_dir=tmp_path/'first')
    assert trainer.plan()['total_trials']==4
    result=trainer.fit()
    assert result['search']['successful_trials']==4
    assert result['status']=='complete' and trainer.model is not None
    trials=list(trainer.output_dir.glob('trials/*/result.json'))
    assert len(trials)==4
    assert all(json.loads(p.read_text())['test_accuracy'] is None for p in trials)
    selection=json.loads((trainer.output_dir/'selection.json').read_text())
    best=max(selection['trials'],key=lambda r:(r['val_accuracy'],-r['val_loss']))
    assert selection['selected']==best
    assert 0<=trainer.evaluate()['accuracy']<=1


def test_grid_pause_resume_and_explicit_config_reuse(extension,tmp_path):
    trainer=heteg.Trainer('UnitMLP',extension,config=config(max_new_trials=1),output_dir=tmp_path/'resume')
    assert trainer.fit()['status']=='paused'
    first=next(trainer.output_dir.glob('trials/*/result.json'));mtime=first.stat().st_mtime_ns
    for _ in range(3):result=trainer.fit(resume=True)
    assert result['status']=='complete'
    assert first.stat().st_mtime_ns==mtime
    exported=trainer.export_config()
    reuse=heteg.Trainer('UnitMLP',extension,config={'device':'cpu','epochs':1},output_dir=tmp_path/'reuse')
    reused=reuse.fit(reuse_config=exported)
    assert reused['status']=='complete'
    assert not (reuse.output_dir/'trials').exists()
    old=trainer.output_dir
    trainer.search_config['max_new_trials']=None
    trainer.fit()
    assert trainer.output_dir!=old and (old/'result.json').exists()


def test_reference_candidates_are_included_outside_manual_grid(tmp_path):
    from heteg.grid import grid_candidates
    from heteg.registry import model_spec
    from heteg.utils import read_config
    base=read_config(**model_spec('GINE').defaults)
    candidates,invalid,_=grid_candidates('GINE','WebKB',base,{'space':{'lr':[0.0001]}})
    assert len(candidates)>1 and not invalid
    assert any(c.get('hidden_channels')==32 and c.get('dropout')==0 for c in candidates)


def test_gpr_native_parameters_and_implementation(extension):
    model=heteg.load_model('GPRGNN',extension,hidden=8,layers=3,hops=10,init='SGC',alpha=1,dprate=0.5,device='cpu')
    assert model.core.prop1.K==10 and model.core.prop1.Init=='SGC'
    assert model.core.prop1.temp.tolist()==[0.,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.]
    assert model.core.dprate==0.5 and model.core.lin1.out_features==8
    assert 'num_layers' in model.parameter_usage['inactive_parameters']
    groups=model.optimizer_groups(model.heteg_config)
    assert groups[1]['weight_decay']==0
    from heteg._vendor.gprgnn import GPRGNN
    reference=GPRGNN(SimpleNamespace(num_features=4,num_classes=2),SimpleNamespace(hidden=8,K=10,alpha=1,
                      Init='SGC',Gamma=None,ppnp='GPR_prop',dprate=0.5,dropout=0.5)).float()
    reference.load_state_dict(model.core.state_dict())
    model.eval();reference.eval()
    assert torch.allclose(model(extension),reference(extension))


def test_warmup_evaluation_period_and_epoch_patience(extension,tmp_path):
    model=heteg.load_model('UnitMLP',extension,device='cpu',epochs=20,warmup_epochs=5,eval_period=4,patience=6,lr=0.01)
    runner=SingleRunTrainer(model,extension,output_dir=tmp_path/'schedule')
    runner._validation=lambda:(0.5,1.0)
    result=runner.fit(evaluate_test=False)
    rows=[json.loads(line) for line in runner.history.read_text().splitlines()]
    assert [r['epoch'] for r in rows if r['validation_performed']]==[4,8,12]
    assert rows[0]['lr']==pytest.approx(0.002) and rows[4]['lr']==pytest.approx(0.01)
    assert result['epochs_run']==12 and result['best_epoch']==4


def test_inactive_grid_parameters_and_typos_are_reported(extension):
    with pytest.raises(ValueError,match='Unknown parameters'):
        heteg.load_model('GCN',extension,lr_typo=0.01)
    from heteg.grid import grid_candidates
    from heteg.registry import model_spec
    from heteg.utils import read_config
    base=read_config(**model_spec('GPR-GNN').defaults)
    with pytest.raises(ValueError,match='No valid candidates'):
        grid_candidates('GPR-GNN','UnitGraph',base,{'include_reference':False,'space':{'num_layers':[2,3]}})


def test_native_operator_kwargs_and_checkpoint_backward(extension):
    model=heteg.load_model('GraphSAGE',extension,hidden_channels=8,num_layers=2,conv_kwargs={'normalize':True},checkpoint_convs=True)
    assert all(conv.normalize for conv in model.convs)
    model.train();model(extension).sum().backward()
    assert any(p.grad is not None for p in model.parameters())


def test_nodeformer_without_edge_loss_is_functional(extension):
    model=heteg.load_model('NodeFormer',extension,hidden_channels=8,num_layers=2,heads=1,use_edge_loss=False)
    model.train();out=model(extension)
    assert out.shape==(12,2) and model.extra_loss is None
    out.square().mean().backward()
