"""HeTEG: graph and text classification with configurable training and search.

Set CUDA_VISIBLE_DEVICES before importing torch to select a physical GPU.
The separate laboratory background runners reserve physical GPU 0.
"""

__version__ = "0.3.0.dev0"


def load_dataset(*args, **kwargs):
    from .data import load_dataset as loader
    return loader(*args, **kwargs)


def load_model(*args, **kwargs):
    from .models import load_model as loader
    return loader(*args, **kwargs)


def register_text_encoder(*args, **kwargs):
    from .text import register_text_encoder as register
    return register(*args, **kwargs)


def prepare_text_dataset(*args, **kwargs):
    from .text import prepare_text_dataset as prepare
    return prepare(*args, **kwargs)


def load_text_dataset(*args, **kwargs):
    from .llm_data import load_text_dataset as load
    return load(*args, **kwargs)


def register_llm_prompt(*args, **kwargs):
    from .llm import register_llm_prompt as register
    return register(*args, **kwargs)


def list_models():
    from .registry import MODEL_SPECS
    return list(MODEL_SPECS)


def register_model(*args,**kwargs):
    from .registry import register_model as register
    return register(*args,**kwargs)


def register_dataset(*args,**kwargs):
    from .registry import register_dataset as register
    return register(*args,**kwargs)


def describe_model(name):
    from .registry import model_spec
    spec=model_spec(name)
    return dict(name=spec.name,source=spec.source,defaults=dict(spec.defaults),
        search_space=dict(spec.search_space),parameters=sorted(spec.parameters),inactive_parameters=sorted(spec.inactive))


def default_config():
    from pathlib import Path
    return Path(__file__).with_name('default_grid.yaml')


def train(model,data=None,*,dataset=None,root=None,config=None,output_dir=None,**kwargs):
    from .training import Trainer
    if data is None:
        from .utils import read_config
        from .registry import load_plugins
        settings=read_config(config)
        load_plugins(settings.get('plugins',[]))
        seed=settings["seed"]
        data=load_dataset(dataset,root=root,seed=seed)
    trainer=Trainer(model,data,config=config,output_dir=output_dir)
    result=trainer.fit(**kwargs)
    return trainer,result


def launch(*,config,run_dir,data_root=None,**kwargs):
    from .jobs import launch as start
    return start(run_dir,config,data_root,**kwargs)


def __getattr__(name):
    if name == "LLMTrainer":
        from .llm import LLMTrainer
        return LLMTrainer
    if name == "Trainer":
        from .training import Trainer
        return Trainer
    raise AttributeError(name)
