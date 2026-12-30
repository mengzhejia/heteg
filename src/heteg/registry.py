MODELS = (
    "GCN", "GraphSAGE", "ChebNet", "APPNP", "NodeFormer", "SGFormer",
    "FAGCN", "GPR-GNN", "MixHop", "LINKX", "H2GCN", "JacobiGNN",
    "GrokFormer", "G2Former", "GATv2", "GeneralConv", "GINE", "UniMP", "PDN", "PNA",
)
EDGE_MODELS = {"GATv2", "GeneralConv", "GINE", "UniMP", "PDN", "PNA"}
ALIASES = {"gcnconv": "GCN", "sageconv": "GraphSAGE", "chebconv": "ChebNet",
           "gprgnn":"GPR-GNN",
           "jacobiconv": "JacobiGNN", "transformerconv": "UniMP", "gineconv": "GINE",
           "gatv2conv": "GATv2", "pdnconv": "PDN", "pnaconv": "PNA"}


def canonical_model(name):
    key = name.lower().replace("²", "2").replace("^", "").replace(" ", "")
    names = {n.lower(): n for n in MODELS}
    if key in names:
        return names[key]
    if key in ALIASES:
        return ALIASES[key]
    for registered in MODEL_SPECS:
        if key == registered.lower():
            return registered
    raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(MODEL_SPECS)}")


from dataclasses import dataclass, field
from typing import Callable
import importlib


TRAINING_PARAMETERS = {"seed", "device", "epochs", "patience", "lr", "weight_decay", "threads",
    "warmup_epochs", "eval_period", "timeout_seconds", "cache_dir", "mixed_precision", "checkpoint_convs",
    "search", "plugins", "prop_lr", "prop_weight_decay","amp_dtype"}
COMMON_MODEL_PARAMETERS = {"hidden_channels", "num_layers", "dropout", "heads", "use_edge_attr"}


@dataclass
class ModelSpec:
    name: str
    factory: Callable | None = None
    defaults: dict = field(default_factory=dict)
    search_space: dict = field(default_factory=dict)
    parameters: set = field(default_factory=set)
    inactive: set = field(default_factory=set)
    source: str = "user supplied"
    validator: Callable | None = None
    edge_aware: bool = False


MODEL_SPECS = {}
DATASET_LOADERS = {}


def register_model(name, factory=None, *, defaults=None, search_space=None, parameters=(),
                   aliases=(),source="user supplied",validator=None,replace=False,edge_aware=False):
    def install(fn):
        if any(k.lower()==name.lower() for k in MODEL_SPECS) and not replace:
            raise ValueError(f"Model {name} is already registered")
        MODEL_SPECS[name] = ModelSpec(name, fn, dict(defaults or {}), dict(search_space or {}),
            set(parameters) | set(defaults or {}) | set(search_space or {}),set(),source,validator,edge_aware)
        for alias in aliases:
            ALIASES[alias.lower()] = name
        return fn
    return install(factory) if factory is not None else install


def register_dataset(name, loader=None, *, replace=False):
    def install(fn):
        if any(k.lower()==name.lower() for k in ('WebKB','DDInter2',*DATASET_LOADERS)) and not replace:
            raise ValueError(f"Dataset {name} is already registered")
        DATASET_LOADERS[name] = fn
        return fn
    return install(loader) if loader is not None else install


def canonical_dataset(name):
    for key in ("WebKB", "DDInter2", *DATASET_LOADERS):
        if name.lower() == key.lower():
            return key
    raise ValueError(f"Unknown dataset {name!r}; register_dataset() can add a loader")


def load_plugins(modules):
    for module in modules or []:
        if str(module).endswith('.py'):
            import hashlib,sys
            from pathlib import Path
            path=Path(module).expanduser().resolve()
            name='_heteg_plugin_'+hashlib.sha256(str(path).encode()).hexdigest()[:16]
            if name not in sys.modules:
                spec=importlib.util.spec_from_file_location(name,path)
                loaded=importlib.util.module_from_spec(spec)
                sys.modules[name]=loaded
                try:spec.loader.exec_module(loaded)
                except BaseException:
                    sys.modules.pop(name,None)
                    raise
        else:importlib.import_module(module)


def model_spec(name):
    return MODEL_SPECS[canonical_model(name)]


def normalize_model_parameters(name,values):
    values=dict(values)
    aliases={'hidden':'hidden_channels','layers':'num_layers','num_heads':'heads'} if name in MODELS else {}
    aliases.update({
        'GPR-GNN':{'hops':'K','init':'Init','gamma':'Gamma'},
        'NodeFormer':{'nb_random_features':'random_features','nb_gumbel_sample':'gumbel_samples'},
        'GrokFormer':{'hidden_dim':'hidden_channels','nlayer':'num_layers','nheads':'heads','k':'spectral_order'},
        'G2Former':{'L':'num_layers','K':'filter_order','hidden_size':'hidden_channels'},
        'JacobiGNN':{'a':'jacobi_a','b':'jacobi_b','alpha':'pcd_alpha'},
    }.get(name,{}))
    for original,target in aliases.items():
        if original in values:
            value=values.pop(original)
            if target in values and values[target]!=value:
                raise ValueError(f'Conflicting {original} and {target}')
            values[target]=value
    float_keys={'lr','weight_decay','dropout','alpha','dprate','eps','pcd_alpha','jacobi_a','jacobi_b',
        'tau','edge_loss_weight','graph_weight','channel_loss_weight','indropout','tran_dropout','feat_dropout','prop_dropout','prop_lr','prop_weight_decay'}
    integer_keys={'seed','epochs','patience','warmup_epochs','eval_period','threads','hidden_channels','num_layers','heads',
        'K','hops','random_features','gumbel_samples','rb_order','trans_layers','dim','spectral_order','filter_order','init_layers_A','init_layers_X'}
    if name not in MODELS:
        float_keys &= {'lr','weight_decay','prop_lr','prop_weight_decay'}
        integer_keys &= {'seed','epochs','patience','warmup_epochs','eval_period','threads'}
    for key in float_keys & values.keys():
        if values[key] is not None:values[key]=float(values[key])
    for key in integer_keys & values.keys():
        if int(float(values[key]))!=float(values[key]):raise ValueError(f'{key} must be an integer')
        values[key]=int(float(values[key]))
    return values


def parameter_usage(name, config):
    spec = model_spec(name)
    known = TRAINING_PARAMETERS | COMMON_MODEL_PARAMETERS | spec.parameters | {"general_attention"}
    unknown = set(config)-known
    if unknown:
        raise ValueError(f"Unknown parameters for {name}: {', '.join(sorted(unknown))}")
    inactive = set(spec.inactive)
    if not spec.edge_aware:
        inactive.add("use_edge_attr")
    return dict(source=spec.source, inactive_parameters=sorted(inactive & set(config)),
                active_model_parameters=sorted((COMMON_MODEL_PARAMETERS | spec.parameters)-inactive-TRAINING_PARAMETERS),
                notes={"num_layers": "Propagation depth is K in the original GPRGNN; its MLP has exactly two linear maps"}
                if name == "GPR-GNN" else {})


def validate_parameters(name, config, *, searched=()):
    spec = model_spec(name)
    usage = parameter_usage(name, config)
    invalid = set(searched) & set(usage["inactive_parameters"])
    if invalid:
        raise ValueError(f"Inactive search parameters for {name}: {', '.join(sorted(invalid))}")
    if "dropout" in config and not 0 <= config["dropout"] < 1:
        raise ValueError("dropout must be in [0,1)")
    if config.get("hidden_channels",1) < 1 or config.get("num_layers",2) < 1:
        raise ValueError("Layer widths and counts must be positive")
    if name == "GPR-GNN":
        k, alpha, init = config["K"], config["alpha"], config["Init"]
        if int(k) != k or k < 0:
            raise ValueError("K must be a nonnegative integer")
        if init == "SGC" and (int(alpha) != alpha or not 0 <= alpha <= k):
            raise ValueError("SGC alpha must be an integer hop in [0,K]")
        if init == "PPR" and not 0 < alpha <= 1:
            raise ValueError("PPR alpha must be in (0,1]")
        if not 0 <= config["dprate"] < 1:
            raise ValueError("dprate must be in [0,1)")
    if name == "JacobiGNN" and (config["jacobi_a"] <= -1 or config["jacobi_b"] <= -1 or config["pcd_alpha"] <= 0):
        raise ValueError("Jacobi a,b must exceed -1 and pcd_alpha must be positive")
    if name=='GrokFormer' and (config['norm']!='none' or config['dim']%2):
        raise ValueError("Pinned GrokFormer supports norm='none' and an even Fourier dimension; other norm branch references an undefined upstream encoder")
    if spec.validator:
        spec.validator(config)
    return usage


_EXTRAS = {
 "GCN": {"conv_kwargs"}, "GraphSAGE": {"conv_kwargs"}, "ChebNet": {"K","conv_kwargs"},
 "APPNP": {"K","alpha","conv_kwargs"}, "GPR-GNN": {"K","alpha","Init","Gamma","dprate","ppnp"},
 "FAGCN": {"eps"}, "MixHop": {"hops"}, "LINKX": {"init_layers_A","init_layers_X","inner_activation","inner_dropout"},
 "H2GCN": set(), "JacobiGNN": {"K","jacobi_a","jacobi_b","pcd_alpha","sole","fixed","aggr"},
 "NodeFormer": {"random_features","gumbel_samples","rb_order","rb_trans","tau","edge_loss_weight",
    "use_bn","use_gumbel","use_residual","use_act","use_jk","use_edge_loss","kernel","projection_matrix_type"},
 "SGFormer": {"trans_layers","alpha","graph_weight","use_bn","use_residual","use_weight","use_graph","use_act","aggregate","gnn_use_bn","gnn_save_mem"},
 "GrokFormer": {"spectral_order","dim","tran_dropout","feat_dropout","prop_dropout","norm"},
 "G2Former": {"filter_order","channel_loss_weight","indropout","dot","norm","res","mlp_in","mode"},
 **{name:{"conv_kwargs"} for name in EDGE_MODELS},
}
_DEFAULTS = {
 "GCN":{"conv_kwargs":{}},"GraphSAGE":{"conv_kwargs":{}},"ChebNet":{"K":3,"conv_kwargs":{}},
 "APPNP":{"K":10,"alpha":0.1,"conv_kwargs":{}},
 "GPR-GNN":{"K":10,"alpha":0.1,"Init":"PPR","Gamma":None,"dprate":0.5,"ppnp":"GPR_prop"},
 "FAGCN":{"eps":0.3},"MixHop":{"hops":2},
 "LINKX":{"init_layers_A":1,"init_layers_X":1,"inner_activation":False,"inner_dropout":False},
 "JacobiGNN":{"K":10,"jacobi_a":1.0,"jacobi_b":1.0,"pcd_alpha":1.0,"sole":False,"fixed":False,"aggr":"gcn"},
 "NodeFormer":{"random_features":30,"gumbel_samples":10,"rb_order":1,"rb_trans":"sigmoid","tau":1.0,"edge_loss_weight":0.1,
    "use_bn":True,"use_gumbel":True,"use_residual":True,"use_act":False,"use_jk":False,"use_edge_loss":True,"kernel":"softmax","projection_matrix_type":"a"},
 "SGFormer":{"trans_layers":1,"alpha":0.5,"graph_weight":0.8,"use_bn":True,"use_residual":True,"use_weight":True,"use_graph":True,"use_act":False,"aggregate":"add","gnn_use_bn":True,"gnn_save_mem":True},
 "GrokFormer":{"heads":1,"spectral_order":10,"dim":32,"tran_dropout":0.0,"norm":"none"},
 "G2Former":{"filter_order":3,"channel_loss_weight":1.0,"dot":False,"norm":None,"res":False,"mlp_in":False,"mode":"full"},
 **{name:{"conv_kwargs":{}} for name in EDGE_MODELS},
}
for _name in MODELS:
    _inactive = {"heads","general_attention"} if _name not in {"GATv2","GeneralConv","UniMP","NodeFormer","SGFormer","GrokFormer"} else set()
    if _name in {"APPNP","GPR-GNN","JacobiGNN"}:
        _inactive.add("num_layers")
    if _name == "JacobiGNN":
        _inactive.add("hidden_channels")
    if _name!='GeneralConv':_inactive.add('general_attention')
    else:_EXTRAS[_name].add('general_attention')
    _space = {"lr":[0.0005,0.001,0.003],"weight_decay":[0.0,0.00001,0.0001],"dropout":[0.0,0.2,0.5]}
    if "hidden_channels" not in _inactive:
        _space["hidden_channels"] = [32,128,256]
    if "num_layers" not in _inactive:
        _space["num_layers"] = [2,3,4]
    if _name == "GPR-GNN":
        _space.update(K=[2,10,20],alpha=[0.1,0.5,0.9])
    if _name == "JacobiGNN":
        _space.update(K=[2,10,20],jacobi_a=[0.0,0.5,1.0],jacobi_b=[0.0,0.5,1.0],pcd_alpha=[0.5,1.0,2.0])
    MODEL_SPECS[_name] = ModelSpec(_name,defaults=_DEFAULTS.get(_name,{}),search_space=_space,
        parameters=_EXTRAS.get(_name,set()),inactive=_inactive,
        source="PyG 2.6.1" if _name in {"GCN","GraphSAGE","ChebNet","APPNP",*EDGE_MODELS} else "Pinned upstream; see _vendor/sources.json",edge_aware=_name in EDGE_MODELS)
