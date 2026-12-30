import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="heteg")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List the 20 Table 2 GNNs")
    launch = sub.add_parser("launch", help="Start or resume a detached server job")
    launch.add_argument("--run-dir", required=True)
    launch.add_argument("--config", default="configs/server.yaml")
    launch.add_argument("--data-root")
    launch.add_argument("--phase", choices=["smoke", "full", "all"], default="all")
    launch.add_argument("--models", nargs="+")
    launch.add_argument("--datasets", nargs="+")
    launch.add_argument("--gpus", type=int, nargs="+")
    for name in ("status", "report", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
    train = sub.add_parser("train")
    train.add_argument("--dataset", required=True)
    train.add_argument("--model", required=True)
    train.add_argument("--data-root")
    train.add_argument("--config")
    train.add_argument("--output-dir", required=True)
    train.add_argument("--seed", type=int)
    train.add_argument("--epochs", type=int)
    train.add_argument("--device")
    train.add_argument("--no-edge-attr", action="store_true", default=None)
    train.add_argument("--resume", action="store_true")
    train.add_argument('--no-tune',action='store_true')
    train.add_argument('--reuse-config')
    train.add_argument('--search-config')
    plan=sub.add_parser('plan',help='Count and inspect a complete grid without training')
    plan.add_argument('--model',required=True)
    plan.add_argument('--dataset',required=True)
    plan.add_argument('--data-root')
    plan.add_argument('--config')
    args = parser.parse_args()
    if args.command == "models":
        from . import list_models
        result = list_models()
    elif args.command == "launch":
        from .jobs import launch
        result = launch(args.run_dir, args.config, args.data_root, args.phase, args.models, args.datasets, args.gpus)
    elif args.command == "status":
        from .jobs import status
        result = status(args.run_dir)
    elif args.command == "report":
        from .jobs import report
        result = report(args.run_dir)
    elif args.command == "stop":
        (Path(args.run_dir) / "STOP").touch()
        result = {"stop_requested": True, "run_dir": args.run_dir}
    elif args.command=='plan':
        from . import load_dataset,Trainer
        from .utils import read_config
        from .registry import load_plugins
        c=read_config(args.config);load_plugins(c.get('plugins',[]))
        data=load_dataset(args.dataset,root=args.data_root,seed=c['seed'])
        details=Trainer(args.model,data,config=args.config).plan()
        result={k:v for k,v in details.items() if k!='candidates'}
    else:
        from . import load_dataset, load_model, Trainer
        from .utils import read_config
        config = read_config(args.config)
        from .registry import load_plugins
        load_plugins(config.get('plugins',[]))
        if args.seed is not None:
            config["seed"] = args.seed
        if args.device is not None:
            config["device"] = args.device
        if args.no_edge_attr is not None:
            config["use_edge_attr"] = not args.no_edge_attr
        if args.epochs is not None:
            config["epochs"] = args.epochs
        data = load_dataset(args.dataset, root=args.data_root, seed=config["seed"])
        result=Trainer(args.model,data,config=config,search_config=args.search_config,output_dir=args.output_dir).fit(
            resume=args.resume,tune=False if args.no_tune else None,reuse_config=args.reuse_config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
