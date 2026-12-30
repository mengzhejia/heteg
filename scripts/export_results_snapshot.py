"""Update the single root RESULTS.md from existing experiment results only."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics


REPO = Path(__file__).resolve().parents[1]
PAPER_LLM = {
    'qwen05': {'WebKB': 85.14, 'DDInter2': 54.18},
    'qwen3': {'WebKB': 86.26, 'DDInter2': 64.20},
    'qwen7': {'WebKB': 86.66, 'DDInter2': 71.84},
    'llama31': {'WebKB': 87.50, 'DDInter2': 79.47},
}


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def flag(gap):
    if gap is None:
        return '待完成'
    return '↑ 高于论文 >5pp' if gap > 5 else '↓ 低于论文 >5pp' if gap < -5 else '范围内'


def formatted(values):
    if not values:
        return '—'
    if len(values) == 1:
        return f'{values[0]:.2f}（1/2 seed）'
    return f'{statistics.mean(values):.2f} ± {statistics.pstdev(values):.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gnn-dir', type=Path, required=True)
    parser.add_argument('--llm-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=REPO / 'RESULTS.md')
    args = parser.parse_args()
    paired = read(args.gnn_dir / 'paired_results.json')
    if not paired or len(paired) != 80:
        raise ValueError('Expected 40 GNN groups with two paired seeds each')
    paper = read(REPO / 'src/heteg/paper_table2.json')
    plan = read(args.llm_dir / 'plan.json')
    summary = read(args.llm_dir / 'summary.json', [])
    queue = read(args.llm_dir / 'queue.json', {}).get('tasks', {})
    reused = {(x['model'], x['dataset']) for x in plan.get('reused', [])}
    rows, reencoded, llm_details = [], [], []
    groups = list(dict.fromkeys((x['dataset'], x['model']) for x in paired))
    for dataset, model in groups:
        runs = [x for x in paired if (x['dataset'], x['model']) == (dataset, model)]
        if sorted(x['seed'] for x in runs) != [42, 43]:
            raise ValueError(f'Missing/duplicate GNN seeds: {dataset}/{model}')
        old = [x['old_test_percent'] for x in runs]
        new = [x['new_test_percent'] for x in runs]
        target = paper[dataset][model]
        gap = statistics.mean(old)-target
        rows.append(dict(kind='GNN', model=model, dataset=dataset, paper=target,
                         primary=formatted(old), gap=gap, base='—', status='完成'))
        reencoded.append(dict(model=model, dataset=dataset, paper=target,
            old=formatted(old), new=formatted(new), gap=statistics.mean(new)-target,
            change=statistics.mean(new)-statistics.mean(old)))
    states = {'complete':'完成', 'running':'运行中', 'waiting_gpu':'等待显存',
              'search':'调参/正式重训', 'sft':'seed43 微调', 'baseline':'未微调推理'}
    for model, spec in plan['models'].items():
        for dataset in plan['datasets']:
            item = next((x for x in summary if (x['model'], x['dataset']) == (model, dataset)), {})
            results = item.get('results') or {}
            base, sft = [], []
            for name, output in [('baseline', base), ('sft', sft)]:
                seeds = []
                for row in results.get(name, []):
                    test = row.get('test')
                    if test and not test.get('limited', False):
                        seeds.append(row['seed'])
                        output.append(100*test['accuracy'])
                if len(seeds) != len(set(seeds)) or set(seeds)-{42,43}:
                    raise ValueError('Unexpected/duplicate LLM seeds')
            target = PAPER_LLM[model][dataset]
            complete = len(sft) == 2
            phase = (item.get('status') or {}).get('status', '')
            state = queue.get(f'{model}/{dataset}', {}).get('status', phase or 'pending')
            if (model, dataset) in reused or complete:
                status = '完成'
            else:
                folder = args.llm_dir / 'tasks' / model / dataset
                waits = [p for p in folder.glob('**/resource_wait.json')
                         if read(p, {}).get('status') == 'waiting_gpu_before_placement']
                if waits:
                    stage = 'seed42 正式重训' if any(
                        p.parent == folder / 'search_seed42/full' for p in waits
                    ) else states.get(phase, phase)
                    status = '等待显存' + (f'（{stage}）' if stage else '')
                else:
                    status = '/'.join(dict.fromkeys(states.get(x,x) for x in [state, phase] if x))
            rows.append(dict(kind='LLM', model=spec['display'], dataset=dataset, paper=target,
                primary=formatted(sft), gap=statistics.mean(sft)-target if complete else None,
                base=formatted(base), status=status))
            if complete:
                by_seed = {x['seed']: 100*x['test']['accuracy'] for x in results.get('sft', [])
                           if x.get('test') and not x['test'].get('limited', False)}
                llm_details.append(dict(model=spec['display'], dataset=dataset,
                    seed42=by_seed[42], seed43=by_seed[43], mean=formatted(sft)))
    if len(rows) != 48:
        raise ValueError('Expected 40 GNN and 8 LLM groups')
    timestamp = datetime.now().astimezone().isoformat(timespec='seconds')
    lines = ['# 结果汇总', '', f'快照时间：{timestamp}', '',
        '主表 GNN 使用原始 embedding，LLM 使用普通 LoRA。两 seed 为 42、43，报告均值±总体标准差（ddof=0）。',
        '↑/↓ 表示高于/低于论文严格超过 5 个百分点，按未四舍五入数值判断，不是相对变化 5%。',
        '未完成两 seed 的组合不计算最终论文差异；未微调 LLM 仅作为基线，不与论文的微调结果比较。',
        '原始文本重新编码的 GNN 结果也在本文件后半部分，使用相同配置和划分，没有重新调参。',
        '论文原始训练脚本和提示词不完整，本文使用新统一协议及两 seed，不能视为精确复现论文五 seed 统计。', '',
        '## 与论文 Table 2 对照', '',
        '| 方法 | 数据集 | 论文 % | 本次主结果 % | 差值 pp | 标记 | 未微调 LLM % | 完成情况 |',
        '|---|---|---:|---:|---:|---|---:|---|']
    for x in rows:
        gap = '—' if x['gap'] is None else f'{x["gap"]:+.2f}'
        lines.append(f'| {x["model"]} | {x["dataset"]} | {x["paper"]:.2f} | {x["primary"]} | {gap} | {flag(x["gap"])} | {x["base"]} | {x["status"]} |')
    lines += ['', '## 差异计数', '', '| 类别 | 完成组合 | 高于论文 >5pp | 低于论文 >5pp |', '|---|---:|---:|---:|']
    for kind in ['GNN', 'LLM']:
        group = [x for x in rows if x['kind']==kind]
        completed = [x for x in group if x['gap'] is not None]
        above = sum(x['gap']>5 for x in completed)
        below = sum(x['gap']< -5 for x in completed)
        lines.append(f'| {kind} | {len(completed)}/{len(group)} | {above} | {below} |')
    lines += ['', '## 已完成 LLM 的逐 seed 正式测试结果', '',
        '下表来自所选配置重新训练后的测试集评估，不包含候选验证成绩。', '',
        '| 方法 | 数据集 | seed42 % | seed43 % | 均值±总体标准差 % |',
        '|---|---|---:|---:|---:|']
    for x in llm_details:
        lines.append(f'| {x["model"]} | {x["dataset"]} | {x["seed42"]:.2f} | {x["seed43"]:.2f} | {x["mean"]} |')
    lines += ['', '## 原始文本重新编码的 GNN 对照', '',
        '| 方法 | 数据集 | 论文 % | 原始 embedding % | 重新编码 % | 新−旧 pp | 新−论文 pp | 新版标记 |',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for x in reencoded:
        lines.append(f'| {x["model"]} | {x["dataset"]} | {x["paper"]:.2f} | {x["old"]} | {x["new"]} | {x["change"]:+.2f} | {x["gap"]:+.2f} | {flag(x["gap"])} |')
    lines += ['', '候选验证成绩、preflight 与 limited 小样本检查均未作为正式测试结果。',
        '本表只读取已有结果，没有重新训练，也没有修改后台任务。']
    args.output.write_text('\n'.join(lines)+'\n')
    print(f'Updated {args.output}: 48 main rows, 40 re-encoded comparisons.')


if __name__ == '__main__':
    main()
