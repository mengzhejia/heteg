"""Report existing LLM timing evidence without changing running experiments."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def export_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    candidates, intervals = [], []
    for task in sorted((root / 'tasks').glob('*/*')):
        folders = sorted((task / 'search_seed42/trials').glob('trial*'))
        folders += [task / 'search_seed42/full', task / 'sft_seed43']
        for folder in folders:
            config = read(folder / 'config.json')
            if not config:
                continue
            result = read(folder / 'result.json')
            progress = read(folder / 'progress.json')
            times = []
            for path in folder.glob('predictions/*/result.json'):
                value = read(path)
                if value.get('split') == 'val' and value.get('updated_at'):
                    times.append(value['updated_at'])
            times.sort()
            gaps = []
            for index, stamp in enumerate(times):
                gap = None if index == 0 else (
                    datetime.fromisoformat(stamp) - datetime.fromisoformat(times[index - 1])
                ).total_seconds()
                if gap is not None:
                    gaps.append(gap)
                intervals.append(dict(
                    model=task.parent.name, dataset=task.name,
                    candidate=str(folder.relative_to(task)),
                    validation_index=index + 1, validation_completed_at=stamp,
                    seconds_since_previous_validation='' if gap is None else gap,
                    timing_scope='unknown_first_epoch' if gap is None else
                    'wall_clock_between_validation_completions_including_training_validation_and_any_pause',
                ))
            elapsed = result.get('elapsed_seconds')
            candidates.append(dict(
                model=task.parent.name, dataset=task.name,
                candidate=str(folder.relative_to(task)), lr=config.get('lr'),
                epochs=config.get('epochs'), status=progress.get('status', 'loading_or_waiting'),
                current_epoch=progress.get('epoch', ''),
                optimizer_step=progress.get('optimizer_step', result.get('optimizer_steps', '')),
                total_optimizer_steps=progress.get('total_optimizer_steps', ''),
                recorded_execution_seconds='' if elapsed is None else round(elapsed, 3),
                recorded_execution_minutes='' if elapsed is None else round(elapsed / 60, 2),
                validation_completions=len(times),
                validation_interval_minutes=', '.join(f'{gap / 60:.2f}' for gap in gaps),
                updated_at=result.get('updated_at', progress.get('updated_at', '')),
                path=str(folder),
            ))
    if not candidates:
        raise SystemExit('No candidate configuration files found')
    export_csv(root / 'candidate_timings.csv', candidates, list(candidates[0]))
    export_csv(root / 'epoch_validation_intervals.csv', intervals, [
        'model', 'dataset', 'candidate', 'validation_index', 'validation_completed_at',
        'seconds_since_previous_validation', 'timing_scope',
    ])
    lines = [
        '# LLM 用时记录', '',
        f'生成时间：{datetime.now().astimezone().isoformat(timespec="seconds")}', '',
        '候选用时来自 result.json 的 elapsed_seconds，包含训练、验证和训练后的导出；',
        '最终训练还包含测试。计时从模型和优化器准备完成后开始，不包含此前的模型加载或显存等待。',
        '如果候选曾断点恢复，此字段只覆盖最后一次执行片段，不能当作累计用时。', '',
        '验证间隔来自相邻验证结果的 updated_at，包含训练、验证及期间可能发生的暂停。',
        '没有保存独立的 epoch 计时；第 1 次验证前的耗时无法准确还原。',
        '表中的间隔依次对应第 1→2、2→3 次验证等，不应视为精确的纯训练 epoch 耗时。',
        '当前运行的未完成 epoch 不填最终耗时。报告仅扫描本轮 tasks，不包括此前复用的 Qwen0.5B/WebKB。', '',
        '| 模型 | 数据集 | 候选/阶段 | 学习率 | epochs | 状态 | 记录用时（分） | 相邻验证间隔（分） |',
        '|---|---|---|---|---:|---|---:|---|',
    ]
    for row in candidates:
        lines.append('| ' + ' | '.join(str(row[key]) for key in [
            'model', 'dataset', 'candidate', 'lr', 'epochs', 'status',
            'recorded_execution_minutes', 'validation_interval_minutes',
        ]) + ' |')
    (root / 'TIMINGS_ZH.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(candidates=len(candidates), validation_records=len(intervals),
                          reports=[str(root / name) for name in [
                              'TIMINGS_ZH.md', 'candidate_timings.csv',
                              'epoch_validation_intervals.csv']]), ensure_ascii=False))


if __name__ == '__main__':
    main()
