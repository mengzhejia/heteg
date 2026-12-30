# HeTEG

面向 WebKB、DDInter2 的 Python benchmark 包，统一提供 GNN、文本编码和 LLM
节点分类接口。当前为本地可安装的开发版本 `0.3.0.dev0`，尚未发布到 PyPI 或 Conda。

公开仓库：https://github.com/mengzhejia/heteg

## 文件结构

```text
heteg_github/
├── README.md          # 安装、使用、扩展说明，调用示例都在这里
├── requirements.txt   # 唯一的环境依赖文件
├── RESULTS.md         # 所有结果与论文对照，包括重新编码结果
├── TODO.md            # 后续实验、GitHub/PyPI/Conda 发布事项
├── pyproject.toml     # Python 包安装配置
├── MANIFEST.in        # 源码打包配置
├── data/              # WebKB、DDInter2 完整原始数据及 embedding
├── src/heteg/         # 包的实现代码及上游代码来源/许可证
├── configs/           # 固定参数、网格范围及已有实验选定配置
├── scripts/           # 下载、后台运行、结果更新脚本
└── tests/             # 功能测试代码
```

本目录已附带 WebKB、DDInter2 的完整数据（原始文本、图、标签、embedding 和元数据）。
基础模型权重、adapter、实验日志和虚拟环境不附带。
实验结果见 [RESULTS.md](RESULTS.md)，之后还需做的事情见 [TODO.md](TODO.md)。

## 安装

获取仓库需要先安装 Git 和 Git LFS。embedding 使用 Git LFS 保存，克隆时一并下载：

```bash
git lfs install
git clone https://github.com/mengzhejia/heteg.git
cd heteg
git lfs pull
```

请用上述方式获取完整数据；网页下载的源码 ZIP 可能只包含 LFS 指针。

当前安装方案对应已验证的 **Linux、Python 3.11、NVIDIA GPU、CUDA 12.4**，
PyTorch 2.5.1+cu124、PyG 2.6.1。驱动需要兼容 CUDA 12.4。
在仓库根目录执行：

```bash
conda create -n heteg python=3.11 pip -y
conda activate heteg
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

一个 requirements 已包含 GNN、文本编码、LLM 和匹配的 PyG CUDA 扩展，首次安装需能访问 PyPI、PyTorch
及 PyG 软件源。`-e .` 表示安装当前源码；`--no-deps` 表示保留前一步配好的依赖。

检查安装：

```bash
python -c "import torch, heteg; print(torch.__version__); print(heteg.__version__, heteg.__file__)"
heteg models
```

本实验室服务器运行自己的 Python 文件前设置 `export CUDA_VISIBLE_DEVICES=1`，
也可选择物理卡 2 或 3。库导入时不会修改 GPU 可见性。

## 已实现的功能

| 输入及方法 | 固定参数 | 网格调参 |
|---|---|---|
| 已有 embedding → GNN | `Trainer.fit(tune=False)` | `Trainer.fit()` |
| 原始节点/边文本 → 冻结编码器 → GNN | 同一 Trainer | 同一 Trainer |
| 原始节点文本 → 未微调 LLM | `LLMTrainer.evaluate(base=True)` | 无需训练 |
| 原始节点文本 → 普通 LoRA LLM | `LLMTrainer.fit(tune=False)` | `LLMTrainer.fit()` |

内置 20 个 GNN：GCN、GraphSAGE、ChebNet、APPNP、NodeFormer、SGFormer、FAGCN、
GPR-GNN、MixHop、LINKX、H2GCN、JacobiGNN、GrokFormer、G2Former、GATv2、
GeneralConv、GINE、UniMP、PDN、PNA。后六个支持 `use_edge_attr=False`。
来源及固定 commit 见 `src/heteg/_vendor/sources.json`；PyG 方法使用原生算子，
其他方法复用保留的上游核心或明确移植。统一分类头与训练流程并非缺失的原始实验脚本。

当前文本编码器为冻结的 DeBERTa-v3-base。LLM 实验覆盖 Qwen2.5-0.5B/3B/7B-Instruct
和 Llama-3.1-8B-Instruct；各组合是否完成正式实验，以 RESULTS.md 为准。

## 数据和模型准备

WebKB、DDInter2 已完整放在本目录的 `data/` 中，下面的 `root="data"` 示例可直接
读取。也可用 `root=` 指定其他位置的数据父目录。目前没有公开的数据自动下载地址。

- 已有 embedding 的 GNN：保留整个迁移数据集目录，包括文本、标签、图、向量和元数据。
- 原始文本 GNN：需要 node_text.jsonl、edge_text.jsonl、labels.npy、connections_edge_index.npy，
  以及原数据提供的 edge_source_row.npy；不需要已有 embeddings/。
- LLM：只需要 node_text.jsonl、labels.npy，不需要图、边文本或 embedding。

图使用提供的无向双向连接，每条边文本对应正反两条弧。WebKB 的不同链接文本记录
即使端点相同也保留，不合并。按 seed 做非分层 50%/25%/25% 划分；GNN 与 LLM
共享算法。WebKB 为 3570/1785/1785，DDInter2 为 838/419/419。

LLM 接收本地基础模型目录，先下载模型，例如：

```python
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir="models/Qwen2.5-0.5B-Instruct",
)
```

其他 Qwen 的固定 revision 在 `configs/llm_server.json`。Llama 通过获准的来源
准备本地权重，并遵守其模型条款。DeBERTa 默认由编码器下载并缓存，也可传本地目录。

## 1. 已有 embedding：固定参数

以下代码可直接写到自己新建的 Python 文件中，在仓库根目录运行：

```python
import heteg

data = heteg.load_dataset("WebKB", root="data", seed=42)
trainer = heteg.Trainer(
    "GCN", data,
    config={"epochs": 5, "patience": 5, "warmup_epochs": 1, "eval_period": 1},
    output_dir="runs/my_fixed",
)
result = trainer.fit(tune=False)
print(result["test_accuracy"])
```

这是 5 epoch 功能检查。正式固定参数示例用 `config="configs/gnn_fixed.yaml"`。
已有 40 组实验配置在 `configs/gnn_selected.json`，可读出 `configs["WebKB/GCN"]`
传给 Trainer；固定参数运行仍需 `tune=False`。API 准确率返回 0～1，结果表为百分数。

## 2. 已有 embedding：网格调参

```python
trainer = heteg.Trainer(
    "GCN", data, config="configs/gnn_grid.yaml", output_dir="runs/my_grid",
)
print(trainer.plan()["total_trials"])
result = trainer.fit()
best_config = trainer.export_config()
```

YAML 定义各参数的候选值，完整穷举，不随机抽样。历史最佳配置纳入候选重新评估，
不直接作为答案。只用验证集选参，选定后重新初始化训练，最后评估测试集。
完整网格可能很大，先查看 `plan()`；`configs/gnn_grid_small.yaml` 是两候选短示例。

恢复同一实验：`trainer.fit(resume=True)`。新实验明确复用配置：

```python
other = heteg.Trainer("GCN", data, output_dir="runs/reuse_config")
result = other.fit(reuse_config=best_config)
```

GNN 默认预热 5 epoch 后学习率恒定，每 4 epoch 验证，按 50 个 epoch 未改善早停。
`search.max_new_trials`、`max_seconds` 可设置暂停预算，恢复后继续剩余候选。

## 3. 原始文本：固定参数或调参

```python
data = heteg.load_dataset(
    "WebKB", root="data", seed=42, feature_source="text",
    encoder="deberta-v3-base", cache_dir="runs/text_cache",
    encoder_config={"model": "microsoft/deberta-v3-base", "device": "auto"},
)
trainer = heteg.Trainer(
    "GCN", data, config="configs/gnn_fixed.yaml", output_dir="runs/text_fixed",
)
result = trainer.fit(tune=False)
```

调参时将配置换成 `configs/gnn_grid.yaml`，使用新的输出目录并调用 `fit()`。
编码结果按批缓存、支持恢复，GNN 候选共享缓存，不会每个候选重新编码。

只编码每条记录的 `text`；标签、ATC 元数据不送入编码器。冻结 DeBERTa、不微调，
使用最后一层 masked mean。默认 WebKB 节点长度 256，DDInter2 节点及两者边长度
512；float32 计算、float16 存储。`encoder_config["model"]` 可换成本地模型路径。

## 4. LLM：未微调推理

```python
data = heteg.load_text_dataset("WebKB", root="data", seed=42)
runner = heteg.LLMTrainer(
    "models/Qwen2.5-0.5B-Instruct", data,
    config="configs/llm_grid.yaml", output_dir="runs/llm_base",
)
baseline = runner.evaluate(base=True)
print(baseline["accuracy"], baseline["invalid_output_rate"])
runner.release()
```

只输入当前节点文本、任务说明和全局类别词表，不输入当前节点真值、邻居或边文本。
DDInter2 调用时增加 `prompt="atc_node_classification_v1"`，明确 ATC 一级分类。
回答必须精确匹配一个合法类别（忽略大小写和首尾空白），否则计错并报告无效输出率。

## 5. LLM：固定参数 LoRA 或网格调参

```python
runner = heteg.LLMTrainer(
    "models/Qwen2.5-0.5B-Instruct", data,
    config="configs/llm_grid.yaml", output_dir="runs/llm_fixed",
)
result = runner.fit(tune=False)
print(result["test"]["accuracy"])
```

调参时用新的 `output_dir` 并调用 `fit()`。默认学习率 `[5e-5, 1e-4, 2e-4]` ×
epochs `[3, 5]`，六候选，只按验证集选参，再重新训练并测试。
普通 LoRA 默认 all-linear、r=16、alpha=32、dropout=0.05，不量化。
监督只覆盖训练节点的类别回答和 EOS，不覆盖 prompt、padding 或验证/测试节点。

恢复：`fit(resume=True)`；固定配置恢复：`fit(tune=False, resume=True)`。
重载最佳 adapter：新建相同模型/数据/提示词的 runner 后调用
`evaluate(adapter=".../adapter")`。LLM 配置复用需读取保存的 best_config.json，
传给新 runner 并调用 `fit(tune=False)`；没有 GNN 的 `reuse_config=` 参数。
已有选择配置在 `configs/llm_selected.json`。

## 扩展新方法、数据集和编码器

使用 `@heteg.register_dataset("MyData")` 注册接收 `root=None, seed=42` 的函数，
返回 PyG Data：`x[N,D]`、连续类别 `y[N]`、`edge_index[2,E]`，可选对齐的
`edge_attr[E,De]` 和三个互斥非空 masks；缺少 masks 时由包按 seed 生成。
新模型通过 `register_model` 注册，forward 接收 Data 并返回 `[N,C]` logits。
模型特有参数与搜索空间在注册时声明，维度从 data 读取。例如：

```python
from torch import nn

@heteg.register_model("MyMLP", defaults={"width": 64}, parameters=["width"],
                       search_space={"width": [32, 64, 128], "lr": [0.001, 0.003]})
def build_model(data, config):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(data.num_node_features, config["width"]),
                                     nn.ReLU(), nn.Linear(config["width"], data.num_classes))
        def forward(self, graph):
            return self.net(graph.x)
    return Model()
```

`register_text_encoder` 注册返回 `identity` 和 `encode(texts, max_length=...)`
接口的对象，后者返回有限数值 NumPy `[batch,D]`。当前只内置 DeBERTa；新模型需
自己的 tokenizer/pooling 适配。新原始文本 schema 可在自定义 loader 中编码后构造 Data。

`register_llm_prompt` 接收 `(text, classes, dataset)`，返回 chat messages；提示词
函数需写在可读取源码的 `.py` 文件中。新 LLM 文本数据可构造 `heteg.llm_data.TextDataset`。
新 LLM 基础模型目录还需检查 chat template、PEFT、显存和回答解析，不能只凭能加载就宣称支持。

## 后台运行和恢复

Python `fit()` 本身是前台执行。要关闭 VSCode/SSH 后继续运行，可在激活环境后
用 tmux 启动自己的文件：

```bash
tmux new-session -d -s my_heteg "CUDA_VISIBLE_DEVICES=1 python -u my_test.py > my_test.log 2>&1"
tail -n 30 my_test.log
```

本实验室已有队列也可直接使用，物理 GPU 仅使用 1、2、3：

```bash
heteg launch --run-dir runs/gnn_queue --config configs/gnn_server.yaml --data-root data
heteg status --run-dir runs/gnn_queue
heteg stop --run-dir runs/gnn_queue

python scripts/llm_all.py launch --run-dir runs/llm_queue --plan configs/llm_server.json
python scripts/llm_all.py status --run-dir runs/llm_queue
python scripts/llm_all.py stop --run-dir runs/llm_queue
```

LLM 队列启动前需改好配置中的本地数据/模型路径。停止后重复原 launch 命令恢复。
查询 progress.json、search_state.json、inference_progress.json、resource_wait.json
和日志可了解阶段与错误；状态 running 也可能正在等显存。服务器重启后需手动恢复。
GNN 默认每 10 epoch、LLM 每 20 优化器步及 epoch 边界保存 checkpoint。
恢复要求原源码、配置、数据、模型及提示词身份一致；旧后台实验继续使用旧快照。

## 当前验证情况

源码和安装后的 wheel 均通过 64 项 CPU 测试；11 项完整上游 checkout 对照测试
因未附带这些仓库而跳过。安装的 wheel 已跑通两数据集的 GCN 固定参数与小网格；
tiny Qwen 测试覆盖真实 LoRA、恢复和 adapter 重载。wheel/sdist 构建和 Twine 检查通过。
安装验证共享已有依赖，尚未在干净机器重新下载全套依赖；后台完整实验没有因此中断。
当前任务是 transductive 节点分类，其他任务与未提供的数据集尚未接入。
