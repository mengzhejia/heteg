# 后续还要做什么

## 实验与兼容性

- 收齐仍未完成的 LLM 正式结果，更新根目录 RESULTS.md。未完成两 seed 的组合
  不计算最终均值、标准差或论文差异标记，候选验证成绩和小样本检查不作为正式结果。
- 检查与论文相差超过 5 个百分点的组合，说明新提示词、统一训练流程、划分与
  随机波动的影响。两 seed 新流程不能宣称精确复现论文的五 seed 统计。
- 在全新机器上从唯一 requirements.txt 完整安装，验证所有功能。当前 wheel
  验证使用独立安装位置但共享已有依赖，尚未完成一次全依赖重新下载验收。
- 后续按需增加新数据集、文本编码器和任务。现有注册接口是扩展入口，不等于
  任意模型、格式或平台都已验证；目前主要验证 Linux/Python 3.11/cu124。
- 公开前固定正式版本、API 和实验配置，补充持续集成。

## GitHub 维护与后续事项

- 公开仓库为 https://github.com/mengzhejia/heteg；继续补充作者、论文链接、引用格式与维护者信息。
- 确认自有代码的开源许可。许可证说明别人能否复制、修改和再发布；目前未选定，
  因此这份目录没有擅自授予 MIT 或 Apache 权限，待确认后补充许可证。
- 逐一确认复用代码的再分发权限。固定来源和 commit 保存在
  `src/heteg/_vendor/sources.json`，已有的 H2GB、SGFormer 许可文件保留在原处。
  NodeFormer、GPRGNN、JacobiConv、GrokFormer、G2Former、H2GCN 在原审计中
  尚未确认根目录许可，需要核对文件级条款或取得授权，不能由我们替上游授权。
- 本地目录已包含完整原始数据和 embedding。继续完善数据集分发条款、版本与
  checksum；embedding 已通过 Git LFS 管理，原始文本使用普通 Git。
  数据、模型权重和 adapter 的许可与代码许可分别处理；环境和实验日志不提交进仓库。
- 本地 Git 已连接该公开仓库；更新代码和结果时提交后推送。PyPI 与 Conda 尚未发布。

## 以后做到 pip install

1. 确认 PyPI 上最终包名可用；当前没有证明 `heteg` 这个名称可注册。包索引名称
   与 Python 的 `import heteg` 可以不同。
2. 完善 pyproject.toml 中的正式版本、维护者、项目 URL 和许可信息。
3. 构建 wheel/sdist，先在干净环境试装，再上传 TestPyPI 测试，最后经确认发布 PyPI。
   参考 [PyPA 打包教程](https://packaging.python.org/en/latest/tutorials/packaging-projects/)。
4. 明确安装范围：当前单文件安装方案固定 Linux/NVIDIA/cu124。以后如果要支持其他
   CUDA 或 CPU，需要分别验证和设计安装体验；单次 PyPI 安装不能假定所有 CUDA 扩展
   都能自动正确匹配。
5. 后续发布自动化可用 [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/)。

## 以后做到 conda install

Conda 创建环境后再用 pip 安装源码，不等于已经发布 Conda 包。还需要：

1. 编写独立 Conda recipe，包含版本、源码 URL、SHA256、构建/运行依赖、测试和许可。
2. 解决 PyTorch/PyG 二进制依赖的 channel、平台和 CUDA 兼容关系。
3. 在目标平台构建并测试，发布到自己的 channel 或申请 conda-forge feedstock。

参考 [conda-build 教程](https://docs.conda.io/projects/conda-build/en/stable/user-guide/tutorials/build-pkgs.html)。

## 论文初稿待核对的不一致

| 位置 | 需要核对的内容 |
|---|---|
| 4.1.2 | heterophilic GNN 写 seven，实际列出八个；代码以 Table 2 为准 |
| 4.1.2 | edge-attributed 数量在正文与 Table 2 不同，GAT 只出现在正文 |
| 4.1.2 | five categories 与实际列出的四类不一致 |
| WebKB 描述与数据 | 正文描述有向链接，现按用户确认使用提供的无向双向图 |
| DDInter2 原说明与 Table 2 | 说明中有 GAT/GENConv，Table 2 有 PDN/PNA；不把 GENConv 当 GeneralConv |
| 4.1.3 与原数据说明 | 正文五 seed，目前对照按两 seed 明示 |
| Table 2 与 Table 9 | DBA 的 GeneralConv 为 26.46 与 25.46，需核对 |
| Table 2/3 | GCN/GraphSAGE/ChebNet 与 GCNConv/SAGEConv/ChebConv 名称不一致，包提供别名 |
| 模型命名 | JacobiGNN/JacobiConv 命名不同，包提供别名 |
| 4.1.3 | “Figure .” 缺编号，可能指 Figure 3 |
| 4.2.1 | 主结果引用 Table 11/5，实际应核对 Table 2/3 |
| Appendix C.3 | Implementation Details 标题下缺内容 |
| Table 1/6 与 7 | History 节点同质性 0.22/0.23 不一致 |
| Appendix A.1 | TAG 对比引用 Table 1，应核对是否 Table 6 |

DDInter2 元数据中 WebKB/AskUbuntu 是历史命令行别名；按真实划分与数据内容归类为
DDInter2，不据别名改数据。GPR-GNN 原实现的传播深度为 K，特征映射是两个线性层，
通用 num_layers 不生效；UniMP 当前使用 TransformerConv baseline，H2GCN 是明确的
PyTorch 移植，G2Former 目前接入其 GCN 分支。这些实现边界应在正式论文和包说明中一致。
