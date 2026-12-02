# KANalogue 原论文画图数据

本目录汇集论文 Fig. 4、Fig. 5、Table 1、Table 2 的现存数据。原始文件按字节复制；每份来源、Git 状态、大小和 SHA256 记录在 `source_manifest.json`。论文印刷表格的人工转录单独保存在 `tables/published_values.json`。共复制 110 份原始文件（158,056,125 字节）；已逐份核对来源和目标的大小、SHA256 及来源 Git 跟踪状态，均一致。

## 当前工作目录的完整性

当前整理仓库已有 Fig. 4 六份组合 CSV，且均由 Git 跟踪；Table 1/2 的六份历史三次实验 CSV、Fig. 5a 本地工作簿、论文 PDF 和部分噪声结果虽在本地，但未被当前仓库 Git 跟踪。远程 `ricky` 单独检出时缺少历史画图 Notebook、Fig. 4 原图数据及 Table 1/2 历史汇总；Fig. 5b 的完整高斯原始 CSV 则在 `ricky` 中。六份本地 Table 1/2 历史 CSV 与 `tjr` 跟踪的对应文件哈希一致。

## 来源

- `gitee_ricky`：Gitee `JohnnyAD/kanalogue_code` 的 `ricky` 分支，提交 `97d10d595c0167b11f4a805b1eb6e28838725c5d`。保存新版代码、器件曲线和 Fig. 5b 所需的完整高斯扰动结果。
- `gitee_tjr`：同一 Gitee 仓库的 `tjr` 分支，提交 `aaa4b581cea602092a8fa88f4658f5b585731661`。保存历史画图 Notebook、Fig. 4 数据、Fig. 5a 工作簿和 Table 1/2 的三次实验汇总。
- 本地 KANalogue 整理仓库：补充论文 PDF、Fig. 5a 更符合论文横轴的工作簿和附录画图数据。本地工作簿及论文 PDF 原先未被本地整理仓库的 Git 跟踪。

本目录单独存放时不含 Git 元数据；复制进 GitHub 仓库后由外层仓库跟踪。`source_manifest.json` 中的 `source_git_tracked` 表示**来源文件**在相应仓库中的状态。

## 主要图表与数据

| 论文位置 | 使用的数据 | 覆盖与注意事项 |
| --- | --- | --- |
| Fig. 4b–g | `fig4/ablation_data/` 的 6 份 CSV | 三个数据集各有固定结构和等参数两份数据；每份含 15 种基函数组合。12 个 KANalogue 表格准确率均可在其中匹配。 |
| Fig. 4 器件基函数 | `fig4/device_curves/` 的 12 份 CSV | 四种器件的 univariate spline 采样点、样条节点和系数，来自 `ricky`。Fig. 4a 为流程示意图。 |
| Fig. 5a | `fig5a/published_plot_workbook/samenode-new.xlsx` | 63 个点；隐藏节点横轴的九档与论文一致。另保留 `tjr_original_workbook/` 和 `plot_result_workbook/` 两种不同的历史工作簿，不能互换。 |
| Fig. 5b | `fig5b/full_gaussian/scale-{small,mid,large}/{MNIST,FMNIST}/gauss_noise.csv` | 六份 `ricky` 跟踪的完整原始数据；模型参数量及曲线末端最低准确率与论文图一致。 |
| Table 1、Table 2 | `tables/published_values.json`、`tables/three_run_archive/`、`fig4/ablation_data/` | JSON 为论文印刷值的逐行转录（36 行）；三次实验 CSV 为历史原始汇总。KANalogue 行以 Fig. 4 CSV 核对。 |
| 附录超参数图 | `appendix/hyper_data_local/` | 35 份本地 CSV，保留供后续画附录图；本次未逐图核对。 |

`notebooks/` 中四个 Notebook 来自 `tjr` 分支。`local_uncommitted_changes.patch` 是历史未提交绘图改动的原始补丁，单独保留。

## 仍需注意的来源差异

1. Fig. 5b 论文图注写每个噪声级使用 `10^4` 次系数扰动并报告最低准确率。六份 `full_gaussian/` CSV 各噪声级有四万余行，与论文的模型规模及曲线末端数值匹配，但旧 Notebook 指向已不存在的 `repeat-noise/`，无法仅凭现有文件确定论文当时从四万余行中选择哪一万个样本。Gitee `ricky` 提交中的 `scripts/noise_plot.py` 可读取这些高斯结果，但默认包含五档模型规模；论文图只显示三档，因此也不能确定它就是最终出图脚本。`historical_archive/guass-noise/` 和 `uniform-noise/` 是另一次历史结果，不能直接代替这六份完整数据。
2. Fig. 5a 的本地工作簿与 `tjr` 原始工作簿哈希不同。本地版本的隐藏节点数对应论文横轴 `64/144/256`、`320/640/768`、`1280/1536/1792`；`tjr` 版本仅作来源对照。
3. Table 1/2 的三次实验 CSV 不能直接当作论文最终表格。Table 1 CIFAR 的 MLP(CMTD) 为论文 `38.99%`、CSV 三次均值 `32.98%`，目前没有找到能直接追溯到 `38.99%` 的原始实验行；Table 2 同项为 `40.02%`、均值 `35.63%`。Table 1 B-spline 的 FashionMNIST/CIFAR 参数量分别为论文 `1,219,584/20,462,592`、CSV `1,422,848/23,873,024`。CSV 中部分 KANalogue 行也与论文不同；论文 KANalogue 行与 Fig. 4 CSV 一致。
4. `fig4/upstream_training_summaries/` 与 `tables/other_plot_result_sources/` 是支持追溯的历史数据，不作为论文图表的唯一数值依据。

不要把 `tables/published_values.json` 解释为重新计算的实验均值。引用实验结果时，使用论文印刷值并保留上述差异说明；重新画图时，优先从相应原始 CSV／工作簿读数。






