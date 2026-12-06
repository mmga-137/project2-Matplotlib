# 小项目二：Matplotlib 分类器可视化

Python 程序设计课程作业，胡楷。用 Iris 数据比较逻辑回归和随机森林，绘制二维分类区域、类别概率、三维决策边界和三维概率，并回放附件保存的学习状态。

[实验报告](report/report.pdf) · [报告源码](report/main.tex) · [生成的图](outputs/) · [检查日志](results/check.txt)

项目已推送到 GitHub：[mmga-137/project2-Matplotlib](https://github.com/mmga-137/project2-Matplotlib)。

## 运行

使用 Python 3.9 或以上版本，在项目根目录执行：

```powershell
python -m pip install -r requirements.txt
python main.py --completed
python check.py
python -m unittest discover -s tests -v
```

`main.py` 生成全部四个任务，包括 GIF。默认输出在脚本旁的 `outputs/`，也可用 `--out path/to/output` 指定目录。数据通过 scikit-learn 的 `load_iris()` 读取，不需要联网下载。Task 4 使用的两份课程数据已随 `data/` 一起保存。

本次环境：Python 3.13.12、NumPy 2.4.2、Matplotlib 3.11.1、scikit-learn 1.9.0、Pillow 12.1.1。完整环境和实验设置在 `outputs/metrics.json`。

复测耗时运行 `python benchmark.py`：模型操作各预热一次、重复 7 次，完整流程启动 3 个独立 Python 进程，原始数据写入 `results/timings.json`。该脚本还更新报告引用的 `report/timing_table.tex`，重新编译报告即可同步表格。

## 任务与文件

| 任务 | 图形与实现 | 输出 |
| --- | --- | --- |
| Task 1 | 比较两个模型：分类底色、真实样本、三个概率面板 | `logistic_regions.png`、`logistic_probabilities.png`、`forest_regions.png`、`forest_probabilities.png` |
| Task 2 | 两类花的三维决策平面与真实样本 | `boundary_3d.png` |
| Task 3 | 用 P(virginica) 给 1815 个三维探测点着色 | `probability_3d.png` |
| Task 4 | 回放 301 组保存状态，取关键帧并画准确率曲线 | `learning_snapshots.png`、`learning_accuracy.png`、`learning_replay.gif` |

另外的 `classifier_comparison.png` 并排比较两类模型，用红叉标出验证集错误。所有图都在 `outputs/`。

```text
project2-visualization-student/
├── tasks.py           # 四个必做绘图函数和学习回放 draw_frame
├── pipeline.py        # 课程固定的数据划分、标准化和模型设置
├── extension.py       # Task 4 快照、准确率和 GIF
├── main.py            # 一次生成全部结果
├── check.py           # 复算模型、边界、历史数据并检查输出文件
├── benchmark.py       # 测拟合、19200 点概率查询及完整出图耗时
├── requirements.txt
├── data/              # 课程提供的状态参数和准确率历史
├── task-sources/      # 四份任务讲义 PDF
├── outputs/           # 9 张 PNG、1 个 GIF、指标 JSON 和预测 CSV
├── results/           # 本地运行和测试日志
├── tests/             # 8 个绘图含义与模型几何测试
├── report/            # main.tex 和 report.pdf
└── docs/              # 原始说明、原始入口及实现笔记
```

`docs/COURSE_README.md` 和 `docs/starter_main.py` 保留课程原始说明和入口。原始入口的数据与模型设置保留在 `pipeline.py`；新增内容主要是绘图、扩展、验证和结果保存。

## 如何读图

二维图横轴是花瓣长度，纵轴是花瓣宽度，单位均为 cm。背景颜色是模型预测，实心圆、方形、三角形表示真实的 setosa、versicolor、virginica。背景和点使用对应的浅色、深色。图中显示全部 150 个观测样本，但准确率只按固定保留的 45 个验证样本计算。

概率图统一使用 0—1，紫色表示低概率，黄色表示高概率。面板列顺序按 `model.classes_` 读取，不把类别 ID 直接当成任意模型的概率列号。

三维图的三个轴依次是萼片宽度、花瓣长度、花瓣宽度。灰面是 P(virginica)=0.5，空心标记是真实花朵，小彩点是人工选定的探测输入。该模型用全部 100 个非 setosa 样本拟合，展示的是拟合模型的几何，不能用来报告独立验证集效果。

Task 4 的花朵位置、坐标范围、颜色和 scaler 固定，只改变附件给出的 W、b。GIF 每隔 5 个 epoch 取一帧，共 61 帧；静态图选择 epoch 0、15、300。保存状态并不是本次 sklearn 逻辑回归拟合的中间参数，它们单独用于回放。

## 结果

| 模型 | 验证集正确数 | 准确率 |
| --- | --- | --- |
| 逻辑回归 | 41 / 45 | 91.1% |
| 随机森林 | 43 / 45 | 95.6% |

两个模型使用同一个分层 105/45 划分、相同特征和绘图区间。标准化只在训练集拟合。随机森林这次多分对了两个样本，但不能据单次划分断言它对所有数据都更好。

错分都在 versicolor 与 virginica 之间。Iris 下标 77（花瓣长 5.0、宽 1.7）和 106（长 4.5、宽 1.7）被两个模型同时分错；逻辑回归还分错了下标 133、134。下标从 0 开始。每个验证样本的结果在 `outputs/validation_predictions.csv` 中。

三维平面的最大分数残差约 `3.553e-15`，面上 P(virginica) 与 0.5 的最大差约 `8.882e-16`。在 `(3.0,5.0,1.5697833)` cm 处，两类概率均为 0.5。

301 组保存状态重算的训练、验证准确率均与 `learning_history.csv` 一致（绝对容差 `1e-12`）。最后一组训练正确 102/105，验证正确 41/45。验证曲线中间达到 43/45，最后回落到 41/45，说明继续学习不保证验证准确率持续增加。

本机为 Windows 11、AMD Ryzen 7 9700X（系统可用 8 个逻辑处理器），使用库的默认线程设置。耗时均为墙钟时间，表内为均值 ± 样本标准差：

| 模型 | 拟合 105 行（ms） | 查询 19200 点概率（ms） |
| --- | ---: | ---: |
| 逻辑回归 | 2.046 ± 0.234 | 0.808 ± 0.060 |
| 随机森林 | 47.073 ± 1.661 | 10.824 ± 0.493 |

完整生成 9 张 PNG、61 帧 GIF 和结果文件的 3 次耗时为 10.734、9.785、9.854 秒，平均 **10.124 ± 0.529 秒**。完整计时包含进程启动、导入、数据准备、模型计算、绘图编码及写盘；单项计时不含数据标准化和绘图，其中拟合包括模型复制。系统与字体缓存可能已预热，桌面程序正常运行。这些数值描述当前电脑，不能作为其他设备的速度保证。原始数据和每次完整运行的日志保存在 `results/`。

## 检查范围

`python check.py` 检查图片非空、GIF 帧数、划分、scaler、预测 CSV、概率和、三维平面和保存历史；8 个单元测试还检查类别与颜色、概率列顺序、坐标单位及零系数时的平面计算。图的文字、遮挡和报告解释另做了视觉核对。

探测网格只是选定的模型输入，边界附近和远离真实样本的角落不应被当作新增实测数据。模型输出的概率也不等同于已经校准的真实频率。本项目没有做交叉验证或概率校准。

## 报告与辅助

报告沿用深圳大学实验报告模板，封面写小项目二，实验日期为 2026/12/6，计划提交日期为 2026/12/7。正文共 8 页（不含封面和评阅页），包含 Task 1—4 的图、方法、验证结果、问题修正、本人参与和学习反思。

修改报告后，在安装有 XeLaTeX 的环境中进入 `report/`，运行两次 `xelatex main.tex`。图片通过 `../outputs/` 引用，编译时保持项目目录结构完整。本地 PDF 用 Tectonic 0.17.0 的 XeTeX 引擎生成，已经逐页核对。

本人借助 OpenAI Codex 跟读并讨论 `probe_grid`、`plot_regions`、`plot_probabilities`、`boundary_mesh`、`probability_probes` 和 `draw_frame` 等代码流程，实际运行程序、核对图像与错分样本，并对实现和结论提出质疑与反馈。代码编写、自动数值检查和报告整理也有 AI 协助；课程提供原始数据与模型设置。

报告还记录了一个容易看错的可视化问题：二维分类背景是模型在规则探测网格上的预测，散点才是实测花朵；评分只使用 45 个验证样本。代码讨论和核对范围包括网格预测及形状还原、类别概率列、三维决策方程、探测点取列、保存状态回放和错分记录。

GitHub 仓库包含源码、依赖、课程数据、生成图表、实验报告及检查记录。课程图片、数据和讲义来源见 `docs/COURSE_README.md`；所有修改保留真实提交记录。
