# GPT-2 电影评论五级情感分类 · SST-5

项目基于 CS224N 起始代码实现 GPT-2、AdamW 和 SST-5 情感分类。
当前默认配置为 **GPT-2 Small + Attention Pooling + MLP Head + 交叉熵（CE）**。
五组 Small 实验使用 [configs/experiment.yaml](configs/experiment.yaml)，
GPT-2 Medium 实验 M6 使用 [configs/m6.yaml](configs/m6.yaml)。均通过 `classifier.py` 运行。
Heinsen Routing 和 AP-OOD 可在配置中开启。

## GPT-2 Small 的五组 SST-5 实验结果

五组实验分别从同一份 GPT-2 Small 预训练权重开始，全量微调 5 轮。
每组按验证集 Accuracy 选择最佳轮次，并列时保留较早的一轮。表中同组的训练集和验证集指标来自同一个检查点。
测试集未参与训练和选模。

| 模型 | 最佳轮次 | 数据集 | 正确数 / 样本数 | Loss | Accuracy | Macro-F1 | MAE ↓ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline · CE | 2 | 训练集 | 5,356 / 8,544 | 0.9154 | 62.69% | 0.6111 | 0.4208 |
| Attention Pooling + Linear · CE | 5 | 训练集 | 6,844 / 8,544 | 0.5046 | 80.10% | 0.7943 | 0.2048 |
| Attention Pooling + MLP · CE | 3 | 训练集 | 5,783 / 8,544 | 0.7757 | 67.68% | 0.6323 | 0.3407 |
| Attention Pooling + MLP · CORAL | 3 | 训练集 | 5,221 / 8,544 | 1.2257 | 61.11% | 0.6104 | 0.4051 |
| Attention Pooling + MLP · CORAL + R-Drop | 5 | 训练集 | 4,973 / 8,544 | 1.0631 | 58.20% | 0.5860 | 0.4208 |
| Baseline · CE | 2 | 验证集 | 559 / 1,101 | 1.1402 | 50.77% | **0.4907** | 0.5976 |
| Attention Pooling + Linear · CE | 5 | 验证集 | 572 / 1,101 | 1.3447 | 51.95% | 0.4895 | 0.5985 |
| Attention Pooling + MLP · CE | 3 | 验证集 | 577 / 1,101 | 1.1731 | **52.41%** | 0.4702 | **0.5704** |
| Attention Pooling + MLP · CORAL | 3 | 验证集 | 510 / 1,101 | 1.4977 | 46.32% | 0.4623 | 0.6467 |
| Attention Pooling + MLP · CORAL + R-Drop | 5 | 验证集 | 497 / 1,101 | 1.5281 | 45.14% | 0.4460 | 0.6839 |

MAE 表示预测等级与真实等级的平均绝对差，越小越好。前三组原始日志没有 MAE，表中对应数值由各组最佳模型的混淆矩阵复算。
表中 Loss 均为轮末关闭 Dropout 后的平均任务损失，第五组的 Loss 不含 KL 项。
五分类交叉熵（CE）与 CORAL 的损失定义不同，跨两种目标比较时请看 Accuracy、Macro-F1 和 MAE。

### 逐项对照

复核时重新加载了五个最佳检查点，逐条比对了 1,101 条验证集预测。以下差值按未舍入的指标计算。

- **加入 Attention Pooling** 后，线性分类头纠正了 Baseline 的 120 条错误，也将原本正确的 107 条判错。
  净多答对 13 条，Accuracy 提升 1.18 个百分点，Macro-F1 下降 0.0012，平均交叉熵上升 0.2045。
- **保留 Attention Pooling，换用 MLP** 后，模型纠正了上一组的 118 条错误，也将原本正确的 113 条判错。
  净多答对 5 条，Accuracy 提升 0.45 个百分点，Macro-F1 下降 0.0193，平均交叉熵降低 0.1717。
- **保留 Attention Pooling 和 MLP，改用 CORAL** 后，模型纠正了上一组的 153 条错误，也将原本正确的 220 条判错。
  净少答对 67 条，Accuracy 下降 6.09 个百分点，Macro-F1 下降 0.0079，MAE 上升 0.0763。
  其中 0 级和 4 级合计多答对 101 条，2 级多答对 7 条，1 级和 3 级合计少答对 175 条。
  相差至少两级的预测从 95 条增加到 106 条。
- **在 CORAL 上开启 R-Drop** 后，模型纠正了上一组的 112 条错误，也将原本正确的 125 条判错。
  净少答对 13 条，Accuracy 下降 1.18 个百分点，Macro-F1 下降 0.0163，MAE 上升 0.0372。
  其中 0 级和 4 级合计多答对 32 条，2 级少答对 1 条，1 级和 3 级合计少答对 44 条。
  相差至少两级的预测从 106 条增加到 126 条。

第五组在第 5 轮答对 497 条，比第 3 轮多答对 1 条，因此按 Accuracy 选中第 5 轮。
在这次单随机种子实验中，Attention Pooling + MLP + CE 的验证集 Accuracy 最高、MAE 最低，Baseline 的 Macro-F1 最高。
以上五组中，只有第五组在 CORAL 上使用了 R-Drop，权重系数为 1.0。

表中五组使用同一套训练参数。随机种子为 11711，最大序列长度为 128，
分类头 Dropout 为 0.3。AdamW 学习率为 2e-5，权重衰减为 0.01。
训练每批 8 条，梯度累积 1 步，评估每批 64 条。使用 CUDA 和 FP16，关闭梯度检查点。

## M6 · GPT-2 Medium 的部分微调

M6 从 GPT-2 Medium 原始预训练权重开始。Attention Pooling 将有效词元汇聚成 1,024 维向量，
再由 MLP（1,024 → 256 → 5）预测情感等级。训练使用交叉熵和 R-Drop，权重系数为 1.0。
每轮结束后关闭 Dropout，用同一份权重评估训练集和验证集。下表来自原始服务器运行记录，Loss 仅含交叉熵。

| 轮次 | 数据集 | 正确数 / 样本数 | Loss | Accuracy | Macro-F1 | MAE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 第 4 轮（最佳） | 训练集 | 6,021 / 8,544 | 0.7560 | 70.47% | 0.6919 | 0.3161 |
| 第 4 轮（最佳） | 验证集 | 584 / 1,101 | 1.0958 | **53.04%** | 0.5190 | 0.5713 |
| 第 15 轮 | 训练集 | 8,537 / 8,544 | 0.0062 | 99.92% | 0.9991 | 0.0008 |
| 第 15 轮 | 验证集 | 535 / 1,101 | 2.5726 | 48.59% | 0.4760 | 0.6104 |

训练共 15 轮，未启用早停。验证集准确率在第 4 轮达到最高值，之后训练准确率继续上升，
到第 15 轮验证集少答对 49 条，出现明显过拟合。按验证集准确率选出的 `best.pt` 对应第 4 轮。
M6 与前五组 Small 实验的主干规模、可训练层数和训练轮数均有差异，不能据此单独判断 R-Drop 的贡献。

### 复现 M6

按下节准备环境和 SST-5 数据。将 [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium)
的原始权重、配置及分词文件放在 `pretrained/gpt2-medium/`，文件名与下节 Small 示例相同。
确认权重对应 24 层、隐藏维度 1,024、16 个注意力头。在分配到的单张 CUDA 设备上，从仓库根目录运行

```bash
python classifier.py --config configs/m6.yaml
```

- 冻结词嵌入、位置嵌入和前 15 个 Transformer 块的参数，更新最后 9 个块、末端 LayerNorm、池化层和分类头。
  模型共 355,087,877 个参数，其中 113,632,773 个参与训练。
  `keep_frozen_dropout: true` 让冻结部分在训练时也采样 Dropout 掩码。分类头前的 Dropout 为 0.3。
- 随机种子为 11711，最大长度为 128。每批 2 条，梯度累积 4 步，有效批量为 8，评估每批 8 条。
  AdamW 使用固定学习率 2e-5 和权重衰减 0.01。开启 FP16，关闭梯度检查点、预热、学习率调度及 AP-OOD。
- `cuda:0` 指进程可见的第一张卡。最佳模型、日志、逐轮指标和曲线写入 `outputs/sst_medium_m6/`。
  重复训练前请在 YAML 中设置新的输出目录。测试集不参与训练和选模。

## 环境和文件

在仓库根目录执行以下命令。环境使用 Python 3.11 和 PyTorch 2.7.1。

```bash
conda env create -f env.yml
conda activate cs224n_dfp
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

训练设备默认自动选择 CUDA 或 CPU。使用 CUDA 时需安装与显卡匹配的 PyTorch 构建。
训练、验证、预测和本地权重路径都在所选 YAML 的 `paths` 中设置。

```text
data/
  ids-sst-train.csv
  ids-sst-dev.csv
  ids-sst-test-student.csv
pretrained/gpt2/
  config.json
  model.safetensors
  vocab.json
  merges.txt
  tokenizer_config.json
```

SST 文件沿用课程的 UTF-8 TSV 格式。训练集和验证集需要 `id`、`sentence` 和 `sentiment` 列，
标签从 0 到 4。预测文件只需 `id` 和 `sentence`。仓库自带的学生测试集与项目的最终混合测试集分开使用。

将单独获得的 [GPT-2 Small](https://huggingface.co/openai-community/gpt2) 原始权重和分词文件放在上面的本地目录。
同格式的 `pytorch_model.bin` 也可使用。程序从权重配置读取模型尺寸，把合并的 Q、K、V
拆开并转置各投影矩阵。前向计算由本仓库的 GPT-2 完成。预训练文件和训练输出应留在本地。

如果本地已有 `docs/gpt2.zip`，可以在 PowerShell 中解压到配置所用的目录。

```powershell
New-Item -ItemType Directory -Force pretrained | Out-Null
Expand-Archive -LiteralPath docs/gpt2.zip -DestinationPath pretrained
```

切换 `model.size` 可选择 `small`、`medium`、`large` 或 `xl`。把对应尺寸的权重、`config.json` 和分词文件
放到 `paths.pretrained_by_size` 下该尺寸对应的目录。已有 YAML 可以继续使用单一的 `paths.pretrained`。

## 实现检查

```bash
python optimizer_test.py
python -m unittest discover -s tests -v
python sanity_check.py
```

前两项无需下载权重。单元测试使用随机初始化的小模型和合成文本，检查因果遮罩、填充、
参数映射、池化权重、MLP 结构、CORAL 阈值和解码、R-Drop 的双向 KL 与梯度、
训练和评估的前向次数、冻结主干、梯度累积、输出保护和预测。
最后一项使用本地 GPT-2 Small，将有效词元的隐藏状态与 Transformers 的参考实现比较。

## SST-5 训练与预测

在 `configs/experiment.yaml` 中选择池化方式、分类头、损失函数、R-Drop 开关和独立输出目录。每次对照实验仅改变一个模型组件。

| 方案 | `model.pooling` | `model.classifier` | `model.loss` | `model.use_rdrop` | `paths.output` |
| --- | --- | --- | --- | --- | --- |
| Baseline | `last_token` | `linear` | `ce` | `false` | `outputs/sst` |
| Attention Pooling + Linear | `attention` | `linear` | `ce` | `false` | `outputs/sst_attention` |
| Attention Pooling + MLP | `attention` | `mlp` | `ce` | `false` | `outputs/sst_attention_mlp` |
| Attention Pooling + MLP + CORAL | `attention` | `mlp` | `coral` | `false` | `outputs/sst_attention_mlp_coral` |
| Attention Pooling + MLP + CORAL + R-Drop | `attention` | `mlp` | `coral` | `true` | `outputs/sst_attention_mlp_coral_rdrop` |

[注意力池化层](modules/attention_pooling.py)使用独立的可学习向量对最终隐藏层的每个词元打分，
屏蔽填充位置后通过 Softmax 归一化，再对有效词元加权求和。向量初始化为零，因此初始表示为
所有有效词元的均值。GPT-2 Small 的分类分支由此增加 768 个参数。

将 `model.pooling` 改为 `heinsen` 即可使用 [Heinsen Routing](https://arxiv.org/abs/2211.11754)。本项目按论文的
Algorithm 1 使用共享词元变换、带填充掩码的迭代路由，并把输出胶囊投影回 GPT-2 隐层宽度。
`routing_iterations`、`routing_num_capsules` 和 `routing_dim` 分别控制迭代次数、胶囊个数与每个胶囊的宽度。
池化后的向量仍可搭配线性或 MLP 分类头、CE 或 CORAL，并支持 R-Drop。

两个分类头都在池化后应用一次 `model.dropout`。线性头直接使用池化后的向量。
MLP 头先将池化向量映射到 `model.mlp_hidden_size` 指定的正整数宽度，再经过 GELU 和输出层。
本次宽度为 256，Dropout 为 0.3。切回 `linear` 时会忽略隐藏层宽度，旧配置仍可直接使用。

### 输出与解码

Small 的 MLP 实验使用 `Linear(768, 256) → GELU` 隐藏层。切换 `model.loss` 时，程序同时切换输出层、训练目标和解码方式。
包含输出层在内，CE 和 CORAL 的 MLP 分类头分别有 198,149 和 197,124 个可训练参数。

- `ce` 使用五个类别分数和交叉熵，预测分数最高的类别。
- `coral` 使用[序数回归输出层](modules/coral.py)，将一个共享分数与四个降序排列的偏置相加。
  四个输出依次对应等级是否大于 0、1、2、3。例如等级 2 的训练目标是 `[1, 1, 0, 0]`。
  训练时对每个样本的四项二元交叉熵求和，再对样本取平均。预测时统计严格大于 0 的 logits 个数，
  等价于统计严格超过 0.5 的累计概率个数，得到 0–4 的等级。

### R-Drop 训练与评估

第五组沿用第四组的 CORAL 模型和超参数，设置 `model.use_rdrop` 为 `true`，使用独立的输出目录。
训练时对同一批样本做两次前向传播，共享模型参数，每次独立采样 Dropout 掩码。
两次任务损失取平均，加上 `model.rdrop_alpha` 乘以[对称 KL 散度](modules/rdrop.py)。
两次前向都参与反向传播，有效批量保持不变。

- CORAL 对每个阈值分别计算两次预测之间的双向 KL，取两个方向的平均值后对四个阈值求和。每个阈值对应一个伯努利分布。
- CE 路径对五类 Softmax 分布计算对称 KL。Small 的三组 CE 实验均关闭 R-Drop，M6 开启 R-Drop。
- `model.rdrop_alpha` 必须是有限的非负数。本次取 1.0。设为 0 时仍执行两次前向。
  要恢复单次前向训练，请将 `model.use_rdrop` 设为 `false`。

启用 R-Drop 后，`metrics.csv` 额外记录训练过程中按样本平均的三个量。下表以 Small 的第五组实验为例。

| 字段 | 含义 | 第 5 轮 |
| --- | --- | ---: |
| `online_task_loss` | 两次前向的平均任务损失 | 1.170222 |
| `online_symmetric_kl` | 对称 KL 散度 | 0.042646 |
| `online_objective` | `online_task_loss + rdrop_alpha × online_symmetric_kl` | 1.212868 |

这些值来自开启 Dropout 且模型权重不断更新的训练过程。轮末评估和预测均关闭 Dropout，每批只做一次前向传播。
`train_loss` 和 `dev_loss` 使用同一份轮末权重，仅计算任务损失。

### 运行实验

**开始新训练前，请检查 `paths.output`。** 如果目录中已有同名模型、训练日志或指标文件，
训练入口会在写入前停止。为新实验指定一个空目录即可保留已有结果。

默认设置做五轮全量微调，每批 2 条、累积 4 步，评估每批 16 条，启用梯度检查点和 CUDA FP16。
`training.seed` 默认取 `11711`，运行入口设置 Python、NumPy 和 PyTorch 的随机种子。
若沿用现有 Python 环境，先运行 `python -m pip install "matplotlib>=3.8"` 以生成曲线。

`training.scheduler` 默认是 `none`，全程使用 `training.learning_rate`，旧配置可直接使用。
选择 `linear` 或 `cosine` 可启用线性衰减或余弦衰减。将 `training.warmup_ratio` 设为 `0.1` 时，
学习率在前约 10% 的计划优化器更新中从 0 线性升到 `training.learning_rate`，随后按所选策略衰减。
将比例设为 `0` 可直接开始衰减。计划更新次数按每轮梯度累积后的批次数计算，包含轮末不足一组的批次。
只有成功执行的优化器更新会推进调度，AMP 跳过更新时保持学习率。`train.log` 中的 `next LR` 是下次更新的学习率，
`metrics.csv` 中的 `learning_rate` 是本轮最后一次成功更新用到的学习率。

`training.eval_every_updates` 可在每隔指定次数的成功参数更新后评估 dev。例如设为 `1000`，梯度累积
和 FP16 溢出跳过的步数都不会被算作额外更新。默认 `0` 只在轮末验证。轮内结果写入 `train.log`，
和轮末结果一起按 dev Accuracy 选择 `best.pt`。轮末仍记录完整的 train/dev 指标和曲线。

情感训练可用 `training.word_shuffle_prob` 启用在线词序增强，默认 `0.0`。例如设为 `0.2`，
每轮会对约 20% 的原句尝试生成一个同标签副本。原句仍参与训练，被增强样本的监督损失取原句与副本的平均值。
`training.word_shuffle_span` 控制每次最多打乱几个连续词（默认 `4`）。只在标点划分的片段内打乱，
并跳过含常见否定或转折词的片段。日志记录实际增强数量。训练文件仍提供未打乱的文本，
验证、预测和 AP-OOD 拟合使用原文。

训练仅使用训练集和验证集。
每轮结束后关闭 Dropout，在同一个模型上重新计算两个完整数据集的平均损失、
Accuracy、五类 Macro-F1 和 MAE。

```bash
python classifier.py --config configs/experiment.yaml
```

要导出预测，请确保 `paths.output` 指向已有检查点的目录，并准备好 `paths.test` 指定的文件。
模型尺寸、最大长度、池化、分类头和损失配置需匹配检查点。使用 MLP 或 Heinsen 时也需匹配对应参数。

```bash
python classifier.py --config configs/experiment.yaml --predict
```

用同一份配置导出验证集预测错的样本。报告写在验证集预测文件旁边，默认名为
`dev-predictions-errors.csv`，包括样本 ID、原文、预测等级、真实等级和错误类型。

```bash
python evaluate_dev.py --config configs/experiment.yaml
```

从同一情感检查点导出全部验证样本的五分类结果和分数。这个入口只读取 dev，即使 YAML 启用了 AP-OOD，
也会直接使用情感分类头。报告默认为 `<paths.output>/dev-logits.csv`，包括原文、真实等级和预测等级。
CE 输出原始 `logit_0`–`logit_4`，CORAL 输出由累积概率转成的 `log_prob_0`–`log_prob_4`。

```bash
python export_dev_logits.py --config configs/experiment.yaml
```

`model.fine_tune_mode` 控制 SST-5 微调时的参数范围。

| 模式 | 可训练部分 |
| --- | --- |
| `full-model`（默认） | GPT-2 主干、池化层和分类头 |
| `last-linear-layer` | 池化层和分类头。GPT-2 主干全冻结 |
| `last-n-layers` | GPT-2 最后 `trainable_last_n_layers` 个 Transformer 块、末端 LayerNorm、池化层和分类头 |

部分冻结时，词嵌入、位置嵌入和前面的 Transformer 块保持冻结，冻结部分的 Dropout 默认关闭。
在 `last-n-layers` 模式下，设定 `model.keep_frozen_dropout: true` 可在训练期间保留这部分 Dropout。
这一选项不改变可训练参数的范围。评估和预测时所有 Dropout 均关闭。
层数至少为 1，最多为所用 GPT-2 的实际层数。下面的配置在 GPT-2 Small 上解冻最后 4 个块。

```yaml
model:
  fine_tune_mode: last-n-layers
  trainable_last_n_layers: 4
```

每次更新的有效批量为 `batch_size × gradient_accumulation_steps`，评估使用单独的 `eval_batch_size`。
FP16 只在 CUDA 训练时启用。预测命令使用已保存的最佳模型，输出验证集和测试集的制表符分隔文件。

训练入口将以下文件保存到 `paths.output` 指定的本地目录。

| 实验目录下的文件 | 内容 |
| --- | --- |
| `best.pt` | GPT-2 主干、所用池化层、分类头、优化器状态、配置、最佳轮次及其指标。启用调度时另存调度器状态 |
| `train.log` | 训练配置、设备、批次进度、混合精度缩放系数、每轮指标和保存记录 |
| `metrics.csv` | 每轮训练和验证的 Loss、Accuracy、Macro-F1、MAE，以及学习率、耗时、GPU 峰值显存与更新次数。启用 R-Drop 时另记三项训练过程指标 |
| `loss_curve.png` / `accuracy_curve.png` | 每轮重新绘制训练集和验证集曲线 |
| `run_config.json` | 本次实际使用的配置，包含解析后的权重路径和随机种子 |

## 逐词元特征接口

默认前向传播返回 logits。指定 `return_features=True` 可同时取得池化前的 GPT-2 逐词元特征。
两种输出方式都使用 `model.decode` 获取情感等级。

```python
features = model(input_ids, attention_mask, return_features=True)
logits = features["logits"]               # CORAL [batch, 4]，CE [batch, 5]
predictions = model.decode(logits)        # [batch]，每项为 0–4
tokens = features["last_hidden_state"]    # [batch, length, hidden_size]
last_token = features["last_token"]       # [batch, hidden_size]
```

## 用烂番茄影评做自监督预训练

从仓库根目录运行。语料脚本读取 Kaggle 的 [Rotten Tomatoes Movies and Critic Reviews](https://www.kaggle.com/datasets/stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset)，默认只用电影上映日期和评论日期均为 2015 年及以后的评论，清理重复文本，并过滤与原始 SST-5 dev/test 共享的长片段或相同文本。混合测试集可以通过 `--heldout data/sst-mixed-test.tsv` 一并过滤。

```bash
python -m pip install kaggle
python prepare_rotten_tomatoes.py --download
python pretrain_reviews.py --config configs/rotten_tomatoes_ssl.yaml
python classifier.py --config configs/rotten_tomatoes_ssl.yaml
```

下载使用容器里已配置的 Kaggle CLI 凭据（如该下载需要登录）。如果已手动下载，把解压后的
`rotten_tomatoes_movies.csv` 和 `rotten_tomatoes_critic_reviews.csv` 放进
`data/rotten_tomatoes/raw/`，运行 `python prepare_rotten_tomatoes.py` 即可。清洗语料写入 `data/rotten_tomatoes/clean_reviews.txt`。

配置默认使用 GPT-2 Small，先在最多 200 万 GPT-2 token 的烂番茄文本上训练一轮，再用已有的
`data/ids-sst-train-phrases-imdb.csv` 做 SST-5 五分类。下游训练会从同一 `paths.output` 的
`self_supervised/backbone.pt` 初始化主干，并保存自己的 `best.pt`。对照已有 Small 基线时，把配置里的微调参数和评估集设为与基线一致。

- `self_supervised.method: dapt` 使用因果语言模型的下一个 token 损失。
- `self_supervised.method: contrastive` 使用同一句影评的两次独立 dropout 前向作为正对，其他影评作为同批负样本。显存允许时可增大该阶段的 `batch_size`。

切换目标时复制 YAML，修改 `method` 和 `paths.output`，然后重新运行预训练和分类训练。已有分类配置可以只添加
`self_supervised` 块并指定新输出目录，保留原有的分类训练设置。

### SST-5 有序辅助损失、连续分数和双向上下文

以下配置可以独立开启，也可以合用两个辅助损失。五分类主损失保持 `model.loss: ce`，预测使用五分类 logits 的 argmax。训练中的 EMD² 对四个等级边界的累积概率误差平方求和。回归头和分类头共享池化表示，回归头用 Sigmoid 预测 `[0, 1]` 的连续分数，并以 MSE 监督原句。验证 loss 仍是五分类 CE，方便和已有实验对比。

```yaml
auxiliary_losses:
  ordinal_weight: 0.3           # 设为 0 关闭 EMD²
  intensity_weight: 1.0         # 设为 0 关闭连续分数回归
  intensity_scores: data/sst-train-intensity.csv
  intensity_hidden_size: 128

bidirectional_encoder:
  enabled: false                # 独立消融时开启
  num_layers: 1
  num_heads: 8
  intermediate_size: 1536
  dropout: 0.1
```

双向层位于 GPT-2 token 输出和池化之间，宽度取自 GPT-2，注意力屏蔽 padding。可用 `training.init_from` 从已有五分类 CE 检查点初始化并新增回归头或双向层。给新实验指定独立的 `paths.output`。旧配置默认关闭这些扩展。

连续分数来自 [Stanford Sentiment Treebank](https://aclanthology.org/D13-1170/) 原始发布文件中的 `sentiment_labels.txt`。可从 [固定版本的公开镜像](https://github.com/333caowei/extract-stanfordSentimentTreebank/tree/1d1246888b02d5e2e03731b4ba67906113c8e601/stanfordSentimentTreebank) 获取 `datasetSentences.txt`、`datasetSplit.txt`、`dictionary.txt` 和 `sentiment_labels.txt`。脚本只匹配原始训练划分，并检查文本覆盖和五分类标签一致性。

```bash
python prepare_sst_intensity.py --original /path/to/stanfordSentimentTreebank
```

### 混合数据训练后用原始 SST-5 短训

混合数据训练完成后，在新的 YAML 中将 `training.init_from` 指向该轮最佳的 `best.pt`，将 `paths.train`
设为 `data/ids-sst-train.csv`，并使用新的 `paths.output`。模型配置应和源检查点兼容。短训会加载
原来的主干、池化层和分类头，重新创建优化器与调度器。自监督训练和整模型初始化一次只选一种。

如果第一阶段使用默认的 `configs/rotten_tomatoes_ssl.yaml`，可以直接运行下面的配置。默认学习率为
`5e-6`，训练 2 轮，并在短训目录中按 SST-5 dev Accuracy 保存新的 `best.pt`。

```bash
python classifier.py --config configs/rotten_tomatoes_sst_short.yaml
```

## AP-OOD 训练与预测

先完成 SST-5 微调并生成 `best.pt`，然后在配置中开启 `ap_ood.enabled`。`ap_ood.aux_train` 可以列出多个辅助训练文件。
支持带 `sentence` 列的 CSV 和 TSV，或每行一个样本的 TXT。空列表或 `aux_weight: 0` 使用仅 ID 的训练目标。
AUX 应单独划分，使用最终测试集之外的数据。每轮以 SST-5 训练集为单位，每个 ID 批次最多搭配一个打乱后的 AUX 批次。

```powershell
python classifier.py --config configs/experiment.yaml --fit-ood
python classifier.py --config configs/experiment.yaml --predict
```

检测器冻结分类模型，以 GPT-2 最后一层逐词元特征为输入，使用独立的多头、多查询点积池化。
训练后用 SST-5 训练集拟合 ID 参考值。`threshold: null` 时在 SST-5 验证集上按 `id_acceptance` 校准阈值，
也可在 YAML 中指定阈值。预测时分数大于阈值的样本输出 `-1`，其余保留情感等级 `0–4`。
这一流程采用论文的距离、ID 正则化目标和 AUX 损失。阈值校准是针对本项目的决策步骤。
[AP-OOD 论文 §2 与附录 C](https://arxiv.org/html/2602.06031v1#S2)

输出保存在 `paths.output` 下的 `ap_ood.output` 子目录，含 `detector.pt`、`training.csv`、配置和预测文件。
检测器绑定对应的 SST-5 检查点，重新训练检测器时请指定新的子目录。若使用独立混合测试文件，可将其设为
`paths.test`。测试文件支持带 `id` 和 `sentence` 列的逗号或制表符分隔格式。

## AP-OOD 与中性分类级联

`configs/neutral_cascade.yaml` 的 `sentiment_config` 指向实际训练 GPT-2 Small 五分类 CE 检查点的配置。
级联继承其训练、验证、测试和 tokenizer 设置。`sentiment_classes: 5` 使用五分类主模型，
已有对应的 `best.pt` 和 `detector.pt` 时可直接训练中性模型。`sentiment_classes: 4` 训练
单独的非中性头，只在训练和验证这个头时跳过原标签 `2`，并把 `0、1、3、4` 映射成四个内部索引。
中性二分类和 AP-OOD 在两种模式下都继续使用包含中性的原训练集和验证集。

四分类模式的主模型、检测器、中性模型和预测各自写入 `<output>/four-class/`，与五分类模式分开。
首次切到四分类时按下面顺序训练，之后可以复用四分类模式下的检查点。若源 YAML 配置了
`training.init_from`，四分类头会从该五分类检查点摘取四个对应输出；若配置了 `self_supervised`，
则加载该实验已有的自监督主干。

```bash
python neutral_cascade.py --config configs/neutral_cascade.yaml --train-sentiment
python neutral_cascade.py --config configs/neutral_cascade.yaml --fit-ood
python neutral_cascade.py --config configs/neutral_cascade.yaml --train-neutral
```

中性模型复用五分类检查点的 GPT-2 与池化权重，用新的二分类头训练。`paths.train` 的全部样本保留，
原标签 `2` 映射为中性，`0、1、3、4` 映射为非中性。中性检查点写到级联输出目录的
`neutral/best.pt`，按二分类 dev Macro-F1 选择。配置中 `ood_dev` 指向独立的 OOD 验证集，
`neutral.threshold` 控制中性决策，默认 `0.5`。

```bash
python neutral_cascade.py --config configs/neutral_cascade.yaml --validate-ood
python neutral_cascade.py --config configs/neutral_cascade.yaml --validate
python neutral_cascade.py --config configs/neutral_cascade.yaml --predict
```

AP-OOD 拒绝样本直接输出 `-1`。通过的样本才送入中性模型；达到中性阈值输出 `2`，其余从
主模型对应 `0、1、3、4` 的 logits 中取最大值。无论主模型是四输出还是五输出，级联最终仍输出 `-1` 或 `0–4`。
`--validate` 比较 AP-OOD 加主模型与完整级联的 dev Accuracy，`--predict` 只读取测试集。
各自输出的 `dev-predictions.csv` 和
`test-predictions.csv` 写入级联输出目录，沿用 Tab 分隔的提交格式。

## Original CS 224N Default Final Project: Build GPT-2

This is the default final project for the Stanford CS 224N class. Please refer to the project handout on the course
website for detailed instructions and an overview of the codebase.

This project comprises two parts. In the first part, you will implement some important components of the GPT-2 model to
better understand its architecture.
In the second part, you will use the token embeddings produced by your GPT-2 model on two downstream tasks: paraphrase
detection and sonnet generation. You will implement extensions to improve your model's performance on these tasks.

In broad strokes, Part 1 of this project targets:

* modules/attention.py: Missing code blocks.
* modules/gpt2_layer.py: Missing code blocks.
* models/gpt2.py: Missing code blocks.
* classifier.py: Missing code blocks.
* optimizer.py: Missing code blocks.

To test Part 1, you will run:

* `optimizer_test.py`: To test your implementation of `optimizer.py`.
* `sanity_check.py`: To test your implementation of GPT models.
* `classifier.py` : To perform sentiment classification using your models.

In Part 2 of this project, you will use GPT2 (via cloze-style classification) detect if one sentence is a paraphrase of 
another as well as generate sonnets via autoregressive language modeling.  

To test Part 2, you will run:

* `paraphrase_detection.py`: To perform paraphrase detection. 
* `sonnet_generation.py`: To perform sonnet generation.

Important: Adjust training hyperparameters, particularly batch size, according to your GPU's specifications to optimize performance and prevent out-of-memory errors.

## Pre-testing instructions

While there are missing code blocks that you need to implement in both of these files, the main focus of this second 
part are the extensions: how you modify your GPT2 model to improve its ability to determine if one sentence is a 
paraphrase of another as well as its ability to generate sonnets. 

## Setup instructions

Follow `setup.sh` to properly setup a conda environment and install dependencies.

## Acknowledgement

This project is adapted from a prior year's CS 224N
project [Implement BERT](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1246/project/default-final-project-handout-minbert-spr2024-updated.pdf)
.

Parts of the code are from the [`transformers`](https://github.com/huggingface/transformers)
library ([Apache License 2.0](./LICENSE)).
