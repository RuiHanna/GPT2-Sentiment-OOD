# GPT-2 电影评论五级情感分类

项目基于 CS224N 起始代码实现 GPT-2 Small、AdamW 和 SST-5 情感分类。
模型可选择最后一个有效词元或独立的注意力池化层，再用线性或 MLP 分类头预测情感等级。
支持普通交叉熵（CE）和 CORAL 序数回归，两种目标均可启用 R-Drop。AP-OOD 使用独立分支。

## 环境和文件

在仓库根目录执行以下命令。环境使用 Python 3.11 和 PyTorch 2.7.1。

```bash
conda env create -f env.yml
conda activate cs224n_dfp
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

训练设备默认自动选择 CUDA 或 CPU。使用 CUDA 时需安装与显卡匹配的 PyTorch 构建。
训练、验证、预测和本地权重路径都在 [configs/experiment.yaml](configs/experiment.yaml) 中设置。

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

## 实现检查

```bash
python optimizer_test.py
python -m unittest discover -s tests -v
python sanity_check.py
```

前两项无需下载权重。单元测试使用随机初始化的小模型和合成文本，检查因果遮罩、填充、
参数映射、池化权重、序数标签与解码、R-Drop 双向 KL 和梯度、梯度累积、输出保护和预测。最后一项使用本地 GPT-2 Small，
将有效词元的隐藏状态与 Transformers 的参考实现比较。

## SST-5 训练与预测

在同一份 YAML 中选择池化方式、分类头、损失函数和独立输出目录。每次对照实验仅改变一个模型组件。

| 方案 | `model.pooling` | `model.classifier` | `model.loss` | `model.use_rdrop` | 本次实验目录 |
| --- | --- | --- | --- | --- | --- |
| Baseline | `last_token` | `linear` | `ce` | `false` | `outputs/sst` |
| Attention Pooling | `attention` | `linear` | `ce` | `false` | `outputs/sst_attention` |
| Attention Pooling + MLP | `attention` | `mlp` | `ce` | `false` | `outputs/sst_attention_mlp` |
| Attention Pooling + MLP + CORAL | `attention` | `mlp` | `coral` | `false` | `outputs/sst_attention_mlp_coral` |
| Attention Pooling + MLP + CORAL + R-Drop | `attention` | `mlp` | `coral` | `true` | `outputs/sst_attention_mlp_coral_rdrop` |

五组实验均从同一份预训练权重开始。注意力池化使用独立的可学习向量对最终隐藏层的每个词元打分，
屏蔽填充位置后通过 Softmax 归一化，再对有效词元加权求和。向量初始化为零，因此初始表示为
所有有效词元的均值。GPT-2 Small 的分类分支由此增加 768 个参数，与后续 OOD 分支不共享池化参数。

两个分类头都在池化后应用一次 `model.dropout`。线性头直接使用池化后的向量。
MLP 头先将 768 维向量映射到 `model.mlp_hidden_size` 指定的正整数宽度，再经过 GELU 和输出层。
本次宽度为 256，Dropout 为 0.3。切回 `linear` 时会忽略隐藏层宽度，旧配置仍可直接使用。

### 序数回归与评估

`model.loss: ce` 对五个类别使用交叉熵，取分数最高的类别。
`model.loss: coral` 保留五级标签，将输出改为四个判断，依次预测等级是否大于 0、1、2、3。
例如，等级 2 的训练目标为 `[1, 1, 0, 0]`。[CORAL 输出层](modules/coral.py)使用一个共享分数和
四个有序偏置。初始化时，共享分数为零的样本在五个等级上具有等概率。推理时使用
`model.decode(logits)` 统计超过 0.5 的累计概率个数，得到 0–4 的预测。

CORAL Loss 对每个样本的四项二元交叉熵求和，再对样本取平均。它与 CE 的数值尺度不同。
横向比较使用 Accuracy、五类 Macro-F1 和 MAE。MAE 为预测等级与真实等级之差的绝对值的平均数，
越小越好。两种模型均按验证集 Accuracy 最高选模，并列时保留最早的一轮。

### R-Drop

将 `model.use_rdrop` 设为 `true` 后，训练对同一批样本做两次前向传播，分别随机采样 Dropout 掩码。
两次任务损失取平均，再加上 `model.rdrop_alpha` 乘以[双向 KL 散度的平均值](modules/rdrop.py)。
系数必须是有限的非负数，本次沿用 1.0。两次前向共享参数，均参与反向传播，有效批量保持不变。
设为 `false` 时仅执行一次前向传播。验证和预测始终关闭 Dropout，每批仅前向一次。

- CORAL 分别对四个超过阈值的概率计算伯努利分布的双向 KL，再对四项求和，与任务损失的归约方式一致。
- CE 对五个类别的 Softmax 概率分布计算双向 KL。

启用 R-Drop 后，`metrics.csv` 还会记录每轮训练期间按样本平均的任务损失 `online_task_loss`、
双向 KL 均值 `online_symmetric_kl` 和联合损失 `online_objective`。
`train_loss` 和 `dev_loss` 始终使用轮末权重，仅计算关闭 Dropout 后的任务损失，便于跨组对照。

### 运行实验

训练仅使用训练集和验证集。每轮结束后关闭 Dropout，在同一组权重上重新评估两个完整数据集。
预测使用独立命令，需选择与检查点一致的池化、分类头、损失函数和最大序列长度。

```bash
python classifier.py --config configs/experiment.yaml
python classifier.py --config configs/experiment.yaml --predict
```

在 YAML 中将 `fine_tune_mode` 设为 `full-model` 可微调整个模型，设为 `last-linear-layer` 可冻结主干。
每次更新的有效批量为 `batch_size × gradient_accumulation_steps`，评估使用单独的 `eval_batch_size`。
FP16 只在 CUDA 训练时启用。预测命令使用已保存的最佳模型，输出验证集和测试集的制表符分隔文件。
当前模型只输出 0–4，不做分布外拒识。

训练输出保存在 `paths.output` 指定的本地目录。如果其中已有模型、训练日志或指标文件，训练入口会停止，
请为新实验选择新目录。对已保存模型运行预测时，使用与其对应的配置快照，例如
`python classifier.py --config outputs/sst/experiment.yaml --predict`。

| 实验目录下的文件 | 内容 |
| --- | --- |
| `best.pt` | GPT-2 主干、所用池化层和分类头、优化器状态、配置、最佳轮次及其指标 |
| `train.log` | 训练配置、设备、批次进度、混合精度缩放系数、每轮指标和保存记录 |
| `metrics.csv` | 每轮训练集和验证集的 Loss、Accuracy、Macro-F1、MAE，以及累计完成的优化器更新次数。早期 CE 日志未记录 MAE |

调用 `model(input_ids, attention_mask, return_features=True)` 可同时获得 `logits`、
`last_hidden_state`（批量大小 × 序列长度 × 隐藏维度）和 `last_token`。
后续 OOD 模块可直接使用完整特征和原始 `attention_mask`。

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
