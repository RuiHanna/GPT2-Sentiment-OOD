# GPT-2 电影评论五级情感分类 · SST-5 Baseline

项目基于 CS224N 起始代码实现 GPT-2 Small、AdamW 和 SST-5 线性分类头。
分类模型取最后一个有效词元的隐藏状态，经过 Dropout 和线性层得到五类 logits。
训练使用交叉熵。Attention Pooling、MLP、CORAL、R-Drop 和 AP-OOD 留到后续阶段。

## Baseline 实验结果

用本地 GPT-2 Small 权重初始化，训练 5 轮。按验证集 Accuracy 选出**第 2 轮**的模型。
下表是重新加载该检查点后，在完整训练集和验证集上的复核结果。两组指标来自同一轮，
测试集未参与训练和选模。

| 数据集 | 样本数 | 正确数 | 平均交叉熵 | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练集 | 8,544 | 5,356 | 0.9154 | 62.69% | 0.6111 |
| 验证集 | 1,101 | 559 | 1.1402 | **50.77%** | **0.4907** |

本次采用 [统一配置](configs/experiment.yaml) 全量微调，随机种子为 11711。
最大序列长度为 128，分类头 Dropout 为 0.3。AdamW 学习率为 2e-5，权重衰减为 0.01。
训练每批 8 条，梯度累积 1 步，评估每批 64 条。使用 CUDA 和 FP16，关闭梯度检查点。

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
参数映射、反向传播、冻结主干、梯度累积和预测。最后一项使用本地 GPT-2 Small，
将有效词元的隐藏状态与 Transformers 的参考实现比较。

## 训练和预测

通过检查后，用同一个入口分别执行训练和预测。训练仅使用训练集和验证集。
每轮结束后关闭 Dropout，在同一个模型上重新计算两个完整数据集的每样本平均交叉熵、
Accuracy 和五类 Macro-F1。验证集 Accuracy 最高的轮次为最佳轮次，并列时保留最早的一轮。

**再次训练前请先检查 `paths.output`。** 这一版训练入口会重写同名日志和指标文件，
并在保存最佳模型时替换同名检查点。为保留已有结果，请在 YAML 中为新实验指定空目录。

以下命令启动训练并逐轮验证。

```bash
python classifier.py --config configs/experiment.yaml
```

如需预测，请确认 `paths.output` 指向已有的检查点目录，`max_length` 与训练时一致，
并已准备好 `paths.test` 指定的文件。以下命令加载最佳模型并导出验证集和测试集预测。

```bash
python classifier.py --config configs/experiment.yaml --predict
```

在 YAML 中将 `fine_tune_mode` 设为 `full-model` 可微调整个模型，设为 `last-linear-layer` 可冻结主干。
每次更新的有效批量为 `batch_size × gradient_accumulation_steps`，评估使用单独的 `eval_batch_size`。
FP16 只在 CUDA 训练时启用。预测文件采用制表符分隔，情感标签为 0–4。
所有训练输出均保存在 `paths.output` 指定的本地目录。

| 默认文件 | 内容 |
| --- | --- |
| `outputs/sst/best.pt` | 自实现 GPT-2 主干、线性分类头、优化器状态、配置、最佳轮次及其指标 |
| `outputs/sst/train.log` | 训练配置、设备、批次进度、混合精度缩放系数、每轮指标和保存记录 |
| `outputs/sst/metrics.csv` | 每轮训练集和验证集的三项指标，以及累计完成的优化器更新次数 |

## 逐词元特征接口

默认前向传播返回五类 logits。传入 `return_features=True` 时，一次前向传播还可取出
GPT-2 最后一层的完整词元表示。后续 OOD 分支可将 `last_hidden_state` 与原始
`attention_mask` 一起传给自己的池化层，忽略掩码为 0 的填充位置。

```python
features = model(input_ids, attention_mask, return_features=True)
logits = features["logits"]                     # [batch, 5]
tokens = features["last_hidden_state"]          # [batch, length, 768]
last_token = features["last_token"]             # [batch, 768]
```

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
