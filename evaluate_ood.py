"""根据原始 SST 测试集中的文本判断混合测试集样本是否为 OOD。

只用于评估已有预测，不需要模型、GPU 或第三方 Python 库。
从项目根目录运行：python evaluate_ood.py
在预测文件旁生成 <预测文件名>-ood-errors.csv，记录 OOD 漏检（FN）和误检（FP）。
"""

# ==================== 修改这里的三个文件路径 ====================
PREDICTION_PATH = "outputs/sst_small_attention_mlp_ce/ap-ood-quora-aux/test-predictions.csv"
MIXED_TEST_PATH = "data/sst-mixed-test.tsv"
SST_TEST_PATH = "data/ids-sst-test-student.csv"
# ===============================================================

import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def read_table(path, required_columns):
    """按表头自动识别逗号或制表符分隔的文件。"""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        delimiter = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        reader = csv.DictReader(f, delimiter=delimiter)
        if not set(required_columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} 缺少所需列 {required_columns}，实际表头为 {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} 没有数据")
    if any(not all(row.get(col) and row[col].strip() for col in required_columns) for row in rows):
        raise ValueError(f"{path} 存在缺失或空白的必需字段")
    return rows


def normalize(text):
    """忽略大小写、首尾空白和连续空白的差异。"""
    return " ".join(text.casefold().split())


def unique_ids(rows, name):
    ids = [row["id"].strip() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} 中存在重复 ID")
    return ids


def percentage(numerator, denominator):
    return f"{numerator / denominator:.2%}" if denominator else "不适用（分母为 0）"


def write_error_report(path, errors, *,
                       columns=("error_type", "id", "sentence", "Predicted_Sentiment")):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary_path = Path(directory) / path.name
        with temporary_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(errors)
        temporary_path.replace(path)


def evaluate(prediction_path, mixed_test_path, sst_test_path):
    original = read_table(sst_test_path, ["sentence"])
    mixed = read_table(mixed_test_path, ["id", "sentence"])
    predictions = read_table(prediction_path, ["id", "Predicted_Sentiment"])

    # 混合测试集的 ID 与原始 SST 的 ID 不同，需按照文本内容匹配。
    original_counts = Counter(normalize(row["sentence"]) for row in original)
    mixed_counts = Counter(normalize(row["sentence"]) for row in mixed)
    if original_counts - mixed_counts:
        missing = sum((original_counts - mixed_counts).values())
        raise ValueError(f"有 {missing} 条原始 SST 样本无法在混合测试集中匹配，无法可靠区分 ID/OOD")
    ambiguous = [s for s, count in original_counts.items() if mixed_counts[s] > count]
    if ambiguous:
        raise ValueError(f"有 {len(ambiguous)} 种文本同时可能对应原始样本及新增样本，无法可靠判断所属分布")

    mixed_ids = unique_ids(mixed, "混合测试集")
    prediction_ids = unique_ids(predictions, "预测文件")
    if set(mixed_ids) != set(prediction_ids):
        missing = len(set(mixed_ids) - set(prediction_ids))
        extra = len(set(prediction_ids) - set(mixed_ids))
        raise ValueError(f"预测 ID 与混合测试集不一致：缺少 {missing} 条，多余 {extra} 条")

    predicted = {}
    for sample_id, row in zip(prediction_ids, predictions):
        label = int(row["Predicted_Sentiment"].strip())
        if label not in {-1, 0, 1, 2, 3, 4}:
            raise ValueError(f"样本 {sample_id} 的预测标签非法：{label}")
        predicted[sample_id] = label

    # 以 OOD 为正类：真阳性 TP、假阴性 FN、假阳性 FP、真阴性 TN。
    tp = fn = fp = tn = 0
    errors = []
    for row, sample_id in zip(mixed, mixed_ids):
        sentence = row["sentence"]
        label = predicted[sample_id]
        true_ood = normalize(sentence) not in original_counts
        pred_ood = label == -1
        if true_ood:
            if pred_ood:
                tp += 1
            else:
                fn += 1
                errors.append(("FN", sample_id, sentence, label))
        elif pred_ood:
            fp += 1
            errors.append(("FP", sample_id, sentence, label))
        else:
            tn += 1

    n = len(mixed)
    assert tn + fp == len(original)
    prediction_file = Path(prediction_path)
    report_path = prediction_file.with_name(f"{prediction_file.stem}-ood-errors.csv")
    if report_path.resolve() in (Path(mixed_test_path).resolve(), Path(sst_test_path).resolve()):
        raise ValueError(f"错误样本报告路径与输入文件冲突：{report_path}")
    write_error_report(report_path, errors)

    print("=" * 60)
    print("测试集构成")
    print(f"混合测试集：{n} 条")
    print(f"正常影评 ID：{tn + fp} 条（{percentage(tn + fp, n)}）")
    print(f"分布外 OOD：{tp + fn} 条（{percentage(tp + fn, n)}）")
    print(f"预测为 -1：{tp + fp} 条（{percentage(tp + fp, n)}）")
    print("\nOOD 检测混淆矩阵（以 OOD 为正类）")
    print("真实类别       预测 ID    预测 OOD")
    print(f"ID             {tn:7d}    {fp:8d}")
    print(f"OOD            {fn:7d}    {tp:8d}")

    print("\n评估指标")
    print(f"整体 OOD 二分类准确率 Accuracy：{percentage(tp + tn, n)}")
    print(f"OOD 精确率 Precision：          {percentage(tp, tp + fp)}")
    print(f"OOD 召回率 Recall：             {percentage(tp, tp + fn)}")
    print(f"OOD F1：                        {percentage(2 * tp, 2 * tp + fp + fn)}")
    print(f"OOD 漏检率：                    {percentage(fn, tp + fn)}")
    print(f"ID 接受率：                     {percentage(tn, tn + fp)}")
    print(f"ID 误拒率：                     {percentage(fp, tn + fp)}")
    if tp + fn and tn + fp:
        balanced_accuracy = (tp / (tp + fn) + tn / (tn + fp)) / 2
        print(f"平衡准确率 Balanced Accuracy：  {balanced_accuracy:.2%}")
    print("=" * 60)
    print("以上是 OOD 检测指标。原始 SST 测试集没有情感真值标签，")
    print("因此无法仅凭这三个文件计算五分类情感准确率。")
    print(f"OOD 错误样本已保存：{report_path}（漏检 {fn} 条，误检 {fp} 条）")
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn}


if __name__ == "__main__":
    try:
        evaluate(PREDICTION_PATH, MIXED_TEST_PATH, SST_TEST_PATH)
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"评估失败：{exc}") from None
