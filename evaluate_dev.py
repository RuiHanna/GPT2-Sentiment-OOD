"""从已有 SST-5 验证集预测导出错误样本。"""

import argparse
import csv
from pathlib import Path

import yaml

from evaluate_ood import percentage, read_table, unique_ids, write_error_report


def read_grade(row, column, allowed, path):
    value = row[column].strip()
    try:
        grade = int(value)
    except ValueError:
        grade = None
    if grade not in allowed:
        raise ValueError(f"{path} 的样本 {row['id']} 含非法等级 {value!r}")
    return grade


def export_errors(dev_path, predictions_path):
    dev = read_table(dev_path, ("id", "sentence", "sentiment"))
    predictions = read_table(predictions_path, ("id", "Predicted_Sentiment"))
    dev_ids = unique_ids(dev, "验证集")
    prediction_ids = unique_ids(predictions, "预测文件")
    expected, actual = set(dev_ids), set(prediction_ids)
    if expected != actual:
        raise ValueError(f"预测 ID 与验证集不一致：缺少 {len(expected - actual)} 条，"
                         f"多余 {len(actual - expected)} 条")

    grades = set(range(5))
    prediction_grades = grades | {-1}
    predicted = {
        sample_id: read_grade(row, "Predicted_Sentiment", prediction_grades, predictions_path)
        for sample_id, row in zip(prediction_ids, predictions)
    }
    errors = []
    rejected = 0
    for sample_id, row in zip(dev_ids, dev):
        true = read_grade(row, "sentiment", grades, dev_path)
        prediction = predicted[sample_id]
        if prediction == true:
            continue
        rejected += prediction == -1
        error_type = "ood_rejection" if prediction == -1 else "sentiment_mismatch"
        errors.append((sample_id, row["sentence"], prediction, true, error_type))

    predictions_path = Path(predictions_path)
    report = predictions_path.with_name(f"{predictions_path.stem}-errors.csv")
    if report.resolve() == Path(dev_path).resolve():
        raise ValueError(f"错误报告路径与验证集冲突：{report}")
    write_error_report(report, errors, columns=(
        "id", "sentence", "Predicted_Sentiment", "True_Sentiment", "error_type",
    ))
    correct = len(dev) - len(errors)
    print(f"Dev Accuracy {percentage(correct, len(dev))}（{correct}/{len(dev)}）")
    print(f"错误 {len(errors)} 条（情感等级错判 {len(errors) - rejected}，OOD 误拒 {rejected}）")
    print(f"已保存：{report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"),
                        help="生成该轮预测时使用的实验 YAML。")
    parser.add_argument("--predictions", type=Path, help="覆盖 YAML 对应的验证集预测文件路径。")
    options = parser.parse_args()
    try:
        with options.config.open(encoding="utf-8-sig") as stream:
            config = yaml.safe_load(stream)
        paths = config["paths"]
        ood = config.get("ap_ood", {})
        folder = Path(paths["output"])
        if ood.get("enabled"):
            folder /= ood.get("output", "ap-ood")
        predictions_path = options.predictions or (folder / paths["dev_out"])
        if not predictions_path.is_file():
            raise FileNotFoundError(f"未找到 {predictions_path}，请先用同一配置运行 --predict")
        export_errors(paths["dev"], predictions_path)
    except (OSError, ValueError, KeyError, csv.Error, yaml.YAMLError) as error:
        parser.exit(1, f"验证集导出失败：{error}\n")


if __name__ == "__main__":
    main()
