"""从项目根目录运行。只读检查已有预测，--probe 对开发集做推理，不运行训练。"""
import argparse
import csv
import math
import random
import sys
from collections import Counter
from pathlib import Path

import yaml


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        sep = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        reader = csv.DictReader(f, delimiter=sep)
        names = list(reader.fieldnames or [])
        rows = list(reader)
    if not names or not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path} 为空或行列格式不一致")
    return names, rows, "TSV" if sep == "\t" else "CSV"


def ids(rows, key="id"):
    values = [row[key].strip() for row in rows]
    if not all(values) or len(set(values)) != len(values):
        raise ValueError("发现空 ID 或重复 ID，请先核对原始文件")
    return values


def check_predictions(path, reference):
    names, records, fmt = read_table(path)
    if len(names) != 2:
        raise ValueError(f"{path} 列名为 {names}，请核对榜单模板")
    key = "id" if "id" in names else names[0]
    label = next(x for x in names if x != key)
    keys = ids(records, key)
    expected = ids(reference)
    print(f"{path} | {fmt} | 表头 {names} | {len(keys)} 行")
    missing, extra = set(expected) - set(keys), set(keys) - set(expected)
    print(f"缺失 ID {len(missing)}，多余 ID {len(extra)}，顺序一致 {expected == keys}")
    if missing or extra:
        raise ValueError("预测与输入 ID 集合不同，请检查 paths.test 和实际提交文件")
    labels = [int(row[label]) for row in records]
    counts = Counter(labels)
    if set(counts) - set(range(-1, 5)):
        raise ValueError("出现 -1 和 0~4 之外的标签")
    print(f"标签分布 {dict(sorted(counts.items()))}，-1 占比 {counts[-1]/len(labels):.2%}")
    return dict(zip(keys, labels))


def stats(correct, id_scores, proxy_scores, threshold):
    lost = sum(ok and s > threshold for ok, s in zip(correct, id_scores))
    rejected = sum(s > threshold for s in id_scores)
    recall = sum(s > threshold for s in proxy_scores) / len(proxy_scores)
    return rejected, lost, (sum(correct) - lost) / len(correct), recall


def probe(options, detector_dir, proxy_file):
    import torch
    import classifier as c
    from ood import load_detector
    from sklearn.metrics import roc_auc_score

    cfg = c.load_experiment(options.config)
    device = c.get_device(cfg)
    dev = c.load_data(cfg.dev, "valid")
    excluded = {Path(p).resolve() for p in [cfg.train, cfg.dev, cfg.test, *cfg.ap_ood["aux_train"]]}
    if proxy_file.resolve() in excluded:
        raise ValueError("请使用独立的 OOD 开发数据，不能用测试集或训练文件")
    if proxy_file.suffix.lower() == ".txt":
        raw = proxy_file.read_text(encoding="utf-8-sig").splitlines()
    else:
        fields, rows, _ = read_table(proxy_file)
        key = "sentence" if "sentence" in fields else "sentence1"
        raw = [row[key] for row in rows]
    pool = sorted(set(x.lower().strip() for x in raw if x.strip()) - {x[0] for x in dev})
    random.Random(cfg.seed).shuffle(pool)
    proxy = [(t, str(i)) for i, t in enumerate(pool[:len(dev)])]
    if not proxy:
        raise ValueError("没有可用的 OOD 开发样本")
    model = c.load_sentiment_checkpoint(cfg, device)
    detector, cutoff = load_detector(detector_dir, model, cfg.ap_ood, c.sentiment_digest(cfg), device)

    @torch.inference_mode()
    def score(data, labeled):
        scores, correct = [], []
        for b in c.make_loader(data, cfg, labeled=labeled, batch_size=cfg.ap_ood["batch_size"]):
            mask = b["attention_mask"].to(device)
            feat = model(b["token_ids"].to(device), mask, return_features=True)
            values = detector(feat["last_hidden_state"], mask)
            if not torch.isfinite(values).all():
                raise ValueError("检测到非有限 OOD 分数")
            scores.extend(values.cpu().tolist())
            if labeled:
                correct.extend((model.decode(feat["logits"]).cpu() == b["labels"]).tolist())
        return scores, correct

    s, correct = score(dev, True)
    out, _ = score(proxy, False)
    auc = roc_auc_score([0]*len(s)+[1]*len(out), s+out)
    print(f"主干分类正确 {sum(correct)}/{len(s)}，OOD 代理集 {proxy_file}，n={len(out)}，AUROC={auc:.4f}")
    print("仅作开发诊断，代理集结果不能视为榜单结果。ID 开发集也参与了阈值校准。")
    print("方案 | 阈值 | 误拒影评 | 其中原本正确 | ID最终准确率 | 代理OOD召回率")
    candidates = [("当前",cutoff)] + [(f"{a:.0%}", sorted(s)[math.ceil(len(s)*a)-1]) for a in (.8,.85,.90,.95,.97,.99)]
    for name, threshold in candidates:
        n, lost, acc, rec = stats(correct, s, out, threshold)
        print(f"{name} | {threshold:.7g} | {n} | {lost} | {acc:.2%} | {rec:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_yrh.yaml")
    parser.add_argument("--submission", help="实际上传的两列预测文件路径，默认读取 AP-OOD 测试预测")
    parser.add_argument("--probe", action="store_true", help="仅对 SST dev 和独立 OOD 代理集推理")
    parser.add_argument("--proxy", default="data/quora-dev.csv", help="独立 OOD 验证文本，支持 txt 或带 sentence / sentence1 列的表格")
    opts = parser.parse_args()
    cfg = yaml.safe_load(Path(opts.config).read_text(encoding="utf-8-sig"))
    paths, ood = cfg["paths"], cfg.get("ap_ood", {})
    folder = Path(paths["output"]) / ood.get("output", "ap-ood")
    if not ood.get("enabled"):
        print("提醒：当前配置未启用 AP-OOD，请核对提交时使用的配置。")
    pred = Path(opts.submission) if opts.submission else folder / paths["test_out"]
    if pred.is_file() and Path(paths["test"]).is_file():
        _, test_rows, _ = read_table(paths["test"])
        check_predictions(pred, test_rows)
        print("请另与榜单样例核对列名、分隔符和顺序。")
    else:
        print("缺少预测或测试文件，未核对提交：", pred, paths["test"])
    dev_pred = folder / paths["dev_out"]
    if dev_pred.is_file():
        _, gold, _ = read_table(paths["dev"])
        after = check_predictions(dev_pred, gold)
        y = {r["id"].strip():int(r["sentiment"]) for r in gold}
        retained = sum(after[k] == v for k,v in y.items())
        print(f"拒识后 SST dev 正确 {retained}/{len(y)}，准确率 {retained/len(y):.2%}")
        print("若使用之前验证集答对 581 条的同一 Small 检查点，误拒的原本正确数 =", 581-retained)
    else:
        print("未找到 AP-OOD 的验证集预测。可用 --probe 直接核对模型。")
    if opts.probe:
        probe(opts, folder, Path(opts.proxy))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"检查中止：{exc}")
