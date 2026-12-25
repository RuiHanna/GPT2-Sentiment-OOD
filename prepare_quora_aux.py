"""从仓库根目录运行。仅创建辅助文本和独立配置，不训练、不读取测试集。"""
import argparse
import csv
import random
import sys
from pathlib import Path

import yaml


def sentences(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        sep = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        rows = csv.DictReader(f, delimiter=sep)
        if not rows.fieldnames or columns[0] not in rows.fieldnames:
            raise ValueError(f"{path} 缺少 {columns[0]} 列，实际表头 {rows.fieldnames}")
        for row in rows:
            for col in columns:
                text = " ".join((row.get(col) or "").lower().split())
                if text:
                    yield text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/experiment_yrh.yaml"))
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    paths = cfg["paths"]
    output = "ap-ood-quora-aux"
    new_cfg = args.config.with_name(args.config.stem + "_quora_aux.yaml")
    aux = Path("data/aux_quora_train.txt")
    for target in (aux, new_cfg, Path(paths["output"]) / output):
        if target.exists():
            raise ValueError(f"{target} 已存在，为保留旧实验已停止。")
    train = Path("data/quora-train.csv")
    dev = Path("data/quora-dev.csv")
    sst_train, sst_dev = Path(paths["train"]), Path(paths["dev"])
    inputs = (train, dev, sst_train, sst_dev)
    if len({x.resolve() for x in (*inputs, Path(paths["test"]))}) != 5:
        raise ValueError("训练集、开发集、测试集的路径必须互不相同。")
    questions = ("sentence1", "sentence2")
    excluded = set(sentences(dev, questions))
    excluded.update(sentences(sst_dev, ("sentence",)))
    reviews = list(sentences(sst_train, ("sentence",)))
    excluded.update(reviews)
    pool = sorted(set(sentences(train, questions)) - excluded)
    n = len(reviews)
    if not n or len(pool) < n:
        raise ValueError(f"SST 训练集有 {n} 句，去重后可用 Quora 问句 {len(pool)} 条，请检查数据。")
    seed = int(cfg.get("training", {}).get("seed", 11711))
    sample = random.Random(seed).sample(pool, n)
    cfg.setdefault("ap_ood", {}).update(
        enabled=True, output=output, aux_train=[aux.as_posix()],
        aux_weight=1.0, id_acceptance=0.95, threshold=None,
    )
    content = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    with aux.open("x", encoding="utf-8") as f:
        f.write("\n".join(sample) + "\n")
    with new_cfg.open("x", encoding="utf-8") as f:
        f.write(content)
    print(f"准备完成，seed={seed}，共 {n} 条辅助问句，保存到 {aux}")
    print(f"独立配置 {new_cfg}，复用 {paths['output']} 下原情感模型。尚未运行训练。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error, yaml.YAMLError) as exc:
        sys.exit(f"准备失败，{exc}")
