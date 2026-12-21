"""从项目根目录运行：下载/抽样多域 AUX，保存训练集和独立开发集，不训练模型。"""
import csv
import hashlib
import html
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

# ======================= 可修改的配置 =======================
SEED = 11711
OUTPUT = Path("data/ood_multi")
QUORA_TRAIN = Path("data/quora-train.csv")
QUORA_DEV = Path("data/quora-dev.csv")
SST_EXCLUDE = [
    Path("data/ids-sst-train.csv"),
    Path("data/ids-sst-dev.csv"),
]
# 如果用了额外的 ID 训练集，也可以将其加入 SST_EXCLUDE，减少标签冲突。
# SST_EXCLUDE.append(Path("data/ids-sst-train-phrases.csv"))
TRAIN_COUNTS = {"quora": 2000, "ag_news": 3000, "snli": 3000,
                "yelp": 6000, "go_emotions": 6000}
DEV_PER_SOURCE = 500
MIN_WORDS, MAX_WORDS = 5, 40
BUFFER_SIZE = 5000
# ===========================================================

HF_SOURCES = {
    "ag_news": ("fancyzhx/ag_news", None, "text"),
    "snli": ("stanfordnlp/snli", None, "premise"),
    "yelp": ("Yelp/yelp_review_full", None, "text"),
    "go_emotions": ("google-research-datasets/go_emotions", "simplified", "text"),
}
FILM = re.compile(r"\b(?:movies?|films?|cinemas?|screenplays?|filmmakers?|"
                  r"filmmaking|box office|cinematograph\w*|netflix|"
                  r"hollywood|actors?|actresses?|tv shows?|television series|"
                  r"film directors?|soundtracks?|imdb)\b", re.I)
# Yelp 中优先选择含有非影视评价对象的句子，减少含义模糊的样本。
YELP_DOMAIN = re.compile(r"\b(?:restaurants?|food|menus?|waiters?|waitresses?|"
                         r"servers?|meals?|dishes|pizza|burgers?|sushi|"
                         r"coffee|drinks?|breakfast|lunch|dinner|tables?|"
                         r"hotels?|rooms?|baristas?|stores?|salons?|"
                         r"parking|haircuts?|staff|service|prices?|"
                         r"chicken|steak|pasta|sandwiches?|desserts?|"
                         r"salads?|soup|fries|tacos?|bread|beer|wine)\b", re.I)
SPLIT_SENTENCE = re.compile(r"(?<=[.!?])\s+")
URL = re.compile(r"https?://|www\.|<[^>]+>", re.I)


def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def clean(s):
    return " ".join(html.unescape(s or "").replace("\\n", " ").split())


def candidates(text, source):
    text = clean(text)
    if not text or FILM.search(text):
        return []
    # 新闻/长影评样式的评论按句号等切分；不把长文本直接硬截断。
    parts = SPLIT_SENTENCE.split(text) if source in ("ag_news", "yelp", "go_emotions") else [text]
    out = []
    for s in parts:
        if not MIN_WORDS <= len(s.split()) <= MAX_WORDS:
            continue
        if URL.search(s) or not re.search(r"[A-Za-z]", s):
            continue
        if source == "yelp" and not YELP_DOMAIN.search(s):
            continue
        if len(re.findall(r"[A-Za-z]", s)) < max(5, len(s) * 0.35):
            continue
        out.append(s)
    return out


def read_rows(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as f:
        sep = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        rows = csv.DictReader(f, delimiter=sep)
        if not set(columns).issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: 需要列 {columns}，实际为 {rows.fieldnames}")
        for row in rows:
            yield row


def quora_records(path):
    for row in read_rows(path, ("sentence1", "sentence2")):
        # 将每个问句独立作为一个候选样本。
        for field in ("sentence1", "sentence2"):
            yield row.get(field, "")


def choose_one(text, source, seen, rng):
    options = candidates(text, source)
    rng.shuffle(options)
    for s in options:
        k = normalized(s)
        if k and k not in seen:
            seen.add(k)
            return s
    return None


def collect_local(records, source, count, seen, rng):
    # 本地 Quora 先随机打乱，保证重复样本不被重复抽取。
    pool = list(records)
    rng.shuffle(pool)
    return collect(pool, source, count, seen, rng)


def collect(records, source, count, seen, rng):
    result = []
    for text in records:
        s = choose_one(text, source, seen, rng)
        if s is None:
            continue
        result.append(s)
        if len(result) % 1000 == 0:
            print(f"  {source}: {len(result)}/{count}", flush=True)
        if len(result) == count:
            return result
    raise ValueError(f"{source} 可用样本不足：{len(result)}/{count}；请检查过滤条件或调低目标数量")


def hf_records(source):
    from datasets import load_dataset
    repo, subset, field = HF_SOURCES[source]
    args = (repo, subset) if subset is not None else (repo,)
    ds = load_dataset(*args, split="train", streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=BUFFER_SIZE)
    for row in ds:
        if field not in row:
            raise ValueError(f"{repo} 缺少 {field} 列，实际列为 {list(row)}")
        yield row[field]


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sentence", "source"])
        writer.writerows(rows)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} 已存在，不会覆盖。请修改 OUTPUT 或先备份旧目录。")
    if DEV_PER_SOURCE <= 0 or any(n <= 0 for n in TRAIN_COUNTS.values()):
        raise ValueError("样本数必须为正整数")
    rng = random.Random(SEED)
    seen = set()
    for path in SST_EXCLUDE:
        for row in read_rows(path, ("sentence",)):
            seen.add(normalized(row["sentence"]))
    print(f"已加载 ID train/dev 去重键：{len(seen)}", flush=True)

    # Quora dev 始终从课程 dev 文件抽取；train 排除全部 Quora dev 问句，
    # 不只排除被选为代理验证集的 500 句。
    data = {}
    qdev = list(quora_records(QUORA_DEV))
    print("处理本地 Quora...", flush=True)
    dev_q = collect_local(qdev, "quora", DEV_PER_SOURCE, seen, rng)
    seen.update(normalized(s) for s in qdev)
    train_q = collect_local(quora_records(QUORA_TRAIN), "quora",
                            TRAIN_COUNTS["quora"], seen, rng)
    data["quora"] = (train_q, dev_q)

    for source in HF_SOURCES:
        n = TRAIN_COUNTS[source]
        print(f"在线下载并筛选 {source}: {n} train + {DEV_PER_SOURCE} dev", flush=True)
        # 每条原始记录只保留一个句子，再将抽好的唯一句子分到 train/dev。
        # 官方 train split 内划分代理 dev，不触碰外部数据集 test split。
        selected = collect(hf_records(source), source, n + DEV_PER_SOURCE, seen, rng)
        rng.shuffle(selected)
        data[source] = (selected[:n], selected[n:])

    train = [(s, src) for src, (tr, _) in data.items() for s in tr]
    dev = [(s, src) for src, (_, va) in data.items() for s in va]
    rng.shuffle(train)
    rng.shuffle(dev)
    tr_keys, va_keys = {normalized(s) for s, _ in train}, {normalized(s) for s, _ in dev}
    if len(tr_keys) != len(train) or len(va_keys) != len(dev) or tr_keys & va_keys:
        raise RuntimeError("训练集/开发集去重检查失败")

    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "by_source").mkdir()
    write_csv(OUTPUT / "aux_train.csv", train)
    write_csv(OUTPUT / "aux_dev.csv", dev)
    for source, (tr, va) in data.items():
        write_csv(OUTPUT / "by_source" / f"{source}_train.csv", [(s, source) for s in tr])
        write_csv(OUTPUT / "by_source" / f"{source}_dev.csv", [(s, source) for s in va])
    manifest = {"seed": SEED, "word_range": [MIN_WORDS, MAX_WORDS],
                "train_counts": dict(Counter(src for _, src in train)),
                "dev_counts": dict(Counter(src for _, src in dev)),
                "hf_sources": HF_SOURCES, "hf_split": "train",
                "checksums": {name: hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest()
                              for name in ("aux_train.csv", "aux_dev.csv")}}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：train={len(train)}, dev={len(dev)}，保存至 {OUTPUT}")
    for src, (tr, va) in data.items():
        print(f"  {src:12} train={len(tr):5} dev={len(va):4}")
    print("请人工检查各来源样本；关键词过滤并不能保证所有样本都是 OOD。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"准备数据失败：{exc}", file=sys.stderr)
        raise
