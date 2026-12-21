"""下载 IMDb Multi-Movie Review 并构建 SST-5 兼容训练文件。
从项目根目录运行：python prepare_imdb_sst5.py
只用外部 IMDb 数据和课程 train/dev，不读取榜单测试集，不训练模型。
"""

# ======================== 可修改配置 ========================
REPO_ID = "Daksh0505/IMDB-Reviews"
REVISION = "main"
RAW_DIR = "data/imdb_multi_raw"
DOWNLOAD = True  # 已下载全部 JSON 后可改 False，执行离线转换
ORIGINAL_TRAIN = "data/ids-sst-train.csv"
SST_DEV = "data/ids-sst-dev.csv"
PHRASE_TRAIN = "data/ids-sst-train-phrases.csv"  # 存在时额外生成三者合并版
IMDB_OUT = "data/ids-imdb-train.csv"
MERGED_OUT = "data/ids-sst-train-imdb.csv"
PHRASE_MERGED_OUT = "data/ids-sst-train-phrases-imdb.csv"
AUDIT_OUT = "data/imdb-sample-audit.tsv"
TEXT_MODE = "title"  # title: 短标题；short_review: 不超过 MAX_WORDS 的完整短评
MIN_WORDS = 1
MAX_WORDS = 40
MAX_PER_CLASS = None  # 每类最多 2000 条；None 表示不设上限
BALANCE_CLASSES = True  # 各类取相同数量，避免大量 9-10 分样本主导训练
SEED = 11711
# ==========================================================

import csv
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("id", "sentence", "sentiment")
WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
EXPLICIT_RATING = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:/\s*(?:5|10)\b|out of\s+(?:5|10)\b|stars?\b)"
    r"|\b(?:rating|rated|score)\s*[:=]?\s*\d+"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:stars?|out of (?:five|ten))\b|[★☆]", re.I
)

def clean(s):
    if not isinstance(s, str):
        return ""
    s = html.unescape(s)
    s = re.sub(r"<[^>]+>", " ", s)
    return " ".join(unicodedata.normalize("NFKC", s).split())

def key(s):
    s = unicodedata.normalize("NFKC", s).casefold().replace("’", "'")
    # 去掉标点并统一空白，较保守地过滤重复文本。
    return " ".join(re.findall(r"\w+", s))

def read_sst(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        sep = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        rows = csv.DictReader(f, delimiter=sep)
        if not set(FIELDS).issubset(rows.fieldnames or []):
            raise ValueError(f"{path} 缺少 {FIELDS}，请检查课程数据格式")
        out = []
        for row in rows:
            label = int(row["sentiment"])
            if label not in range(5):
                raise ValueError(f"{path} 的标签 {label} 不属于 0-4")
            out.append({"id": row["id"], "sentence": row["sentence"], "sentiment": label})
    if not out:
        raise ValueError(f"{path} 为空")
    if len({r["id"] for r in out}) != len(out):
        raise ValueError(f"{path} 存在重复 ID")
    return out

def review_records(files):
    """兼容 reviews 为列表或单个字典的 JSON；遇到未知结构停止。"""
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(doc, dict):
            movie = str(doc.get("movie_id", path.stem))
            reviews = doc.get("reviews")
            if reviews is None and "rating" in doc:
                reviews = doc
        elif isinstance(doc, list):
            movie, reviews = path.stem, doc
        else:
            raise ValueError(f"{path} 的 JSON 结构无法识别")
        if isinstance(reviews, dict):
            reviews = [reviews]
        if not isinstance(reviews, list):
            raise ValueError(f"{path} 缺少 reviews 列表")
        for item in reviews:
            if not isinstance(item, dict):
                raise ValueError(f"{path} 的评论记录不是对象")
            yield movie, item

def write_tsv(path, rows, fields=FIELDS):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def count_labels(rows):
    c = Counter(int(x["sentiment"]) for x in rows)
    return {i: c[i] for i in range(5)}

def merge(base, added):
    ids = {r["id"] for r in base}
    if any(r["id"] in ids for r in added):
        raise ValueError("生成的 IMDb ID 与已有训练集 ID 冲突")
    result = list(base) + list(added)
    random.Random(SEED).shuffle(result)
    return result

def main():
    if TEXT_MODE not in ("title", "short_review"):
        raise ValueError("TEXT_MODE 只能是 title 或 short_review")
    if MAX_PER_CLASS is not None and MAX_PER_CLASS < 1:
        raise ValueError("MAX_PER_CLASS 必须为正整数或 None")

    original = read_sst(ORIGINAL_TRAIN)
    dev = read_sst(SST_DEV)
    phrase = read_sst(PHRASE_TRAIN) if Path(PHRASE_TRAIN).is_file() else None
    outputs = [IMDB_OUT, MERGED_OUT, AUDIT_OUT]
    if phrase is not None:
        outputs.append(PHRASE_MERGED_OUT)
    if len({Path(p).resolve() for p in outputs}) != len(outputs):
        raise ValueError("不同输出文件路径不能相同")
    if any(Path(p).exists() for p in outputs):
        raise FileExistsError("输出文件已存在：请备份或修改输出路径，不会覆盖旧文件")

    excluded = {key(r["sentence"]) for r in original + dev}
    if phrase is not None:
        excluded.update(key(r["sentence"]) for r in phrase)
    print(f"原始 SST train={len(original)}, dev={len(dev)}，"
          f"短语训练集={len(phrase) if phrase is not None else '未发现'}")

    raw = Path(RAW_DIR)
    if DOWNLOAD:
        from huggingface_hub import snapshot_download
        print(f"下载 IMDb 原始 JSON: {REPO_ID}", flush=True)
        snapshot_download(repo_id=REPO_ID, repo_type="dataset",
                          revision=REVISION, allow_patterns="*_reviews.json",
                          local_dir=str(raw), max_workers=4)
    files = sorted(raw.rglob("*_reviews.json"))
    if not files:
        raise FileNotFoundError(f"{RAW_DIR} 未找到 *_reviews.json")
    print(f"读取 {len(files)} 个电影 JSON 文件", flush=True)

    stats = Counter()
    raw_ratings = Counter()
    candidates = {}
    conflicts = set()
    for movie, item in review_records(files):
        stats["total_reviews"] += 1
        try:
            rating = int(str(item.get("rating", "")).strip())
        except (ValueError, TypeError):
            stats["invalid_or_missing_rating"] += 1
            continue
        if not 1 <= rating <= 10:
            stats["invalid_or_missing_rating"] += 1
            continue
        raw_ratings[rating] += 1
        label = (rating - 1) // 2
        text = clean(item.get("title" if TEXT_MODE == "title" else "review"))
        n_words = len(WORD.findall(text))
        if not MIN_WORDS <= n_words <= MAX_WORDS:
            stats["length_filtered"] += 1
            continue
        if EXPLICIT_RATING.search(text) or re.search(r"https?://|www\.", text, re.I):
            stats["rating_or_url_filtered"] += 1
            continue
        norm = key(text)
        if not norm or norm in excluded:
            stats["overlaps_sst"] += 1
            continue
        if norm in conflicts:
            stats["conflicting_label"] += 1
            continue
        if norm in candidates:
            if candidates[norm]["sentiment"] != label:
                conflicts.add(norm)
                del candidates[norm]
                stats["conflicting_label"] += 1
            else:
                stats["duplicate"] += 1
            continue
        candidates[norm] = {
            "id": "imdb_" + hashlib.sha256(norm.encode()).hexdigest()[:24],
            "sentence": text, "sentiment": label,
            "movie_id": movie, "rating": rating, "text_mode": TEXT_MODE,
        }

    buckets = defaultdict(list)
    for norm in sorted(candidates):
        row = candidates[norm]
        buckets[row["sentiment"]].append(row)
    available = {i: len(buckets[i]) for i in range(5)}
    print("原始评分分布:", dict(sorted(raw_ratings.items())))
    print("过滤统计:", dict(stats))
    print("各类别可用样本:", available)
    if min(available.values()) == 0:
        raise ValueError("至少有一个类别没有可用样本；请检查数据和过滤条件")
    balanced = min(available.values()) if BALANCE_CLASSES else None
    rng = random.Random(SEED)
    selected = []
    for label in range(5):
        n = len(buckets[label])
        if balanced is not None:
            n = min(n, balanced)
        if MAX_PER_CLASS is not None:
            n = min(n, MAX_PER_CLASS)
        selected.extend(rng.sample(buckets[label], n))
    rng.shuffle(selected)
    combined = merge(original, selected)
    phrase_combined = merge(phrase, selected) if phrase is not None else None
    # 与课程 classifier.py 保持一致：扩展名是 csv，实际为 Tab 分隔。
    write_tsv(IMDB_OUT, selected)
    write_tsv(MERGED_OUT, combined)
    write_tsv(AUDIT_OUT, selected, FIELDS + ("movie_id", "rating", "text_mode"))
    if phrase_combined is not None:
        write_tsv(PHRASE_MERGED_OUT, phrase_combined)
    print(f"IMDb 新增样本：{len(selected)}，各类 {count_labels(selected)}")
    print(f"{IMDB_OUT}: {len(selected)}")
    print(f"{MERGED_OUT}: {len(combined)}，各类 {count_labels(combined)}")
    if phrase_combined is not None:
        print(f"{PHRASE_MERGED_OUT}: {len(phrase_combined)}，各类 {count_labels(phrase_combined)}")
    print(f"评分、电影 ID 与来源审计文件：{AUDIT_OUT}")
    print("提醒：IMDb 整体评分是短标题/文本的弱标签，需要抽查质量。")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"准备失败：{exc}", file=sys.stderr)
        raise
