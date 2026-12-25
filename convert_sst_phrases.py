"""将 SST 的五分类训练树转换为课程仓库可读取的增强训练集。

在项目根目录运行：python convert_sst_phrases.py
仅使用课程训练集、课程验证集的文本和下载的训练树，不读取最终测试集。
无需第三方依赖。
"""

# ===================== 可修改的配置 =====================
TREE_PATH = "data/sst-phrase-train.txt"
TRAIN_PATH = "data/ids-sst-train.csv"
DEV_PATH = "data/ids-sst-dev.csv"
OUTPUT_PATH = "data/ids-sst-train-phrases.csv"

MAX_NEW_PHRASES = None  # 新增短语数；设为 None 使用全部符合条件的短语
MIN_WORDS = 1           # 至少包含多少个词（不计标点）
BALANCE_CLASSES = True  # 限量抽样时尽量使五类数量接近
KEEP_ORIGINAL = True    # True: 原始训练集+新增短语；False: 仅输出新增短语
SEED = 11711
# =======================================================

import csv
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path


FIELDS = ("id", "sentence", "sentiment")
LABELS = tuple(range(5))
TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
WORD_RE = re.compile(r"\w+", re.UNICODE)
PTB_SYMBOLS = {
    "-LRB-": "(", "-RRB-": ")",
    "-LSB-": "[", "-RSB-": "]",
    "-LCB-": "{", "-RCB-": "}",
    "``": '"', "''": '"',
}


def render_tokens(tokens):
    """恢复树中的常见 PTB 符号，保留 SST 的分词形式。"""
    return " ".join(PTB_SYMBOLS.get(token.upper(), PTB_SYMBOLS.get(token, token))
                    for token in tokens)


def text_key(text):
    """仅用于文本匹配和去重，保留标点，兼容常见 PTB 写法。"""
    text = unicodedata.normalize("NFKC", render_tokens(text.split())).casefold()
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'}))
    return tuple(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def parse_tree(line):
    """解析一棵 (label child...) 树，返回根标签、根词序列、各非根节点。"""
    parts = TOKEN_RE.findall(line)
    pos = 0
    nodes = []

    def parse_node():
        nonlocal pos
        if pos >= len(parts) or parts[pos] != "(":
            raise ValueError("节点缺少左括号")
        pos += 1
        if pos >= len(parts) or parts[pos] not in ("0", "1", "2", "3", "4"):
            raise ValueError("树节点标签必须为 0～4")
        label = int(parts[pos])
        pos += 1
        leaves = []
        while pos < len(parts) and parts[pos] != ")":
            if parts[pos] == "(":
                _, child_tokens = parse_node()
                leaves.extend(child_tokens)
            else:
                leaves.append(parts[pos])
                pos += 1
        if pos >= len(parts) or not leaves:
            raise ValueError("树节点未闭合或为空")
        pos += 1
        nodes.append((label, leaves))
        return label, leaves

    root_label, root_tokens = parse_node()
    if pos != len(parts):
        raise ValueError("一行内含有额外的树或多余内容")
    # 后序遍历中最后一个节点是整句根节点。
    return root_label, root_tokens, nodes[:-1]


def read_tsv(path, training):
    required = FIELDS if training else ("sentence",)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} 缺少所需列 {required}，请确认是 Tab 分隔")
        rows = []
        for line_no, row in enumerate(reader, 2):
            if any(row.get(col) is None or not row[col].strip() for col in required):
                raise ValueError(f"{path} 第 {line_no} 行缺少必需字段")
            if training:
                label = int(row["sentiment"])
                if label not in LABELS:
                    raise ValueError(f"{path} 第 {line_no} 行的标签 {label} 不在 0～4 中")
                rows.append({"id": row["id"].strip(), "sentence": row["sentence"],
                             "sentiment": label})
            else:
                rows.append(row["sentence"])
    if not rows:
        raise ValueError(f"{path} 为空")
    return rows


def select_phrases(candidates, max_new, balanced, seed):
    """固定随机种子，按需抽样；某类不足时由其他类补足。"""
    rng = random.Random(seed)
    buckets = {label: [] for label in LABELS}
    for key, (text, labels) in sorted(candidates.items()):
        if len(labels) == 1:
            label = next(iter(labels))
            buckets[label].append((text, label))

    for pool in buckets.values():
        rng.shuffle(pool)
    available = sum(len(pool) for pool in buckets.values())
    if max_new is None:
        limit = available
    else:
        limit = min(max_new, available)

    if balanced and limit < available:
        chosen = []
        while len(chosen) < limit:
            order = list(LABELS)
            rng.shuffle(order)
            for label in order:
                if len(chosen) == limit:
                    break
                if buckets[label]:
                    chosen.append(buckets[label].pop())
    else:
        chosen = [item for label in LABELS for item in buckets[label]]
        rng.shuffle(chosen)
        chosen = chosen[:limit]
    rng.shuffle(chosen)
    return chosen, available


def convert(tree_path, train_path, dev_path, output_path,
            max_new=MAX_NEW_PHRASES, min_words=MIN_WORDS,
            balanced=BALANCE_CLASSES, keep_original=KEEP_ORIGINAL, seed=SEED):
    if max_new is not None and (type(max_new) is not int or max_new <= 0):
        raise ValueError("MAX_NEW_PHRASES 必须为正整数或 None")
    if type(min_words) is not int or min_words < 1:
        raise ValueError("MIN_WORDS 必须为正整数")

    tree_path, train_path, dev_path, output_path = map(
        Path, (tree_path, train_path, dev_path, output_path))
    if output_path.exists():
        raise FileExistsError(f"{output_path} 已存在，请修改 OUTPUT_PATH，或自行备份后再运行")
    if len({p.resolve() for p in (tree_path, train_path, dev_path, output_path)}) != 4:
        raise ValueError("输入与输出必须使用不同文件")

    original = read_tsv(train_path, training=True)
    dev = read_tsv(dev_path, training=False)
    ids = {r["id"] for r in original}
    if len(ids) != len(original):
        raise ValueError("原始训练集存在重复 ID")

    train_keys = {text_key(r["sentence"]) for r in original}
    dev_keys = {text_key(s) for s in dev}
    root_pairs = {(text_key(r["sentence"]), r["sentiment"]) for r in original}
    blocked = train_keys | dev_keys

    candidates = {}
    total_trees = matched_trees = 0
    matched_roots = set()
    skipped_root = skipped_label = skipped_dev = 0
    with tree_path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            total_trees += 1
            try:
                root_label, root_tokens, subtrees = parse_tree(line)
            except ValueError as exc:
                raise ValueError(f"{tree_path} 第 {line_no} 行解析失败：{exc}") from exc

            root_key = text_key(render_tokens(root_tokens))
            if root_key not in train_keys:
                skipped_root += 1
                continue
            if (root_key, root_label) not in root_pairs:
                skipped_label += 1
                continue
            if root_key in dev_keys:
                skipped_dev += 1
                continue

            matched_trees += 1
            matched_roots.add(root_key)
            for label, tokens in subtrees:
                text = render_tokens(tokens).strip()
                if len(WORD_RE.findall(text)) < min_words:
                    continue
                key = text_key(text)
                if not key or key in blocked:
                    continue
                if key in candidates:
                    candidates[key][1].add(label)
                else:
                    candidates[key] = (text, {label})

    if not matched_trees:
        raise ValueError("没有与课程训练集整句及标签匹配的树，请核对 TREE_PATH 和 TRAIN_PATH")

    conflict_count = sum(len(labels) != 1 for _, labels in candidates.values())
    chosen, available = select_phrases(candidates, max_new, balanced, seed)
    if not chosen:
        raise ValueError("没有符合要求的新增短语，请核对训练树和筛选条件")

    new_rows = []
    index = 0
    for text, label in chosen:
        while True:
            index += 1
            row_id = f"sst_phrase_{index:06d}"
            if row_id not in ids:
                ids.add(row_id)
                break
        new_rows.append({"id": row_id, "sentence": text, "sentiment": label})

    merged = (original if keep_original else []) + new_rows
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(merged)

    old_counts = Counter(row["sentiment"] for row in original)
    new_counts = Counter(row["sentiment"] for row in new_rows)
    final_counts = Counter(row["sentiment"] for row in merged)
    print(f"训练树总数：{total_trees}")
    print(f"匹配课程训练集的树：{matched_trees}（不同根句 {len(matched_roots)} / {len(train_keys)}）")
    print(f"跳过根句不匹配：{skipped_root}；标签不一致：{skipped_label}；根句与验证集重复：{skipped_dev}")
    print(f"剔除标签冲突的短语：{conflict_count}")
    print(f"去重和筛选后可用短语：{available}")
    print(f"实际新增：{len(new_rows)}，输出总数：{len(merged)}")
    print("\n标签 | 原始训练集 | 新增短语 | 输出训练集")
    for label in LABELS:
        print(f"{label:>4} | {old_counts[label]:>10} | {new_counts[label]:>8} | {final_counts[label]:>10}")
    print(f"\n保存至：{output_path}")
    print("输出为 UTF-8 TSV（扩展名 .csv），可直接作为 paths.train。")
    return {"matched_trees": matched_trees, "new_count": len(new_rows), "total": len(merged)}


if __name__ == "__main__":
    try:
        convert(TREE_PATH, TRAIN_PATH, DEV_PATH, OUTPUT_PATH)
    except (OSError, ValueError, csv.Error) as exc:
        raise SystemExit(f"转换失败：{exc}") from None
