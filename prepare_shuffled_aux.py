"""Shuffle SST train text and merge the new OOD negatives into existing AUX data."""

import argparse
import csv
import random
import re
from pathlib import Path

from evaluate_ood import read_table, write_error_report as write_csv


SST_TRAIN = Path("data/ids-sst-train.csv")
PHRASE_TRAIN = Path("data/ids-sst-train-phrases.csv")
AUX_TRAIN = Path("data/ood_multi/aux_train.csv")
HELDOUT = (Path("data/ids-sst-dev.csv"), Path("data/ids-sst-test-student.csv"))
BRACKETS = r"-(?:lrb|rrb|lsb|rsb|lcb|rcb)-"
WORD = re.compile(
    BRACKETS + r"|(?P<word>[^\W_]+(?:[-'’][^\W_]+)*(?:\s+(?:n['’]t|['’](?:s|re|ve|d|ll|m))\b)?)",
    re.IGNORECASE,
)
WINDOW = 7
MAX_WORDS = 40


def normalized_words(text):
    return tuple(re.findall(r"\w+", re.sub(BRACKETS, " ", text.casefold())))


def window_keys(tokens):
    return (tokens[i:i + WINDOW] for i in range(len(tokens) - WINDOW + 1))


def make_shuffle(text, rng, local):
    # Keep punctuation slots and tokenized contractions such as "do n't" intact.
    words = [match["word"] for match in WORD.finditer(text) if match["word"] is not None]
    size = len(words)
    if not WINDOW <= size <= MAX_WORDS:
        return None
    width = min(size, max(6, size // 2)) if local else size
    start = rng.randrange(size - width + 1)
    original = words[start:start + width]
    for _ in range(12):
        shuffled = original.copy()
        rng.shuffle(shuffled)
        moved = sum(before.casefold() != after.casefold() for before, after in zip(original, shuffled))
        if moved >= max(4, (2 * width + 2) // 3):
            replacement = iter(words[:start] + shuffled + words[start + width:])
            return WORD.sub(lambda match: next(replacement) if match["word"] else match[0], text)
    return None


def sample_shuffles(candidates, count, source, rng, blocked, known, used_bags):
    if not count:
        return []
    rng.shuffle(candidates)
    rows = []
    for row in candidates:
        text = row["sentence"].strip()
        tokens = normalized_words(text)
        bag = tuple(sorted(tokens))
        if bag in used_bags or any(key in blocked for key in window_keys(tokens)):
            continue
        shuffled = make_shuffle(text, rng, local=len(rows) % 2 == 1)
        if not shuffled:
            continue
        key = normalized_words(shuffled)
        if key in known:
            continue
        rows.append({"sentence": shuffled, "source": source})
        used_bags.add(bag)
        known.add(key)
        if len(rows) == count:
            return rows
    raise ValueError(f"Only {len(rows):,} eligible {source} samples, requested {count:,}.")


def prepare(args):
    heldout_paths = (*HELDOUT, *args.heldout)
    input_paths = (args.sst, args.phrases, args.aux, *heldout_paths)
    if args.output.resolve() in {path.resolve() for path in input_paths}:
        raise ValueError("The output path must differ from all input files.")
    heldout = [normalized_words(row["sentence"]) for path in heldout_paths
               for row in read_table(path, ("sentence",))]
    heldout_bags = {tuple(sorted(tokens)) for tokens in heldout}
    blocked = {key for tokens in heldout for key in window_keys(tokens)}
    sst = read_table(args.sst, ("sentence",))
    phrase = read_table(args.phrases, ("sentence",)) if args.phrase_count else []
    aux = read_table(args.aux, ("sentence",))

    # Filter originals of any known held-out shuffles and block their overlapping phrases.
    sst_train = []
    for row in sst:
        tokens = normalized_words(row["sentence"])
        if tuple(sorted(tokens)) in heldout_bags:
            blocked.update(window_keys(tokens))
        else:
            sst_train.append(row)

    sst_text = {normalized_words(row["sentence"]) for row in sst}
    phrase_train = [row for row in phrase if normalized_words(row["sentence"]) not in sst_text]
    known = sst_text | {normalized_words(row["sentence"]) for row in (*phrase, *aux)} | set(heldout)
    rng = random.Random(args.seed)
    used_bags = set(heldout_bags)
    shuffled = sample_shuffles(sst_train, args.sst_count, "sst_shuffle", rng, blocked, known, used_bags)
    shuffled += sample_shuffles(phrase_train, args.phrase_count, "sst_phrase_shuffle",
                                rng, blocked, known, used_bags)

    columns = tuple(aux[0])
    if "source" not in columns:
        columns += ("source",)
        for row in aux:
            row["source"] = "existing_aux"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, ([row.get(column, "") for column in columns] for row in (*aux, *shuffled)),
              columns=columns)
    print(f"Existing AUX: {len(aux):,} | SST shuffle: {args.sst_count:,} | "
          f"Phrase shuffle: {args.phrase_count:,}")
    print(f"Saved {len(aux) + len(shuffled):,} samples to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sst", type=Path, default=SST_TRAIN)
    parser.add_argument("--phrases", type=Path, default=PHRASE_TRAIN)
    parser.add_argument("--aux", type=Path, default=AUX_TRAIN)
    parser.add_argument("--output", type=Path, default=Path("data/ood_multi/aux_train_with_shuffle.csv"))
    parser.add_argument("--sst-count", type=int, default=1000)
    parser.add_argument("--phrase-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--heldout", type=Path, action="append", default=[],
                        help="Additional validation/test CSV or TSV to exclude. Can be repeated.")
    args = parser.parse_args()
    if min(args.sst_count, args.phrase_count) < 0 or not args.sst_count + args.phrase_count:
        parser.error("Counts must be nonnegative and at least one count must be positive.")
    try:
        prepare(args)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"AUX preparation failed: {error}\n")


if __name__ == "__main__":
    main()
