"""Prepare a dated, held-out-filtered Rotten Tomatoes language-model corpus."""

import argparse
import csv
import html
import re
import shutil
import subprocess
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory


DATASET = "stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset"
MOVIES = "rotten_tomatoes_movies.csv"
REVIEWS = "rotten_tomatoes_critic_reviews.csv"
LINK = "rotten_tomatoes_link"
HELDOUT = (Path("data/ids-sst-dev.csv"), Path("data/ids-sst-test-student.csv"))


def download(raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in (MOVIES, REVIEWS) if not (raw_dir / name).is_file()]
    if not missing:
        return
    kaggle = shutil.which("kaggle")
    if not kaggle:
        raise ValueError("Install the Kaggle CLI (python -m pip install kaggle) or supply the two CSVs.")
    with TemporaryDirectory(dir=raw_dir) as directory:
        subprocess.run([kaggle, "datasets", "download", "-d", DATASET,
                        "-p", directory, "--unzip"], check=True)
        staging = Path(directory)
        if not all((staging / name).is_file() for name in missing):
            raise ValueError("Kaggle download did not contain the expected CSV files.")
        for name in missing:
            (staging / name).replace(raw_dir / name)


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter="\t" if "\t" in header else ",")
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must include {', '.join(required)}")
        yield from reader


def clean_text(value):
    text = unicodedata.normalize("NFKC", html.unescape(value or ""))
    return " ".join(re.sub(r"</?[A-Za-z][^>]*>", " ", text).split())


def words(text):
    # Rejoin contractions split by the SST tokenizer before matching.
    text = text.casefold().replace("’", "'")
    text = re.sub(r"\s+(?=n\s*'\s*t\b|'\s*[a-z])", "", text)
    text = re.sub(r"\s*'\s*", "", text)
    return re.findall(r"\w+", text)


def spans(tokens, width):
    return (" ".join(tokens[i:i + width]) for i in range(len(tokens) - width + 1))


def heldout_index(paths):
    exact = set()
    windows = defaultdict(set)
    for path in paths:
        for row in read_rows(path, ("sentence",)):
            tokens = words(clean_text(row["sentence"]))
            if tokens:
                exact.add(" ".join(tokens))
            if len(tokens) >= 4:
                width = min(len(tokens), 8)
                windows[width].update(spans(tokens, width))
    if not exact:
        raise ValueError("No held-out sentences were available for overlap filtering.")
    return exact, windows


def on_or_after(value, cutoff):
    try:
        return date.fromisoformat((value or "")[:10]) >= cutoff
    except ValueError:
        return False


def prepare(raw_dir, output, cutoff, heldout):
    exact, windows = heldout_index(heldout)
    movies_path, reviews_path = (raw_dir / MOVIES, raw_dir / REVIEWS)
    if output.resolve() in {path.resolve() for path in (movies_path, reviews_path, *heldout)}:
        raise ValueError("The corpus output must differ from every input CSV.")
    eligible = {
        row[LINK] for row in read_rows(movies_path, (LINK, "original_release_date"))
        if row[LINK] and on_or_after(row["original_release_date"], cutoff)
    }
    if not eligible:
        raise ValueError(f"No movies released on or after {cutoff} in {movies_path}")

    counts = Counter()
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for row in read_rows(reviews_path, (LINK, "review_date", "review_content")):
                if row[LINK] not in eligible or not on_or_after(row["review_date"], cutoff):
                    counts["before cutoff or missing date"] += 1
                    continue
                text = clean_text(row["review_content"])
                tokens = words(text)
                if len(tokens) < 5:
                    counts["too short"] += 1
                    continue
                key = " ".join(tokens)
                if key in exact or any(
                    window in heldout_spans for width, heldout_spans in windows.items()
                    for window in spans(tokens, width)
                ):
                    counts["held-out overlap"] += 1
                    continue
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                stream.write(text + "\n")
                counts["kept"] += 1
        if not counts["kept"]:
            raise ValueError("No Rotten Tomatoes reviews survived cleaning.")
        temporary.replace(output)
    print(f"Saved {counts['kept']:,} reviews to {output}")
    print(", ".join(f"{name}: {count:,}" for name, count in counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing CSVs with the Kaggle CLI.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/rotten_tomatoes/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/rotten_tomatoes/clean_reviews.txt"))
    parser.add_argument("--min-date", type=date.fromisoformat, default=date(2015, 1, 1))
    parser.add_argument("--heldout", type=Path, action="append", default=[],
                        help="Extra held-out CSV/TSV (for example the mixed test set).")
    args = parser.parse_args()
    try:
        if args.download:
            download(args.raw_dir)
        prepare(args.raw_dir, args.output, args.min_date, (*HELDOUT, *args.heldout))
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Rotten Tomatoes preparation failed: {error}\n")


if __name__ == "__main__":
    main()
