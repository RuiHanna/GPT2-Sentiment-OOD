"""Recover continuous sentence scores for this project's original SST train split."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory


def read_rows(path, delimiter, *, official=False):
    with path.open(encoding='utf-8', newline='') as stream:
        quoting = csv.QUOTE_NONE if official else csv.QUOTE_MINIMAL
        return list(csv.DictReader(stream, delimiter=delimiter, quoting=quoting))


def sst_sentence(text):
    # Undo the original sentence file's UTF-8 mojibake and align PTB brackets
    # with the phrase dictionary, as in the Hugging Face stanfordnlp/sst loader.
    text = (text.strip().encode('utf-8').replace(b'\xc3\x83\xc2', b'\xc3')
            .replace(b'\xc3\x82\xc2', b'\xc2').decode('utf-8'))
    return text.replace('-LRB-', '(').replace('-RRB-', ')')


def prepare(original, train, output):
    splits = {row['sentence_index']: row['splitset_label']
              for row in read_rows(original / 'datasetSplit.txt', ',', official=True)}
    official_train = Counter(
        sst_sentence(row['sentence'])
        for row in read_rows(original / 'datasetSentences.txt', '\t', official=True)
        if splits[row['sentence_index']] == '1'
    )
    train_rows = read_rows(train, '\t')
    if not official_train or Counter(sst_sentence(row['sentence']) for row in train_rows) != official_train:
        raise ValueError('Training sentences do not match the official SST train split')
    phrase_ids = {}
    with (original / 'dictionary.txt').open(encoding='utf-8') as stream:
        for line in stream:
            phrase, phrase_id = line.rstrip('\n').rsplit('|', 1)
            if phrase in official_train:
                phrase_ids[phrase] = phrase_id
    required_ids = set(phrase_ids.values())
    scores = {row['phrase ids']: row['sentiment values']
              for row in read_rows(original / 'sentiment_labels.txt', '|', official=True)
              if row['phrase ids'] in required_ids}
    result = []
    ids = set()
    for row in train_rows:
        sample_id = row['id'].strip()
        target = scores[phrase_ids[sst_sentence(row['sentence'])]]
        score = float(target)
        grade = int(row['sentiment'])
        if not sample_id or sample_id in ids:
            raise ValueError(f'Invalid or duplicate SST training ID: {sample_id!r}')
        if not 0 <= score <= 1 or bisect_left((.2, .4, .6, .8), score) != grade:
            raise ValueError(f'Original score disagrees with coarse label for {sample_id}')
        result.append((sample_id, grade, target))
        ids.add(sample_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('id', 'sentiment', 'score'))
            writer.writerows(result)
        temporary.replace(output)
    return len(result)


def load_train_scores(path, train_data):
    scores = {}
    grades = {sample_id: grade for _, grade, sample_id in train_data}
    if len(grades) != len(train_data):
        raise ValueError('Training data has duplicate IDs')
    for row in read_rows(Path(path), ','):
        sample_id = row['id'].strip()
        score = float(row['score'])
        if sample_id in scores or grades.get(sample_id) != int(row['sentiment']):
            raise ValueError(f'Unexpected ID, duplicate ID or mismatched grade in intensity scores: {sample_id}')
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f'Intensity score is outside [0, 1] for {sample_id}')
        scores[sample_id] = score
    if grades.keys() != scores.keys():
        raise ValueError(f'Continuous scores are missing for {len(grades.keys() - scores.keys())} train IDs')
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True, help='Unpacked original SST directory')
    parser.add_argument('--train', type=Path, default=Path('data/ids-sst-train.csv'))
    parser.add_argument('--output', type=Path, default=Path('data/sst-train-intensity.csv'))
    args = parser.parse_args()
    print(f'Wrote {prepare(args.original, args.train, args.output)} training scores to {args.output}')
