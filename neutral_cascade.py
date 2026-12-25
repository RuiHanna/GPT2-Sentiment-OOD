"""Train, validate and run the AP-OOD / neutral / non-neutral sentiment cascade."""

from __future__ import annotations

import argparse
import csv
import math
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import classifier as c
from config import ADAPTATION_DEFAULTS, validate_ap_ood, validate_fine_tuning
from modules.lora import load_with_new_adapters
from ood import load_aux_data, load_detector, token_features


NEUTRAL = 2
NEUTRAL_LABELS = {label: int(label == NEUTRAL) for label in range(5)}
OTHER_GRADES = (0, 1, 3, 4)
FOUR_CLASS_LABELS = {NEUTRAL: None, **dict(zip(OTHER_GRADES, range(4)))}


@dataclass
class CascadeConfig:
    sentiment: SimpleNamespace
    initialization: SimpleNamespace
    neutral: SimpleNamespace
    output: Path
    neutral_threshold: float
    ood_dev: Path | None


def load_config(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream)
    initialization = c.load_experiment(settings["sentiment_config"])
    if (initialization.model_size, initialization.num_labels, initialization.loss) != ("small", 5, "ce"):
        raise ValueError("sentiment_config must describe the GPT-2 Small SST-5 CE experiment.")
    classes = settings.get("sentiment_classes", 5)
    if type(classes) is not int or classes not in (4, 5):
        raise ValueError("sentiment_classes must be 4 or 5.")
    sentiment = copy(initialization)
    sentiment.ap_ood = {**sentiment.ap_ood, **settings.get("ap_ood", {}), "enabled": True}
    validate_ap_ood(sentiment.ap_ood)

    neutral_config = settings.get("neutral", {})
    adaptation_keys = {"fine_tune_mode", *ADAPTATION_DEFAULTS}
    override_keys = adaptation_keys | {"classifier", "train", "dev"}
    unknown = neutral_config.keys() - ({"threshold", "epochs", "learning_rate"} | override_keys)
    if unknown:
        raise ValueError(f"Unexpected neutral keys: {', '.join(sorted(unknown))}")
    threshold = neutral_config.get("threshold", 0.5)
    epochs = neutral_config.get("epochs", 3)
    learning_rate = neutral_config.get("learning_rate", 1e-5)
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError("neutral.threshold must be in [0, 1].")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("neutral.epochs must be a positive integer.")
    if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("neutral.learning_rate must be finite and positive.")

    output = Path(settings["output"])
    if classes == 4:
        output /= "four-class"
        sentiment.output = str(output / "sentiment")
        if Path(sentiment.output).resolve() == Path(initialization.output).resolve():
            raise ValueError("The four-class model must use a separate output directory.")
        sentiment.num_labels = classes
        sentiment.main_label_order = list(OTHER_GRADES)
        sentiment.init_from = None
        sentiment.self_supervised = None
    reserved = {Path(initialization.output).resolve(), Path(sentiment.output).resolve(),
                detector_directory(sentiment).resolve()}
    if output.resolve() in reserved or (output / "neutral").resolve() in reserved:
        raise ValueError("The cascade and neutral outputs must be separate from the sentiment and AP-OOD outputs.")
    neutral = copy(sentiment)
    neutral.output = str(output / "neutral")
    neutral.checkpoint = "best.pt"
    neutral.num_labels = 2
    neutral.init_from = None
    neutral.self_supervised = None
    neutral.ap_ood = {**sentiment.ap_ood, "enabled": False}
    neutral.epochs = epochs
    neutral.learning_rate = learning_rate
    for key in override_keys & neutral_config.keys():
        setattr(neutral, key, neutral_config[key])
    validate_fine_tuning(neutral)
    if neutral.classifier not in ("linear", "mlp"):
        raise ValueError("neutral.classifier must be linear or mlp.")
    for split in ("train", "dev"):
        path = getattr(neutral, split)
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"neutral.{split} must be a nonempty file path.")
    if sentiment.fine_tune_mode == "lora" and (
            neutral.fine_tune_mode != "lora"
            or (neutral.lora_rank, neutral.lora_alpha) != (sentiment.lora_rank, sentiment.lora_alpha)):
        raise ValueError("A LoRA sentiment source requires matching LoRA mode, rank and alpha for neutral training.")
    ood_dev = settings.get("ood_dev")
    return CascadeConfig(sentiment, initialization, neutral, output, threshold,
                         Path(ood_dev) if ood_dev else None)


def detector_directory(args):
    return Path(args.output) / args.ap_ood["output"]


def train_sentiment(config):
    args = copy(config.sentiment)
    args.ap_ood = {**args.ap_ood, "enabled": False}
    if args.num_labels == 5:
        c.train(args)
        return
    model = initialize_four_class(args, config.initialization)
    c.train(args, model=model, label_map=FOUR_CLASS_LABELS)


def initialize_four_class(args, source):
    if source.init_from and source.self_supervised:
        raise ValueError("Choose either training.init_from or self_supervised in sentiment_config.")
    if source.init_from:
        original = c.load_sentiment_checkpoint(source, torch.device("cpu"),
                                               checkpoint_path=source.init_from, initialize_lora=True)
        model = c.GPT2SentimentClassifier(args)
        state = original.state_dict()
        head = "classifier.2" if args.classifier == "mlp" else "classifier"
        for parameter in ("weight", "bias"):
            key = f"{head}.{parameter}"
            state[key] = state[key][list(OTHER_GRADES)]
        model.load_state_dict(state)
        args.four_class_init_from = source.init_from
        return model
    if source.self_supervised:
        from pretrain_reviews import backbone_path, load_pretrained_backbone

        model = c.GPT2SentimentClassifier(args)
        load_with_new_adapters(model.gpt, load_pretrained_backbone(source))
        args.four_class_init_from = str(backbone_path(source))
        return model
    return None


def load_main(args, device):
    expected = {"main_label_order": list(OTHER_GRADES)} if args.num_labels == 4 else None
    return c.load_sentiment_checkpoint(args, device, expected_args=expected)


def load_neutral(args, device, source_digest):
    return c.load_sentiment_checkpoint(args, device, expected_args={"neutral_source_digest": source_digest})


def train_neutral(config):
    source = config.sentiment
    args = config.neutral
    args.neutral_source = str(Path(source.output) / source.checkpoint)
    digest = c.sentiment_digest(source)
    args.neutral_source_digest = digest
    source_model = load_main(source, torch.device("cpu"))
    model = c.GPT2SentimentClassifier(args)
    load_with_new_adapters(model.gpt, source_model.gpt.state_dict())
    if model.pooling is not None:
        model.pooling.load_state_dict(source_model.pooling.state_dict())
    del source_model

    print(f"Neutral training: {args.train} | initializing GPT-2 and pooling from {args.neutral_source}")
    c.train(args, model=model, label_map=NEUTRAL_LABELS, selection_metric="dev_macro_f1")
    del model
    validate_neutral(config, digest)


def load_ood(args, device, digest):
    model = load_main(args, device)
    detector, threshold = load_detector(detector_directory(args), model, args.ap_ood, digest, device)
    return model, detector, threshold


def ood_rejections(scores, threshold):
    return (scores > threshold) | ~torch.isfinite(scores)


@torch.inference_mode()
def validate_neutral(config, digest):
    args = config.neutral
    device = c.get_device(args)
    model = load_neutral(args, device, digest)
    dev = c.remap_labels(c.load_data(args.dev, "valid"), NEUTRAL_LABELS)
    if not dev:
        raise ValueError("The development set is empty.")
    truth, guesses = [], []
    for batch in c.make_loader(dev, args):
        logits = model(batch["token_ids"].to(device), batch["attention_mask"].to(device))
        guesses.extend((logits.softmax(dim=-1)[:, 1] >= config.neutral_threshold).cpu().tolist())
        truth.extend(batch["labels"].tolist())
    print(f"Binary dev accuracy: {sum(a == b for a, b in zip(truth, guesses)) / len(truth):.2%}")
    print_neutral_metrics(truth, guesses)


@torch.inference_mode()
def validate_ood(config):
    args = config.sentiment
    if config.ood_dev is None:
        raise ValueError("Set ood_dev to an independent OOD development corpus.")
    excluded = (args.train, args.dev, args.test, *args.ap_ood["aux_train"])
    if config.ood_dev.resolve() in {Path(path).resolve() for path in excluded}:
        raise ValueError("ood_dev must be separate from sentiment train/dev/test and AUX training files.")
    dev = c.load_data(args.dev, "valid")
    if not dev:
        raise ValueError("The development set is empty.")
    proxy = load_aux_data([config.ood_dev])
    id_texts = {" ".join(text.split()) for text, _, _ in dev}
    if any(" ".join(text.split()) in id_texts for text, _ in proxy):
        raise ValueError("The OOD proxy includes SST development sentences.")
    device = c.get_device(args)
    model, detector, threshold = load_ood(args, device, c.sentiment_digest(args))

    def scores(data):
        loader = c.make_loader(data, args, labeled=False, batch_size=args.ap_ood["batch_size"])
        return torch.cat([detector(*token_features(model.gpt, batch, device)).cpu()
                          for batch in tqdm(loader, desc="AP-OOD dev", disable=c.TQDM_DISABLE)])

    id_scores, ood_scores = scores(c.unlabeled_text(dev)), scores(proxy)
    id_rejected, ood_detected = ood_rejections(id_scores, threshold), ood_rejections(ood_scores, threshold)
    print(f"AP-OOD threshold: {threshold:g}")
    print(f"SST dev ID acceptance: {1 - id_rejected.float().mean().item():.2%} "
          f"({len(dev) - int(id_rejected.sum())}/{len(dev)})")
    print(f"OOD proxy recall: {ood_detected.float().mean().item():.2%} "
          f"({int(ood_detected.sum())}/{len(proxy)}) | {config.ood_dev}")
    combined = torch.cat((id_scores, ood_scores))
    if torch.isfinite(combined).all():
        print(f"OOD proxy AUROC: {roc_auc_score([0] * len(dev) + [1] * len(proxy), combined.numpy()):.4f}")


def print_neutral_metrics(truth, guesses, *, title="Neutral"):
    true_neutral = sum(truth)
    predicted_neutral = sum(guesses)
    matched = sum(a and b for a, b in zip(truth, guesses))
    precision = f"{matched / predicted_neutral:.2%}" if predicted_neutral else "n/a"
    recall = f"{matched / true_neutral:.2%}" if true_neutral else "n/a"
    print(f"{title} precision {precision} ({matched}/{predicted_neutral}) | "
          f"recall {recall} ({matched}/{true_neutral})")


@torch.inference_mode()
def cascade_batch(sentiment, detector, ood_threshold, neutral, neutral_threshold, ids, mask):
    features = sentiment(ids, mask, return_features=True)
    scores = detector(features["last_hidden_state"], mask)
    rejected = ood_rejections(scores, ood_threshold)
    logits = features["logits"]
    candidates = torch.tensor(OTHER_GRADES, device=ids.device)
    if logits.size(-1) == len(OTHER_GRADES):
        baseline = candidates[logits.argmax(dim=-1)]
        other_logits = logits
    else:
        baseline = logits.argmax(dim=-1)
        other_logits = logits[:, candidates]
    baseline = baseline.masked_fill(rejected, -1)
    predictions = torch.full_like(baseline, -1)
    accepted = ~rejected
    if accepted.any():
        probability = neutral(ids[accepted], mask[accepted]).softmax(dim=-1)[:, 1]
        if not torch.isfinite(probability).all():
            raise FloatingPointError("Non-finite neutral model probability.")
        passed = accepted.nonzero(as_tuple=True)[0]
        is_neutral = probability >= neutral_threshold
        predictions[passed[is_neutral]] = NEUTRAL
        remaining = passed[~is_neutral]
        predictions[remaining] = candidates[other_logits[remaining].argmax(dim=-1)]
    return predictions, baseline


def write_predictions(path, ids, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(("id", "Predicted_Sentiment"))
            writer.writerows(zip(ids, predictions))
        temporary.replace(path)
    print(f"Saved {len(predictions):,} predictions to {path}")


def run_cascade(config, *, validate):
    args = config.sentiment
    device = c.get_device(args)
    digest = c.sentiment_digest(args)
    sentiment, detector, ood_threshold = load_ood(args, device, digest)
    neutral = load_neutral(config.neutral, device, digest)
    data = c.load_data(args.dev, "valid") if validate else c.load_data(args.test, "test")
    if not data:
        raise ValueError("The selected split is empty.")
    truth = [label for _, label, _ in data] if validate else []
    loader = c.make_loader(c.unlabeled_text(data) if validate else data, args, labeled=False)
    ids, results, baseline = [], [], []
    for batch in tqdm(loader, desc="cascade dev" if validate else "cascade test", disable=c.TQDM_DISABLE):
        result, original = cascade_batch(
            sentiment, detector, ood_threshold, neutral, config.neutral_threshold,
            batch["token_ids"].to(device), batch["attention_mask"].to(device),
        )
        ids.extend(batch["sent_ids"])
        results.extend(result.cpu().tolist())
        if validate:
            baseline.extend(original.cpu().tolist())
    if validate:
        before = sum(a == y for a, y in zip(baseline, truth))
        after = sum(a == y for a, y in zip(results, truth))
        print(f"Dev accuracy | AP-OOD + {args.num_labels}-class head {before / len(truth):.2%} ({before}/{len(truth)}) "
              f"| cascade {after / len(truth):.2%} ({after}/{len(truth)})")
        passed = [(y == NEUTRAL, p == NEUTRAL) for y, p in zip(truth, results) if p != -1]
        print_neutral_metrics([y for y, _ in passed], [p for _, p in passed], title="Neutral on accepted ID")
        print(f"SST dev rejected by AP-OOD: {results.count(-1)}/{len(truth)}")
    name = "dev-predictions.csv" if validate else "test-predictions.csv"
    write_predictions(config.output / name, ids, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/neutral_cascade.yaml")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--train-sentiment", dest="mode", action="store_const", const="train_sentiment")
    modes.add_argument("--train-neutral", dest="mode", action="store_const", const="train_neutral")
    modes.add_argument("--fit-ood", dest="mode", action="store_const", const="fit_ood")
    modes.add_argument("--validate-ood", dest="mode", action="store_const", const="validate_ood")
    modes.add_argument("--validate", dest="mode", action="store_const", const="validate")
    modes.add_argument("--predict", dest="mode", action="store_const", const="predict")
    cli = parser.parse_args()
    config = load_config(cli.config)
    c.seed_everything(config.sentiment.seed)
    if cli.mode == "train_sentiment":
        train_sentiment(config)
    elif cli.mode == "train_neutral":
        train_neutral(config)
    elif cli.mode == "fit_ood":
        c.fit_ood(config.sentiment)
    elif cli.mode == "validate_ood":
        validate_ood(config)
    else:
        run_cascade(config, validate=cli.mode == "validate")


if __name__ == "__main__":
    main()
