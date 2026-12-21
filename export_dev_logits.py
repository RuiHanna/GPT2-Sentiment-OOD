"""Export development-set sentiment predictions and scores without AP-OOD."""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

import classifier as c
from evaluate_ood import read_table, unique_ids, write_error_report as write_csv


def coral_log_probabilities(logits):
    # P(Y=k) is the difference between consecutive cumulative probabilities.
    cumulative = logits.double().sigmoid()
    one = torch.ones_like(cumulative[:, :1])
    zero = torch.zeros_like(one)
    probabilities = torch.cat((one, cumulative), dim=1) - torch.cat((cumulative, zero), dim=1)
    return probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()


@torch.inference_mode()
def export_dev_logits(args, output):
    checkpoint = Path(args.output) / args.checkpoint
    if output.resolve() in {Path(args.dev).resolve(), checkpoint.resolve()}:
        raise ValueError("The export path must differ from the development data and checkpoint.")
    dev = read_table(args.dev, ("id", "sentence", "sentiment"))
    ids = unique_ids(dev, "dev")
    originals = {sample_id: row["sentence"] for sample_id, row in zip(ids, dev)}
    data = [(originals[sample_id].lower().strip(), int(row["sentiment"]), sample_id)
            for sample_id, row in zip(ids, dev)]

    device = c.get_device(args)
    model = c.load_sentiment_checkpoint(args, device)
    loader = c.make_loader(data, args)
    score_column = "log_prob" if model.loss_type == "coral" else "logit"
    columns = ("id", "sentence", "Predicted_Sentiment", "True_Sentiment",
               *(f"{score_column}_{i}" for i in range(args.num_labels)))
    rows = []
    correct = 0
    for batch in tqdm(loader, desc="dev logits", disable=c.TQDM_DISABLE):
        logits, predictions = c.predict_batch(model, batch["token_ids"].to(device),
                                              batch["attention_mask"].to(device), None, None)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite sentiment logits on the development set.")
        scores = coral_log_probabilities(logits) if model.loss_type == "coral" else logits
        for sample_id, prediction, label, values in zip(
            batch["sent_ids"], predictions.cpu().tolist(), batch["labels"].tolist(), scores.cpu().tolist()
        ):
            correct += prediction == label
            rows.append((sample_id, originals[sample_id], prediction, label, *values))

    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows, columns=columns)
    print(f"Checkpoint: {checkpoint}")
    print(f"Dev accuracy without AP-OOD: {correct / len(rows):.2%} ({correct}/{len(rows)})")
    print(f"Saved {len(rows):,} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Experiment YAML pointing to the sentiment checkpoint.")
    parser.add_argument("--output", type=Path, help="Defaults to <paths.output>/dev-logits.csv.")
    options = parser.parse_args()
    args = c.load_experiment(options.config)
    export_dev_logits(args, options.output or (Path(args.output) / "dev-logits.csv"))


if __name__ == "__main__":
    main()
