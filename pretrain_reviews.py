"""Continue GPT-2 pretraining on a review corpus, then save its backbone."""

import argparse
import math
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from filelock import FileLock
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2TokenizerFast

from config import load_experiment
from models.gpt2 import GPT2Model


def backbone_path(args):
    return Path(args.output) / "self_supervised" / "backbone.pt"


def load_pretrained_backbone(args):
    path = backbone_path(args)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run pretrain_reviews.py with this config first.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["model_size"] != args.model_size or saved["method"] != args.self_supervised["method"]:
        raise ValueError(f"{path} was made with a different model size or self-supervised method.")
    return saved["backbone"]


def tokenize_reviews(tokenizer, options, seed):
    path = Path(options["corpus"])
    with path.open(encoding="utf-8-sig") as stream:
        reviews = [text for line in stream if (text := line.strip())]
    random.Random(seed).shuffle(reviews)
    dapt = options["method"] == "dapt"
    remaining = options["max_tokens"]
    examples = []
    for start in range(0, len(reviews), 256):
        encoded = tokenizer(
            reviews[start:start + 256], add_special_tokens=False, truncation=True,
            max_length=options["max_length"] - int(dapt), return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        for ids in encoded:
            if not ids:
                continue
            if dapt:
                ids = ids[:remaining - 1] + [tokenizer.eos_token_id]
            else:
                ids = ids[:remaining]
            examples.append(ids)
            remaining -= len(ids)
            if remaining < (2 if dapt else 1):
                return examples
    return examples


def pad_batch(examples, pad_id):
    width = max(map(len, examples))
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, example in enumerate(examples):
        ids[i, :len(example)] = torch.as_tensor(example)
        mask[i, :len(example)] = 1
    return ids, mask


def dapt_loss(model, ids, mask):
    hidden = model(ids, mask)["last_hidden_state"]
    valid = mask[:, :-1].bool() & mask[:, 1:].bool()
    logits = model.hidden_state_to_token(hidden[:, :-1][valid])
    return F.cross_entropy(logits, ids[:, 1:][valid])


def contrastive_loss(model, ids, mask, temperature):
    # Independent dropout passes make two views, with other sentences as in-batch negatives.
    first = model(ids, mask)["last_token"]
    second = model(ids, mask)["last_token"]
    with torch.autocast(device_type=ids.device.type, enabled=False):
        scores = F.normalize(first.float(), dim=-1) @ F.normalize(second.float(), dim=-1).T
        scores = scores / temperature
        targets = torch.arange(ids.size(0), device=ids.device)
        return (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2


def train_backbone(args):
    from classifier import get_device, seed_everything

    options = args.self_supervised
    device = get_device(args)
    seed_everything(args.seed)
    model = GPT2Model.from_pretrained(model=args.pretrained, local_files_only=True)
    if options["max_length"] > model.config.max_position_embeddings:
        raise ValueError("self_supervised.max_length exceeds the GPT-2 position embedding table.")
    model.config.gradient_checkpointing = args.gradient_checkpointing
    model.to(device).train()

    tokenizer = GPT2TokenizerFast.from_pretrained(args.pretrained, local_files_only=True)
    examples = tokenize_reviews(tokenizer, options, args.seed)
    contrastive = options["method"] == "contrastive"
    if contrastive and len(examples) % options["batch_size"] == 1:
        examples.pop()  # A single-sentence batch has no in-batch negatives.
    if not examples:
        raise ValueError("The corpus has too few reviews for the selected objective.")
    token_count = sum(map(len, examples))
    loader = DataLoader(examples, batch_size=options["batch_size"], shuffle=True,
                        collate_fn=lambda batch: pad_batch(batch, tokenizer.eos_token_id))
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"],
                                  weight_decay=args.weight_decay)
    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epochs = options["epochs"]
    interactive = sys.stderr.isatty()
    print(f"{options['method']} | {len(examples):,} reviews | {token_count:,} tokens | {device}", flush=True)
    for epoch in range(1, epochs + 1):
        total = 0.0
        description = f"{options['method']} epoch {epoch}/{epochs}"
        batches = tqdm(loader, desc=description, unit="batch", disable=not interactive)
        for step, (ids, mask) in enumerate(batches, 1):
            ids, mask = ids.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                if contrastive:
                    loss = contrastive_loss(model, ids, mask, options["temperature"])
                else:
                    loss = dapt_loss(model, ids, mask)
            value = loss.detach().item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not use_amp)
            scaler.step(optimizer)
            scaler.update()
            total += value
            if interactive:
                batches.set_postfix(loss=f"{value:.4f}", refresh=False)
            elif step == 1 or step % 100 == 0:
                print(f"{description} | batch {step}/{len(loader)} | loss {value:.4f}", flush=True)
        print(f"{description} | mean batch loss {total / len(loader):.4f}", flush=True)
    return {
        "backbone": model.cpu().state_dict(), "model_size": args.model_size,
        "method": options["method"], "options": options, "reviews": len(examples),
        "tokens_per_epoch": token_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the experiment YAML.")
    cli = parser.parse_args()
    args = load_experiment(cli.config)
    if args.self_supervised is None:
        parser.error("Set self_supervised in the experiment YAML.")
    output = backbone_path(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists():
            parser.error(f"{output} already exists. Use a new paths.output for another run.")
        if (Path(args.output) / args.checkpoint).exists():
            parser.error("A sentiment checkpoint already exists here. Choose a new paths.output.")
        saved = train_backbone(args)
        with TemporaryDirectory(dir=output.parent) as directory:
            temporary = Path(directory) / output.name
            torch.save(saved, temporary)
            temporary.replace(output)
    print(f"Saved self-supervised backbone to {output}", flush=True)


if __name__ == "__main__":
    main()
