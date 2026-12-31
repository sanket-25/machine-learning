"""Fine-tune GPT-2 on data/train.jsonl so it replies like "Me".

    python train.py --tiny     quick check on 100 examples
    python train.py            full training

Works on Colab too: put train.py and train.jsonl side by side.
The version with the lowest test loss is saved to my-gpt2/ (or my-gpt2-tiny/).
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

HERE = Path(__file__).resolve().parent
SPEAKER = re.compile(r"^(Friend:|Me:)", re.M)
IGNORE = -100  # tokens with this label don't count towards the loss


def load_split(path, test_share=0.1):
    """Keep the newest conversations of every chat for testing."""
    chats = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            chats[row["chat"]][row["conversation"]].append(row["text"])
    train, test = [], []
    for conversations in chats.values():
        ids = sorted(conversations)  # numbered oldest to newest within a chat
        cut = len(ids) - max(1, round(len(ids) * test_share))
        for i, conv in enumerate(ids):
            (train if i < cut else test).extend(conversations[conv])
    return train, test


def encode(text, tokenizer, max_length):
    """Tokenize one example. Only your replies, and where they end, are learned."""
    parts = SPEAKER.split(text)[1:]  # [speaker, words, speaker, words, ...]
    ids, labels = [], []
    previous = None
    for speaker, words in zip(parts[::2], parts[1::2]):
        tag = tokenizer.encode(speaker)
        body = tokenizer.encode(words)
        ids += tag + body
        # "Friend:" right after your reply teaches the model to stop there.
        labels += tag if previous == "Me:" else [IGNORE] * len(tag)
        labels += body if speaker == "Me:" else [IGNORE] * len(body)
        previous = speaker
    ids.append(tokenizer.eos_token_id)
    labels.append(tokenizer.eos_token_id)
    return ids[-max_length:], labels[-max_length:]  # keep the most recent part


def batches(examples, size, pad_id, device):
    for i in range(0, len(examples), size):
        chunk = examples[i:i + size]
        width = max(len(ids) for ids, _ in chunk)
        yield {
            "input_ids": torch.tensor([ids + [pad_id] * (width - len(ids)) for ids, _ in chunk], device=device),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in chunk], device=device),
            "labels": torch.tensor([lab + [IGNORE] * (width - len(lab)) for _, lab in chunk], device=device),
        }


@torch.no_grad()
def test_loss(model, examples, size, pad_id, device):
    model.eval()
    total = count = 0
    for batch in batches(examples, size, pad_id, device):
        n = (batch["labels"][:, 1:] != IGNORE).sum().item()
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            loss = model(**batch).loss
        total += loss.item() * n
        count += n
    return total / count


@torch.no_grad()
def show_replies(model, tokenizer, texts, count, device):
    model.eval()
    for text in random.sample(texts, min(count, len(texts))):
        start = text.rfind("\nMe:")
        prompt, real = text[:start] + "\nMe:", text[start + 4:]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=900).to(device)
        out = model.generate(**inputs, max_new_tokens=60, do_sample=True, temperature=0.8, top_p=0.9,
                             pad_token_id=tokenizer.eos_token_id)
        reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        reply = SPEAKER.split(reply)[0]
        print(f"\n{prompt[:-4]}\n  >> model: {reply.strip()}\n  >> you:   {real.strip()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiny", action="store_true", help="1 pass over 100 examples")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--model", default="openai-community/gpt2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--samples", type=int, default=5, help="test replies to print at the end")
    args = ap.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = args.data or next((p for p in (HERE / "data/train.jsonl", HERE / "train.jsonl") if p.exists()), None)
    if data is None:
        raise SystemExit("train.jsonl not found: put it next to train.py or in data/")

    train_texts, test_texts = load_split(data)
    out_dir = HERE / "my-gpt2"
    if args.tiny:
        train_texts = random.sample(train_texts, min(100, len(train_texts)))
        test_texts = random.sample(test_texts, min(20, len(test_texts)))
        args.epochs, out_dir = 1, HERE / "my-gpt2-tiny"
    print(f"{len(train_texts)} training and {len(test_texts)} test examples, on {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    pad_id = tokenizer.eos_token_id  # GPT-2 has no pad token; padding is masked out anyway
    train = [encode(t, tokenizer, args.max_length) for t in train_texts]
    test = [encode(t, tokenizer, args.max_length) for t in test_texts]

    steps = math.ceil(len(train) / args.batch_size) * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 20, steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    print(f"before training: test loss {test_loss(model, test, args.batch_size, pad_id, device):.3f}")
    best, step = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        running = seen = 0
        for batch in batches(train, args.batch_size, pad_id, device):
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad()
            running, seen, step = running + loss.item(), seen + 1, step + 1
            if step % 25 == 0:
                print(f"  step {step}/{steps}  training loss {running / seen:.3f}", flush=True)
        current = test_loss(model, test, args.batch_size, pad_id, device)
        note = ""
        if current < best:
            best, note = current, "  <- best so far, saved"
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        print(f"epoch {epoch}: training loss {running / seen:.3f}, test loss {current:.3f}{note}", flush=True)

    if args.samples:
        model = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.float32).to(device)
        show_replies(model, tokenizer, test_texts, args.samples, device)
    print(f"\nBest model (test loss {best:.3f}) is in {out_dir}")


if __name__ == "__main__":
    main()
