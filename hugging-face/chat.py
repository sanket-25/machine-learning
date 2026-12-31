"""Chat with your fine-tuned GPT-2. You type as the friend; the model answers as you.

    python chat.py
    python chat.py --temperature 0.6     safer, more predictable replies

Type /reset to start a new conversation and /quit to leave. Nothing is saved.
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

HERE = Path(__file__).resolve().parent


def reply(model, tokenizer, history, temperature=0.75, top_p=0.9, max_new_tokens=60):
    """history is a list of (speaker, text) ending with a Friend message."""
    prompt = "\n".join(f"{speaker}: {text}" for speaker, text in history) + "\nMe:"
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"][:, -900:].to(model.device)
    out = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
        do_sample=True, temperature=temperature, top_p=top_p,
        stop_strings=["\nFriend:", "\nMe:"], tokenizer=tokenizer,
        pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text.split("\nFriend:")[0].split("\nMe:")[0].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=HERE / "my-gpt2")
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--turns", type=int, default=7, help="how many recent messages the model sees")
    args = ap.parse_args()
    if not args.model.is_dir():
        raise SystemExit(f"No model folder at {args.model}")

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    if torch.cuda.is_available():
        model.to("cuda")

    print("Type a message as your friend. /reset starts over, /quit leaves.\n")
    history = []
    while True:
        try:
            message = input("Friend: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message == "/quit":
            break
        if message == "/reset":
            history = []
            print("(new conversation)\n")
            continue
        if not message:
            continue
        history = (history + [("Friend", message)])[-args.turns:]
        answer = reply(model, tokenizer, history, args.temperature)
        print(f"Me: {answer or '(no reply)'}\n")
        if answer:
            history.append(("Me", answer))


if __name__ == "__main__":
    main()
