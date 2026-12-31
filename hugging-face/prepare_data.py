"""Turn WhatsApp exports (*.txt in this folder) into short Friend:/Me: training examples.

    python prepare_data.py

Writes to data/:
    train.jsonl     one example per line: {"chat": n, "conversation": n, "text": "Friend: ...\\nMe: ..."}
    examples.txt    the same examples, easy to read
    sample_50.txt   50 random examples to check by hand
Names to mask are listed in data/names.txt.
"""
import argparse
import json
import math
import random
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"

STAMP = re.compile(r"^\u200e?(\d{1,2}/\d{1,2}/\d{2}, \d{1,2}:\d{2}\s[AP]M) - (.*)$")

# ---------- messages that are dropped whole ----------
DROP = re.compile(
    r"^(<[^<>]* omitted>|null|You deleted this message|This message was deleted"
    r"|live location shared|location:.*|.*\(file attached\)"
    r"|.* sent ₹[\d,.]+ to .*|POLL:.*|OPTION:.*)$", re.I)
# Long pasted code, job ads and forwards: not something the sender typed.
PASTED = re.compile(
    r"require\(|import React|from flask|<link rel|hiring|\bcandidates?\b|trainer"
    r"|credit card|new user offer|manage personal finances|startups fail|porting code"
    r"|cloudflare activity log|GB RAM|Stride can|first image|tech agencies|sunday plan|destinations|session!"
    r"|school event|mangoes|founder of|दुःखद|pleased to|wordpress project|cable and connector", re.I)
PASTED_MIN_LEN = 250

# ---------- links and masks ----------
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
BARE_URL = re.compile(
    r"(?<![\w@.])(?:[\w-]+\.)+(?:com|net|org|in|io|ai|co|tech|live|social|space|run|info|wellness)\b(?:/\S*)?"
    r"|(?<![\w@.])[\w-]+\.me/\S+", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
UPI = re.compile(r"[\w.-]{3,}@(?:ybl|ibl|axl|upi|paytm|ok\w+)\b", re.I)
PHONE = re.compile(r"(?<![\w.])\+?\d(?:[\s-]?\d){9,13}(?![\w.]*\d)")
PASSWORD = re.compile(r"\b[A-Za-z]{3,}@\d{3,}\S*|\b[A-Za-z]{4,}\d{3,}!|\bPlasma(?:500|\[\]\S*)|\b\d{8}\.(?=\s|$)")
PASSWORD_LABEL = re.compile(r"(\bpass(?:word)?\s*[:=]\s*)\S+", re.I)
MEETING_PIN = re.compile(r"(\bpin\s*:\s*)\d[\d ]+#?", re.I)
LONG_ID = re.compile(r"\b[A-Z]{1,4}\d{7,}\b")
SECRET_WORD = re.compile(r"\b(?:otp|code|pin|password)\b", re.I)
ADDRESS = re.compile(r"^(address\s*:|bank branch\s*:).*(?:\n(?:above|near|opp).*)?", re.I | re.M)
# Short postal addresses: "305 ascot, shastrinagar, Andheri"
STREET = re.compile(r"^\d{1,4} [\w ]+, ?[\w ]*nagar, ?\w+$", re.I | re.M)
HANDLE = re.compile(r"(?<![\w@])@[\w.]{3,}")
COPIED_HEADER = re.compile(r"^\[\d{1,2}:\d{2}\s[AP]M, [\d/]+\] [^:\n]+: ", re.M)

# "Jana" is a surname here, but "jana" is also "to go", so go by the words around it.
JANA = re.compile(
    r"(?<!\w)jana(?= (?:ko|sa|se|aur|bhi|bhai|will|morning|nhi|nahi|free|ne|bola|k[ea] sath|ka status)\b)"
    r"|(?<=\baur )jana\b|(?<=\[NAME\] )(?:jana|gandhi)\b", re.I)


def load_names():
    any_case, capitalised = [], []
    for line in (OUT / "names.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("="):
            capitalised.append(re.escape(line[1:]))
        elif line and not line.startswith("#"):
            any_case.append(line)
    any_case.sort(key=len, reverse=True)
    stretched = ["".join(re.escape(ch) + ("+" if ch != " " else "") for ch in n) for n in any_case]
    # Names inside handles such as sanket25._ go too.
    handles = [re.escape(n) for n in any_case if len(n) >= 6 and " " not in n]
    return (re.compile(rf"(?<!\w)(?:{'|'.join(stretched)})(?:'s)?(?!\w)(?!\s+vihar)", re.I),
            re.compile(rf"(?<!\w)(?:{'|'.join(capitalised)})(?!\w)(?!\s+(?:palkhi|pakhi|Prints))"),
            re.compile(rf"(?<!\w)[\w.]*(?:{'|'.join(handles)})[\w.]*\d[\w.]*", re.I))


def read_messages(path):
    """Yield (time, sender, text); sender is None for system messages."""
    current = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = STAMP.match(line)
        if not m:
            if current:
                current[2] += "\n" + line
            continue
        if current:
            yield tuple(current)
        when = datetime.strptime(re.sub(r"\s", " ", m[1]), "%m/%d/%y, %I:%M %p")
        sender, colon, text = m[2].partition(": ")
        if not colon and m[2].endswith(":"):
            sender, colon = m[2][:-1], ":"
        current = [when, sender, text] if colon and len(sender) <= 40 else [when, None, m[2]]
    if current:
        yield tuple(current)


def clean(text, names, near_secret, stats):
    text = text.replace("<This message was edited>", "")
    text = re.sub(r"@\u2068Meta AI\u2069", "@Meta AI", text)
    text = re.sub(r"@?\u2068.*?\u2069", "[NAME]", text)
    text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text).strip()
    if not text:
        stats["dropped: empty (view-once etc.)"] += 1
        return ""
    if DROP.match(text.split("\n")[0]):
        stats["dropped: media / deleted / attachment"] += 1
        return ""
    if len(text) >= PASTED_MIN_LEN and PASTED.search(text):
        stats["dropped: pasted code / ads / forwards"] += 1
        return ""
    text = COPIED_HEADER.sub("", text)

    def sub(pattern, repl, s, label):
        s, n = pattern.subn(repl, s)
        stats[label] += n
        return s

    text = sub(URL, "", text, "removed: links")
    text = sub(EMAIL, "[EMAIL]", text, "masked: emails")
    text = sub(UPI, "[UPI]", text, "masked: UPI ids")
    text = sub(BARE_URL, "", text, "removed: links")
    text = sub(PASSWORD_LABEL, r"\1[PASSWORD]", text, "masked: passwords")
    text = sub(PASSWORD, "[PASSWORD]", text, "masked: passwords")
    text = sub(PHONE, "[PHONE]", text, "masked: phones")
    text = sub(MEETING_PIN, r"\1[CODE]", text, "masked: codes / OTPs")
    text = sub(LONG_ID, "[CODE]", text, "masked: codes / OTPs")
    text = sub(ADDRESS, r"\1 [ADDRESS]", text, "masked: addresses")
    text = sub(STREET, "[ADDRESS]", text, "masked: addresses")
    if near_secret:
        text = sub(re.compile(r"(?<!localhost:)(?<![\w.₹])\d{4,8}(?![\w.]*\d)(?!\s*(?:rs|k)\b)"), "[CODE]", text, "masked: codes / OTPs")
    else:  # a bare 6-digit number is an OTP, meeting code or pincode
        text = sub(re.compile(r"^\d{6}$", re.M), "[CODE]", text, "masked: codes / OTPs")
    any_case, capitalised, handles = names
    text = sub(HANDLE, "[NAME]", text, "masked: names")
    for pattern in (handles, any_case, capitalised, JANA):
        text = sub(pattern, "[NAME]", text, "masked: names")
    text = re.sub(r"\[NAME\](?:[ _]+\[NAME\])+", "[NAME]", text)

    lines = (re.sub(r"[ \t\u202f\xa0]+", " ", ln).strip() for ln in text.split("\n"))
    return "\n".join(ln for ln in lines if ln)


def conversations(path, me, names, gap, stats):
    """Yield conversations as lists of [speaker, text] with alternating speakers."""
    turns, last, secret_at = [], None, None
    for when, sender, raw in read_messages(path):
        if sender is None:
            stats["dropped: system messages"] += 1
            continue
        stats["messages"] += 1
        if SECRET_WORD.search(raw):
            secret_at = when
        near_secret = secret_at is not None and abs(when - secret_at) <= timedelta(minutes=5)
        text = clean(raw, names, near_secret, stats)
        # Dropped messages still count as activity when measuring the gap.
        if last and abs(when - last) > gap:
            if turns:
                yield turns
            turns = []
        last = when
        if not text:
            continue
        speaker = "Me" if sender == me else "Friend"
        if turns and turns[-1][0] == speaker:
            turns[-1][1] += "\n" + text
        else:
            turns.append([speaker, text])
    if turns:
        yield turns


def cut(turns, min_turns, max_turns):
    """Split into non-overlapping pieces of min..max turns, each ending with Me."""
    if turns and turns[-1][0] == "Friend":
        turns = turns[:-1]
    if len(turns) < min_turns:
        return []
    lead = turns[0][0] == "Me"  # one extra turn in the first piece
    pairs = len(turns) // 2
    pieces = math.ceil((pairs + lead) / (max_turns // 2))
    base, extra = divmod(pairs, pieces)
    sizes = [base + (i >= pieces - extra) for i in range(pieces)]
    out, pos = [], 0
    for i, size in enumerate(sizes):
        end = pos + 2 * size + (lead and i == 0)
        out.append(turns[pos:end])
        pos = end
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--me", default="S∆NKET", help="your name exactly as it appears in the exports")
    ap.add_argument("--gap-hours", type=float, default=3, help="silence that starts a new conversation")
    ap.add_argument("--min-turns", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="change it to get another random sample")
    args = ap.parse_args()

    names, stats, examples, conv_id = load_names(), Counter(), [], 0
    for chat, path in enumerate(sorted(HERE.glob("*.txt")), 1):
        before = len(examples)
        for turns in conversations(path, args.me, names, timedelta(hours=args.gap_hours), stats):
            conv_id += 1
            pieces = cut(turns, args.min_turns, args.max_turns)
            stats["your replies in too-short conversations"] += 0 if pieces else sum(s == "Me" for s, _ in turns)
            for piece in pieces:
                stats["your replies"] += sum(s == "Me" for s, _ in piece)
                stats[f"examples with {len(piece)} turns"] += 1
                examples.append({"chat": chat, "conversation": conv_id, "text": "\n".join(f"{s}: {t}" for s, t in piece)})
        print(f"{path.name:14} {len(examples) - before:5} examples")

    with open(OUT / "train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    def readable(items):
        return "\n\n".join(f"--- {n} ---\n{ex['text']}" for n, ex in items) + "\n"

    numbered = list(enumerate(examples, 1))
    (OUT / "examples.txt").write_text(readable(numbered), encoding="utf-8")
    sample = random.Random(args.seed).sample(numbered, min(50, len(numbered)))
    (OUT / "sample_50.txt").write_text(readable(sample), encoding="utf-8")

    print(f"\n{len(examples)} examples from {conv_id} conversations")
    for key in sorted(stats):
        print(f"  {key:42} {stats[key]}")


if __name__ == "__main__":
    main()
