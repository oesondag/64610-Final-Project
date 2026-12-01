"""Checks for data/fictional_v7.json.

    python data/check_v7.py [--tokenizer path/to/tokenizer.json]

Needs only the `tokenizers` package and Qwen3's tokenizer.json (found in the HF cache by default).
Checks, for every item and language:
  - old and new answers (with aliases and case variants) share no first token, using the exact
    prompts convert_fictional.py builds and the same first-token rule as xling/scoring.py
  - the question doesn't contain either answer, and the entity name doesn't contain either answer
  - 5 + 5 training sentences, round-1 and round-2 sentences differ and mention their own answer
  - ids are 1..N and entity names (first word) are unique
Exits non-zero on any failure.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from convert_fictional import TEMPLATE, demo_block, variants  # noqa: E402

L = ("en", "fr", "zh", "fi")


def find_tokenizer():
    pat = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base/snapshots/*/tokenizer.json")
    hits = glob.glob(pat)
    if not hits:
        sys.exit(f"no tokenizer at {pat}; pass --tokenizer")
    return hits[0]


def first_ids(tok, prompt, answers):
    """Same rule as xling.scoring.first_token_ids + _drop_fragments."""
    p = tok.encode(prompt, add_special_tokens=False).ids
    ids = set()
    for a in answers:
        full = tok.encode(prompt + a, add_special_tokens=False).ids
        if full[:len(p)] == p and len(full) > len(p):
            ids.add(full[len(p)])
        else:
            ids.add(tok.encode(a, add_special_tokens=False).ids[0])
    clean = {i for i in ids if "�" not in tok.decode([i])}
    return clean or ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default=str(HERE / "fictional_v7.json"))
    ap.add_argument("--tokenizer", default=None)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer or find_tokenizer())
    data = json.loads(Path(a.src).read_text(encoding="utf-8"))
    items = data["items"]
    errors = []

    def err(i, msg):
        errors.append(f"#{i}: {msg}")

    if [it["id"] for it in items] != list(range(1, len(items) + 1)):
        errors.append("ids are not 1..N")
    if data["item_count"] != len(items):
        errors.append("item_count is wrong")
    firsts = Counter(re.sub(r"^The ", "", it["entity"]).split()[0] for it in items)
    for w, n in firsts.items():
        if n > 1:
            errors.append(f"entity first word {w!r} used {n} times")

    for it in items:
        i, t = it["id"], it["tests"]
        if len(it["round_1"]) != 5 or len(it["round_2"]) != 5:
            err(i, "needs 5 sentences per round")
        if any(a == b for a, b in zip(it["round_1"], it["round_2"])):
            err(i, "a round-1 sentence equals its round-2 sentence")
        en_new, en_old = t["en"]["answer"].lower(), t["en"]["old_answer"].lower()
        if i > 50:  # the draft items' sentences use other inflections ('pears' for 'pear')
            if not all(en_old in s.lower() for s in it["round_1"]):
                err(i, f"round-1 sentence missing {en_old!r}")
            if not all(en_new in s.lower() for s in it["round_2"]):
                err(i, f"round-2 sentence missing {en_new!r}")
        for lang in L:
            x = t[lang]
            q = x["question"]
            for ans in [x["answer"], x["old_answer"]]:
                if re.search(rf"(?<!\w){re.escape(ans.lower())}(?!\w)", q.lower()):
                    err(i, f"{lang} question contains answer {ans!r}")
                if lang in ("en", "fr") and re.search(rf"(?<!\w){re.escape(ans.lower())}(?!\w)", it["entity"].lower()):
                    err(i, f"entity name contains answer {ans!r}")
            prompt = demo_block(lang) + TEMPLATE[lang].format(q=q)
            new = first_ids(tok, prompt, variants([x["answer"]] + x["aliases"], lang))
            old = first_ids(tok, prompt, variants([x["old_answer"]] + x["old_aliases"], lang))
            shared = new & old
            if shared:
                err(i, f"{lang} old/new share first token(s) {[tok.decode([s]) for s in shared]} "
                       f"({x['old_answer']!r} -> {x['answer']!r})")

    print(f"{len(items)} items, {len(errors)} problems")
    for e in errors:
        print("  " + e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
