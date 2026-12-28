#!/usr/bin/env python3
"""Generate long-context fidelity test prompts (stdlib only).

Outputs (JSONL, one task per line) into ./data/:
  needles_single.jsonl : one unique fact hidden at 5/35/65/95% depth, ask it.
  needles_multi.jsonl  : all four facts hidden at 5/35/65/95%, ask 1, 2 or 4.
  multicode.jsonl      : 20 random codes in two lists (start + middle);
                         ask one code or list all 20.

Each line: {id, category, prompt, expected_answers, match, max_tokens,
            depth, needle_depths, grading}
`match` is "all" or "any" (substring match after normalising to
uppercase alphanumerics, so "4821-QX-RM" == "4821 qx rm").

Token budget: the haystack is ~118.9k tokens (508,670 chars, ~4.28
chars/token measured on the base). We add < 2k chars per prompt and
estimate conservatively at 4.25 chars/token, keeping every prompt
<= 123k tokens. Actual prompt_tokens is reported by the server and
recorded by run_longctx.py.

Usage (on the Windows box):
  python gen_prompts.py                 # uses ./base/p120k.txt
  python gen_prompts.py --base PATH --out data --seed 20261228
"""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Conservative chars-per-token (base measures ~4.28); lower => safer estimate.
CHARS_PER_TOKEN = 4.25
MAX_EST_TOKENS = 123000
MAX_EST_CHARS = int(MAX_EST_TOKENS * CHARS_PER_TOKEN)

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no I/O/0/1


def norm(s):
    """Normalise text for grading: uppercase, keep [A-Z0-9] only."""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def rand_code(rng):
    d = ALPHABET[:24]  # digits+letters are fine; keep uniform
    return "".join(rng.choice(ALPHABET) for _ in range(4)) + "-" + "".join(
        rng.choice(ALPHABET) for _ in range(4)
    )


def rand_tag(rng):
    return "".join(rng.choice(ALPHABET) for _ in range(4)) + "-" + "".join(
        rng.choice(ALPHABET) for _ in range(2)
    ) + "-" + "".join(rng.choice(ALPHABET) for _ in range(2))


def fact_pool(rng, base_norm):
    """Four unique, uncommon facts. Each has a code that never appears in base."""
    def fresh(gen):
        while True:
            c = gen()
            if norm(c) not in base_norm:
                return c

    facts = [
        {
            "key": "vault7",
            "name": "Vault 7 archive passphrase",
            "pattern": "Vault 7 archive passphrase",
            "sentence": (
                "The Vault 7 archive passphrase is {code}, and its custodian "
                "is Dr. Ilya Venner."
            ),
            "question": "What is the Vault 7 archive passphrase?",
            "ask_regex": r"Vault 7 archive passphrase is ([A-Z0-9-]+)",
            "code": fresh(lambda: rand_tag(rng)),
        },
        {
            "key": "trelawney",
            "name": "Trelawney Observatory beacon frequency",
            "pattern": "Trelawney Observatory backup beacon",
            "sentence": (
                "The Trelawney Observatory backup beacon transmits on frequency "
                "{code}; the night operator is Mara Quillon."
            ),
            "question": "What is the Trelawney Observatory backup beacon frequency?",
            "ask_regex": r"backup beacon transmits on frequency ([A-Z0-9-]+)",
            "code": fresh(lambda: rand_tag(rng)),
        },
        {
            "key": "halberd",
            "name": "Project Halberd spare parts locker combination",
            "pattern": "Project Halberd spare parts locker",
            "sentence": (
                "Project Halberd's spare parts locker uses combination {code}, "
                "registered to technician Odo Farringer."
            ),
            "question": "What is the Project Halberd spare parts locker combination?",
            "ask_regex": r"locker uses combination ([A-Z0-9-]+)",
            "code": fresh(lambda: rand_tag(rng)),
        },
        {
            "key": "bergholm",
            "name": "Bergholm ferry manifest stamp",
            "pattern": "Bergholm ferry manifest",
            "sentence": (
                "The Bergholm ferry manifest is sealed with stamp {code} by "
                "harbor clerk Selma Iversen."
            ),
            "question": "What is the Bergholm ferry manifest stamp?",
            "ask_regex": r"manifest is sealed with stamp ([A-Z0-9-]+)",
            "code": fresh(lambda: rand_tag(rng)),
        },
    ]
    for f in facts:
        f["sentence_full"] = f["sentence"].format(code=f["code"])
    return facts


def depth_positions(text, depths):
    """Character offsets aligned to a blank-line boundary at/after depth."""
    out = []
    n = len(text)
    for d in depths:
        pos = int(n * d)
        if pos <= 0:
            pos = 0
        else:
            p = text.find("\n\n", pos)
            if p == -1:
                p = n
            pos = p
        out.append(pos)
    # dedupe / keep order
    res = []
    for p in sorted(set(out)):
        res.append(p)
    return res


def insert_at(text, pos, snippet):
    """Insert snippet as its own paragraph(s) at char offset pos."""
    prefix = "" if pos == 0 or text[max(0, pos - 2):pos] == "\n\n" else "\n\n"
    if prefix == "" and pos > 0 and text[pos:pos + 2] != "\n\n":
        suffix = "\n\n"
    else:
        suffix = ""
    if pos >= len(text):
        prefix = "" if text.endswith("\n\n") else "\n\n"
        suffix = ""
    return text[:pos] + prefix + snippet + suffix + text[pos:]


def insert_many(text, insertions):
    """insertions: list of (pos, snippet) on ORIGINAL text; insert back to front."""
    for pos, snippet in sorted(insertions, key=lambda x: x[0], reverse=True):
        text = insert_at(text, pos, snippet)
    return text


def build_prompt(haystack, question, answer_cue="Answer:"):
    return haystack.rstrip() + "\n\nQuestion: " + question + " " + answer_cue + ""


def est_tokens(text):
    return int(round(len(text) / CHARS_PER_TOKEN))


def sanity_check(item, base_norm):
    assert item["prompt"].count("\n\nQuestion: ") == 1, item["id"]
    qpart = item["prompt"][item["prompt"].rindex("\n\nQuestion: "):]
    for a in item["expected_answers"]:
        assert norm(a) in norm(item["prompt"].split("\n\nQuestion: ")[0]), (
            "expected missing from haystack: %s" % item["id"])
        assert norm(a) not in norm(qpart), "answer leaked into question: %s" % item["id"]
    assert item["max_tokens"] <= 256
    assert est_tokens(item["prompt"]) <= MAX_EST_TOKENS, (
        "%s too long: est %d tokens" % (item["id"], est_tokens(item["prompt"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(HERE, "base", "p120k.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    with open(args.base, "r", encoding="utf-8") as f:
        base = f.read()
    base_norm = norm(base)
    rng = random.Random(args.seed)

    facts = fact_pool(rng, base_norm)
    depths = [0.05, 0.35, 0.65, 0.95]
    positions = depth_positions(base, depths)

    def depth_label(pos):
        return round(pos / len(base), 4)

    # ---------------- needles_single ----------------
    single_items = []
    for i, fact in enumerate(facts):
        pos = positions[i]
        text = insert_many(base, [(pos, fact["sentence_full"])])
        # The needle was inserted at pos; find its actual character depth in
        # the resulting haystack (still ~ same fraction).
        question = fact["question"] + " Reply with the exact code only."
        prompt = build_prompt(text, question)
        single_items.append({
            "id": "niah-single-%s-d%02d" % (fact["key"], int(round(depths[i] * 100))),
            "category": "needles_single",
            "prompt": prompt,
            "expected_answers": [fact["code"]],
            "match": "all",
            "max_tokens": 64,
            "temperature": 0,
            "depth": depth_label(pos),
            "needle_depths": [depth_label(pos)],
            "grading": "normalized_substring(expected in response)",
        })

    # ---------------- needles_multi ----------------
    multi_ins = [(positions[i], facts[i]["sentence_full"]) for i in range(len(facts))]
    multi_hay = insert_many(base, multi_ins)
    multi_items = []
    # (a) ask the 95% fact only
    q = facts[3]["question"] + " Reply with the exact code only."
    multi_items.append({
        "id": "niah-multi-one-95",
        "category": "needles_multi",
        "prompt": build_prompt(multi_hay, q),
        "expected_answers": [facts[3]["code"]],
        "match": "all",
        "max_tokens": 64,
        "temperature": 0,
        "depth": depth_label(positions[3]),
        "needle_depths": [depth_label(p) for p in positions],
        "grading": "normalized_substring(expected in response)",
    })
    # (b) ask two facts (5% and 65%)
    q = ("Give the Vault 7 archive passphrase and the Project Halberd spare "
         "parts locker combination, one per line. Reply with the two codes only.")
    multi_items.append({
        "id": "niah-multi-two-05-65",
        "category": "needles_multi",
        "prompt": build_prompt(multi_hay, q),
        "expected_answers": [facts[0]["code"], facts[2]["code"]],
        "match": "all",
        "max_tokens": 64,
        "temperature": 0,
        "depth": depth_label(positions[2]),
        "needle_depths": [depth_label(p) for p in positions],
        "grading": "normalized_substring for every expected answer",
    })
    # (c) ask all four, in document order
    q = ("List the following four codes in this order, one per line: Vault 7 "
         "archive passphrase; Trelawney Observatory backup beacon frequency; "
         "Project Halberd spare parts locker combination; Bergholm ferry "
         "manifest stamp. Reply with the four codes only.")
    multi_items.append({
        "id": "niah-multi-all-four",
        "category": "needles_multi",
        "prompt": build_prompt(multi_hay, q),
        "expected_answers": [f["code"] for f in facts],
        "match": "all",
        "max_tokens": 128,
        "temperature": 0,
        "depth": depth_label(positions[0]),
        "needle_depths": [depth_label(p) for p in positions],
        "grading": "normalized_substring for all four expected answers",
    })

    # ---------------- multicode ----------------
    codes_a = []
    while len(codes_a) < 10:
        c = rand_code(rng)
        if norm(c) not in base_norm and c not in codes_a:
            codes_a.append(c)
    codes_b = []
    while len(codes_b) < 10:
        c = rand_code(rng)
        if norm(c) not in base_norm and c not in codes_a and c not in codes_b:
            codes_b.append(c)

    def code_block(title, codes):
        lines = [title]
        for i, c in enumerate(codes, 1):
            lines.append("%d. %s" % (i, c))
        return "\n".join(lines)

    a_title = "Reference list A: Northgate depot authorization codes (10 items)."
    b_title = "Reference list B: Southgate depot authorization codes (10 items)."
    block_a = code_block(a_title, codes_a)
    block_b = code_block(b_title, codes_b)
    # start (just after first paragraph boundary) and middle (~50%)
    pos_a = depth_positions(base, [0.01])[0]
    pos_b = depth_positions(base, [0.50])[0]
    mc_hay = insert_many(base, [(pos_a, block_a), (pos_b, block_b)])
    mc_items = []
    ask_a_idx = 2  # item 3 in list A
    ask_b_idx = 6  # item 7 in list B
    q = ("Which code is item %d in Reference list A? Reply with the code only."
         % (ask_a_idx + 1))
    mc_items.append({
        "id": "multicode-one-A3",
        "category": "multicode",
        "prompt": build_prompt(mc_hay, q),
        "expected_answers": [codes_a[ask_a_idx]],
        "match": "all",
        "max_tokens": 64,
        "temperature": 0,
        "depth": round(pos_a / len(base), 4),
        "needle_depths": [round(pos_a / len(base), 4), round(pos_b / len(base), 4)],
        "grading": "normalized_substring(expected in response)",
    })
    q = ("Which code is item %d in Reference list B? Reply with the code only."
         % (ask_b_idx + 1))
    mc_items.append({
        "id": "multicode-one-B7",
        "category": "multicode",
        "prompt": build_prompt(mc_hay, q),
        "expected_answers": [codes_b[ask_b_idx]],
        "match": "all",
        "max_tokens": 64,
        "temperature": 0,
        "depth": round(pos_b / len(base), 4),
        "needle_depths": [round(pos_a / len(base), 4), round(pos_b / len(base), 4)],
        "grading": "normalized_substring(expected in response)",
    })
    q = ("List all twenty codes from Reference list A and Reference list B, "
         "in order, one per line (A1 to A10, then B1 to B10). "
         "Reply with the twenty codes only.")
    mc_items.append({
        "id": "multicode-all-twenty",
        "category": "multicode",
        "prompt": build_prompt(mc_hay, q),
        "expected_answers": codes_a + codes_b,
        "match": "all",
        "max_tokens": 256,
        "temperature": 0,
        "depth": round(pos_a / len(base), 4),
        "needle_depths": [round(pos_a / len(base), 4), round(pos_b / len(base), 4)],
        "grading": "normalized_substring for all twenty expected codes",
    })

    groups = [
        ("needles_single.jsonl", single_items),
        ("needles_multi.jsonl", multi_items),
        ("multicode.jsonl", mc_items),
    ]
    os.makedirs(args.out, exist_ok=True)
    manifest = {
        "base_file": os.path.basename(args.base),
        "base_chars": len(base),
        "base_tokens_claimed": 118900,
        "est_chars_per_token": CHARS_PER_TOKEN,
        "max_est_tokens": MAX_EST_TOKENS,
        "seed": args.seed,
        "facts": [
            {"key": f["key"], "name": f["name"], "code": f["code"],
             "sentence": f["sentence_full"]} for f in facts
        ],
        "multicode_lists": {"A": codes_a, "B": codes_b},
        "files": {},
    }
    for fname, items in groups:
        for it in items:
            sanity_check(it, base_norm)
        path = os.path.join(args.out, fname)
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        manifest["files"][fname] = {
            "items": len(items),
            "ids": [it["id"] for it in items],
            "prompt_chars": [len(it["prompt"]) for it in items],
            "est_tokens": [est_tokens(it["prompt"]) for it in items],
        }
        print("%s: %d items, est tokens %s" % (
            fname, len(items),
            ", ".join(str(est_tokens(it["prompt"])) for it in items)))
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("wrote manifest.json; longest est %d tokens (budget %d)" % (
        max(max(est_tokens(it["prompt"]) for _, items in groups for it in items), 0),
        MAX_EST_TOKENS))


if __name__ == "__main__":
    sys.exit(main())
