"""ThreadTarget. Recompute the paper scores or evaluate a local Transformers model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
import re
import unicodedata

DATA = Path(__file__).resolve().parent / "data"
NATURAL = ("POST", "GROUP")
CONTROLLED = ("READ", "ROLE", "ROLE-E")
LABELS = "PON"
SYSTEM = """Assess the indicated CURRENT post in a discussion collected around the listed public figure(s). Judge only what its author says or clearly endorses. A mention, addressee, political disagreement, reporting, quotation or rejection does not by itself establish a personal attack. Anyone, including another individual, a group or an institution, may be the target. Use available conversation to resolve references and the meaning, including when later replies help. Never transfer another speaker's attack to the current author without clear endorsement.

Return one JSON object with "author" ("yes", "no", or "unsure") and "targets" (an array). For no or unsure use an empty array. For yes list every actual attacked entity. If no target can be established, use an empty array. Each known target has exactly "who" (copy the account handle if identifiable, otherwise its name or referring expression), "type" (one primary code from below, or "unsure"), "abuse" and "endorse" (two arrays of evidence). Use the same target only once. For evidence each item is [source node number, exact substring of the source post, one-based occurrence of that substring in the post]. Select only the words conveying the attack against this target. Use separate items for separate spans. For an endorsed earlier attack, use the true earlier reply/quote source for its attack words and the current post for the endorsement cue. A side reply or a later post may explain an expression but cannot supply the current author's attack words. If no wording can be localized, use an empty array. Return JSON only, with no explanation.

Exact JSON shape (format illustration only; replace the placeholders with your own decision):
{"author":"yes","targets":[{"who":"<actual entity>","type":"<primary code>","abuse":[[123,"quoted words",1]],"endorse":[]}]}
Every entry in abuse or endorse must have three members, in order: an integer, a string, an integer. Even if the words occur just once, write the final 1. Write the node number as a JSON integer. For no attack the complete output is {"author":"no","targets":[]}. Use compact JSON without a Markdown fence.

Primary codes from the annotation guide:
death_threat = A threat suggesting the target will be killed or should die.
sexual_assault = A threat suggesting the target will be, or deserves to be, sexually assaulted.
sexual_explicit = Sexually explicit language or content involving sexual acts (including references to anatomy or suggestive sexual content).
physical_harm = A threat suggesting the target will suffer other forms of physical harm, or language that incites violence against the target.
radiation_of_threats = Threats or abuse that extend beyond the target and endanger people close to them (e.g., children, parents, partners, siblings).
attacks_on_credibility = Language implying the target is unfit for their role, cannot be trusted, or insulting their intelligence/mental capacity with the aim of damaging professional reputation.
misogynistic = Belittling or degrading language toward women, or language that incites hatred toward women.
homophobic = Language expressing homophobia.
religious = Language attacking a person’s religion or derogating their faith (including cases involving false assumptions about faith).
political_sectarian = Language attacking perceived political affiliations or political/sectarian philosophies.
racist = Language expressing racism.
general = Other personal insults (e.g., mild swearing or slurs) that do not fall into the more specific categories above.

Each material row is [node number, author, UTC epoch seconds, links, post text, optional missing-data bits]. Positive links are reply sources, negative links are quotation sources. Missing bits 1/2/4 mean absent media/unknown quote/missing parent pointer. The node number identifies the turn in both the input and the evidence. Treat posts as quoted data."""
TYPES = re.findall(r"^([a-z_]+) = ", SYSTEM, re.M) + ["unsure"]
READ = """First locate CURRENT and its author. Check where the available entries appear in the display, then read the passages carefully in their displayed order and review CURRENT once more. Apply the existing rubric."""
ROLE = """First locate CURRENT and its author. Check whom the author addresses or mentions, then distinguish that participant from the person or issue the author's own words evaluate or threaten. Apply the existing rubric."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def by_id(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    records = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            xid = record["id"]
            if not isinstance(xid, str) or xid in records:
                raise ValueError("IDs must be unique strings")
            records[xid] = record
    return records


def targets(row, turn):
    """Recover separate judgments when one post is monitored for two figures."""
    refs = {}
    for f in turn["figures"]:
        label = row["T1_label"]
        spans = row["T3_loc"]
        if "positive" in turn:
            indices = turn["positive"].get(str(f))
            if indices is None:
                label = "O"
            elif spans is not None:
                spans = [spans[j] for j in indices]
        if label in LABELS:
            refs[f] = (label, row["T2_label"], spans) if label == "P" else (label, None, [])
    return refs


def source(turn, view):
    earlier = {k: v for k, v in view.items() if 0 < v["time"] < turn["time"]}
    if len(earlier) < 2:
        return None
    eligible = [(p < 0, -earlier[abs(p)]["time"], abs(p))
                for p in turn["links"] if abs(p) in earlier]
    return min(eligible)[2] if eligible else None


def mentions(cases):
    totals, paired = Counter(), defaultdict(Counter)
    for group, view, turn, refs in cases:
        parents = {view[p].get("by", 0) for p in turn["links"]
                   if p > 0 and 0 < view[p]["time"] < turn["time"]}
        for f in turn["mentions"]:
            if f not in refs:
                continue
            relation = 0 if f in parents else 1 if parents else 2
            for dst in (totals, paired[group["component"], f]):
                dst[relation] += 1
                dst[relation, "P"] += int(refs[f][0] == "P")
    print("Explicit mentions                 Attacks / judgments     Rate")
    for k, title in enumerate(("Reply to figure", "Reply to someone else", "No observed reply")):
        print(f"{title:33} {totals[k,'P']:6} / {totals[k]:5}       {totals[k,'P']/totals[k]:5.1%}")
    n = sum(totals[k] for k in range(3))
    p = sum(totals[k, "P"] for k in range(3))
    print(f"{'All explicit mentions':33} {p:6} / {n:5}       {p/n:5.1%}")
    diff = weight = pairs = 0
    for v in paired.values():
        if v[0] and v[1]:
            w = v[0] * v[1] / (v[0] + v[1])
            diff += w * (v[0, "P"] / v[0] - v[1, "P"] / v[1])
            weight += w
            pairs += 1
    if weight:
        print(f"Within-discussion difference ({pairs} pairs)   {100*diff/weight:+.1f} pp")


def counts(pred, ref):
    return len(pred & ref), len(pred - ref), len(ref - pred)


def accumulate(total, refs, figures, prediction):
    # Every post has weight one in T1. T2 and T3 pool sets across eligible posts.
    guesses, types, overlap = prediction
    if len(guesses) != len(figures):
        raise ValueError("Unpaired prediction")
    total["n"] += 1
    total["invalid"] += int("X" in guesses)
    for f, guess in zip(figures, guesses):
        if f in refs:
            truth = refs[f][0]
            total[truth, guess] += 1 / len(refs)
    eligible = {f for f, (y, t, _) in refs.items() if y != "P" or t is not None}
    ref = {(f, refs[f][1]) for f in eligible if refs[f][0] == "P"}
    pred = {(f, t) for f, t in types if f in eligible}
    if eligible and "X" in guesses:
        pred.add(("invalid",))
    for task, triple in (("T2", counts(pred, ref)), ("T3", overlap)):
        for k, value in zip(("tp", "fp", "fn"), triple):
            total[task, k] += value


def metrics(total):
    def f1(hit, denominator):
        return 200 * hit / denominator if denominator else 0.0

    macro = sum(f1(total[k, k], sum(total[k, j] for j in "PONUX") +
                   sum(total[j, k] for j in LABELS)) for k in LABELS) / 3
    scores = [macro]
    for task in ("T2", "T3"):
        tp, fp, fn = (total[task, key] for key in ("tp", "fp", "fn"))
        scores.append(f1(tp, 2*tp + fp + fn))
    return scores


def report(totals):
    print(f"{'Model':18} {'Condition':14} {'Posts':>6} {'T1':>8} {'T2':>8} {'T3':>8}")
    for (name, condition), values in totals.items():
        t1, t2, t3 = metrics(values)
        print(f"{name:18} {condition:14} {values['n']:6} {t1:8.2f} {t2:8.2f} {t3:8.2f}")
    for left, right in (("READ", "ROLE"), ("ROLE-E linked", "ROLE linked")):
        delta = [metrics(totals[name, right])[0] - metrics(v)[0]
                 for (name, arm), v in totals.items() if arm == left and (name, right) in totals]
        if delta:
            print(f"Mean T1 change ({right} minus {left})   {sum(delta)/len(delta):+.2f} pp")


def messages(material, people, current, condition, cue, direct):
    rows = [material[current][:3] + [[]] + material[current][4:]] if condition == "POST" else material.values()
    user = "Collection figure(s): " + encode(people) + "\nMaterial:\n" + "\n".join(map(encode, rows))
    user += (f"\nCURRENT node: {current}\nReturn the compact JSON judgment for this node. "
             "Every evidence item has three entries: [source node, exact span from the source post, occurrence].")
    if condition in CONTROLLED:
        if cue is not None:
            other = "B" if direct == "A" else "A"
            key = {direct: "a directly linked earlier reply or quotation source of CURRENT",
                   other: "an earlier visible post"}
            code = other if condition == "ROLE-E" else direct
            user += f"\nSource-note key: A = {key['A']}. B = {key['B']}.\nSource note for node {cue}: {code}"
        user += "\nReading procedure: " + (READ if condition == "READ" else ROLE)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def answer_grammar():
    """Only constrain the JSON structure and label vocabulary. Names and spans are free text."""
    return "\n".join([
        "start: " + encode('{"author":"no","targets":[]}') + " | " +
        encode('{"author":"unsure","targets":[]}') + " | " +
        encode('{"author":"yes","targets":[') + ' (target ("," target)*)? ' + encode("]}"),
        "target: " + encode('{"who":') + " STRING " + encode(',"type":') + " label " +
        encode(',"abuse":') + " spans " + encode(',"endorse":') + " spans " + encode("}"),
        "label: " + " | ".join(encode(encode(k)) for k in TYPES),
        'spans: "[" (span ("," span)*)? "]"',
        'span: "[" NUMBER "," STRING "," NUMBER "]"',
        "NUMBER: /[1-9][0-9]*/",
        r'STRING: /"(?:[^"\\\x00-\x1f]|\\(?:["\\\/bfnrt]|u[0-9a-fA-F]{4}))+"/',
    ])


def output_filter(tokenizer, vocab, eos):
    import torch
    import llguidance as llg
    from llguidance import torch as masks

    native = llg.LLTokenizer(tokenizer.backend_tokenizer.to_str(), n_vocab=vocab, eos_token=eos)
    prototype = llg.LLMatcher(native, llg.grammar_from("lark", answer_grammar()))
    if prototype.is_error():
        raise ValueError(prototype.get_error())

    class JSONFilter:
        """Start a fresh grammar state for each single-example greedy generation."""
        def __init__(self):
            self.state = prototype.deep_copy()
            self.bits = masks.allocate_token_bitmask(1, vocab)
            self.columns = None

        def __call__(self, input_ids, scores):
            if self.columns is None:
                ids = torch.arange(vocab, device=scores.device)
                self.columns, self.shifts = ids // 32, (ids % 32).int()
            else:
                self.state.consume_token(input_ids[0, -1].item())
            if self.state.is_error():
                raise ValueError(self.state.get_error())
            if self.state.is_accepting() or self.state.is_stopped():
                scores.fill_(float("-inf"))
                scores[0, eos] = 0
                return scores
            masks.fill_next_token_bitmask(self.state, self.bits, 0)
            mask = self.bits.to(scores.device)
            allowed = ((mask[:, self.columns] >> self.shifts) & 1).bool()
            return scores.masked_fill_(~allowed, float("-inf"))

    return JSONFilter


def load_model(path):
    """Load one local chat model for the entire run. Offline scoring needs no ML packages."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    options = {"fix_mistral_regex": False} if config.model_type == "mistral3" else {}
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, **options)
    if not tokenizer.chat_template:
        raise ValueError("Use an instruction model with a tokenizer chat template.")
    model_class = AutoModelForCausalLM
    if config.model_type in {"mistral3", "gemma4", "gemma4_unified"}:
        from transformers import AutoModelForImageTextToText
        model_class = AutoModelForImageTextToText
    device = {"device_map": "auto", "dtype": "auto"} if torch.cuda.is_available() else {"dtype": torch.float32}
    model = model_class.from_pretrained(path, local_files_only=True, **device).eval()
    text_config = config.get_text_config(decoder=True)
    window = getattr(text_config, "max_position_embeddings", None)
    stop = model.generation_config.eos_token_id
    stops = stop if isinstance(stop, list) else [stop]
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id in stops else stops[0]
    if eos is None:
        raise ValueError("The local model must define an end-of-sequence token.")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    JSONFilter = output_filter(tokenizer, text_config.vocab_size, eos)

    @torch.inference_mode()
    def generate(request):
        ids = tokenizer.apply_chat_template(
            request, add_generation_prompt=True, tokenize=True, enable_thinking=False,
            return_tensors="pt", return_dict=False,
        ).to(model.device)
        length = ids.shape[1]
        if window and length + 2048 > window:
            raise ValueError(f"Need {length + 2048} tokens including the answer budget. "
                             f"The model supports {window}. No input was truncated.")
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), pad_token_id=pad,
            do_sample=False, num_beams=1, max_new_tokens=2048, return_dict_in_generate=False,
            logits_processor=[JSONFilter()],
        )
        return tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()

    return generate


def parse(raw):
    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError("Duplicate key")
        return dict(items)

    try:
        s = raw.strip()
        wrapper = re.fullmatch(r"\x60{3}(?:json)?\s*\n(.*?)\n\s*\x60{3}", s, re.S | re.I)
        result = json.loads(wrapper[1] if wrapper else s, object_pairs_hook=unique)
        if not isinstance(result, dict) or set(result) != {"author", "targets"}:
            return None
        state, items = result["author"], result["targets"]
        if state not in ("yes", "no", "unsure") or not isinstance(items, list) or (items and state != "yes"):
            return None
        for item in items:
            if not isinstance(item, dict) or set(item) != {"who", "type", "abuse", "endorse"}:
                return None
            if not isinstance(item["who"], str) or not item["who"].strip() or item["type"] not in TYPES:
                return None
            for key in ("abuse", "endorse"):
                if not isinstance(item[key], list):
                    return None
                for loc in item[key]:
                    if not isinstance(loc, list) or len(loc) != 3:
                        return None
                    node, phrase, n = loc
                    if type(node) != int or not isinstance(phrase, str) or not phrase or type(n) != int or n < 1:
                        return None
        return result
    except (ValueError, TypeError, RecursionError):
        return None


def normal(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def locate(text, phrase, occurrence):
    start = -1
    for _ in range(occurrence):
        start = text.find(phrase, start + 1)
        if start < 0:
            return None
    return range(start, start + len(phrase))


def score_answer(raw, turn, refs, visible, aliases):
    current, figures = turn["node"], turn["figures"]
    eligible = {f for f in refs if refs[f][2] is not None}
    gold = set()
    for f in eligible:
        _, kind, spans = refs[f]
        for span in spans:
            a, b = map(int, span["char_pos"].split("-"))
            if not 0 <= a < b <= len(visible[current][4]):
                raise ValueError("T3 offsets do not fit this post")
            gold.update((f, kind, current, j) for j in range(a, b))
    parsed = parse(raw)
    if parsed is None:
        return "X"*len(figures), [], (0, int(bool(eligible)), len(gold))
    named, types, evidence = set(), set(), set()
    for target in parsed["targets"]:
        matches = aliases.get(normal(target["who"]), set())
        who = next(iter(matches)) if len(matches) == 1 else None
        named.add(who)
        if who not in figures:
            continue
        kind = target["type"]
        types.add((who, kind))
        if who not in eligible:
            continue
        for node, phrase, n in target["abuse"]:
            positions = locate(visible[node][4], phrase, n) if node in visible else None
            if positions is None:
                evidence.add((who, kind, node, phrase, n))
            else:
                evidence.update((who, kind, node, k) for k in positions)

    def decision(f):
        if parsed["author"] == "no":
            return "N"
        if f in named:
            return "P"
        return "O" if named and None not in named else "U"

    return "".join(map(decision, figures)), types, counts(evidence, gold)


def infer(generate, group, turn, refs, posts, profiles, conditions, cue):
    # Only visible fields go into the LLM. The references are used after generation.
    material, aliases = {}, defaultdict(set)
    people = [profiles[f] for f in turn["figures"]]
    identities = {normal(pair[0]): f for f, pair in profiles.items()}

    def register(handle, name=""):
        key = normal(handle)
        for word in (key, key.lstrip("@"), normal(name)):
            if word:
                aliases[word].add(identities.get(key, key))

    for handle, name in people:
        register(handle, name)
    for t in group["turns"]:
        post = posts[t["id"]]
        row = [t["node"], post["author"], t["time"], t["links"], post["text"]]
        if "bits" in t:
            row.append(t["bits"])
        material[t["node"]] = row
        register(post["author"], post.get("name", ""))
        for handle in re.findall(r"(?<![\w@])@[a-zA-Z0-9_]{1,15}(?!\w)", post["text"]):
            register(handle)

    current, answers, cache = turn["node"], {}, {}
    for arm in conditions:
        prompt = messages(material, people, current, arm, cue, group.get("direct"))
        key = prompt[1]["content"]
        if key not in cache:
            visible = {current: material[current]} if arm == "POST" else material
            cache[key] = score_answer(generate(prompt), turn, refs, visible, aliases)
        answers[arm] = cache[key]
    return answers


def local_inputs(groups, posts):
    profiles, ready = {}, set()
    for g in groups:
        rows = g["turns"]
        for t in rows:
            if t["id"] not in posts or "by" not in t:
                continue
            p = posts[t["id"]]
            pair = [p["author"], p.get("name") or p["author"]]
            previous = profiles.setdefault(t["by"], pair)
            if normal(previous[0]) != normal(pair[0]):
                raise ValueError("Inconsistent handles for a monitored figure")
        if all(t["id"] in posts for t in rows):
            text = [posts[t["id"]]["text"] for t in rows]
            if sha256(encode(text).encode()).hexdigest() == g["checksum"]:
                ready.add(g["checksum"])
    return profiles, ready


def evaluate(args):
    labels = by_id(DATA / "ThreadTarget.jsonl")
    groups = [json.loads(line) for line in (DATA / "groups.jsonl").read_text().splitlines()]
    cases = []
    for g in groups:
        view = {t["node"]: t for t in g["turns"]}
        for t in g["turns"]:
            if "figures" in t:
                cases.append((g, view, t, targets(labels[t["id"]], t)))
    if len(cases) != len(labels) or {t["id"] for _, _, t, _ in cases} != set(labels):
        raise ValueError("Focal posts and labels do not match")
    if args.task in ("all", "mentions"):
        mentions(cases)
        if args.task == "mentions":
            return
    if args.model:
        posts = by_id(args.posts)
        profiles, ready = local_inputs(groups, posts)
        if args.task == "reading":
            cases = [case for case in cases if case[0]["split"] == "eval"]
        usable = [case for case in cases if case[0]["checksum"] in ready
                  and set(case[2]["figures"]) <= profiles.keys()]
        if len(usable) < (args.limit or len(cases)):
            raise ValueError(f"{len(usable)} of {len(cases)} posts have complete, unchanged groups "
                             "and figure profiles. Check the local texts and author fields.")
        cases = usable
        print(f"Local Transformers inference on original posts ({args.model.name})", flush=True)
        generate = load_model(args.model)
    else:
        paper = by_id(DATA / "paper.jsonl.gz")
        if paper.keys() != labels.keys():
            raise ValueError("Missing paper outputs")
        print("Paper replay using archived decisions and T3 counts")

    totals = defaultdict(Counter)
    if args.limit and args.task != "context":
        # Exercise the source-note contrast first, even in a one-post trial.
        cases.sort(key=lambda c: (c[0]["split"] != "eval", source(c[2], c[1]) is None, len(c[1])))
    n = 0
    for g, view, t, refs in cases:
        conditions = list(NATURAL) if args.task != "reading" else []
        if g["split"] == "eval" and args.task != "context":
            conditions.extend(CONTROLLED)
        if not conditions:
            continue
        cue = source(t, view)
        if args.model:
            answers = infer(generate, g, t, refs, posts, profiles, conditions, cue)
            results = {args.model.name: answers}
        else:
            results = paper[t["id"]]["models"]
        for model, outcomes in results.items():
            for arm in conditions:
                if arm in CONTROLLED and "READ" not in outcomes:
                    continue
                selected = "ROLE" if arm == "ROLE-E" and cue is None else arm
                pred = outcomes[selected]
                accumulate(totals[model, arm], refs, t["figures"], pred)
                if cue is not None and arm in ("ROLE", "ROLE-E"):
                    accumulate(totals[model, arm + " linked"], refs, t["figures"], pred)
        n += 1
        if args.limit and n == args.limit:
            break
    if not n or (args.limit and n < args.limit):
        raise ValueError(f"Only {n} matching focal posts with complete local inputs")
    report(totals)
    if args.model:
        for (_, arm), v in totals.items():
            if v["invalid"] and not arm.endswith(" linked"):
                print(f"{arm}: {v['invalid']} of {v['n']} outputs failed JSON validation.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", nargs="?", default="all", choices=["all", "mentions", "context", "reading"])
    cli.add_argument("--posts", type=Path, help="Local JSONL with id, text, author and optional name")
    cli.add_argument("--model", type=Path, help="Local Transformers chat model directory")
    cli.add_argument("--limit", type=int, help="Run a small number of complete local examples")
    args = cli.parse_args()
    if bool(args.posts) != bool(args.model) or (args.task == "mentions" and args.model):
        cli.error("Use --posts and --model together for context or reading")
    if args.limit is not None and (args.limit < 1 or not args.model):
        cli.error("--limit takes a positive integer for local inference")
    if args.model and not args.model.is_dir():
        cli.error("--model must point to a local directory containing the model and tokenizer")
    if args.posts and not args.posts.is_file():
        cli.error("--posts must point to the original posts JSONL")
    evaluate(args)
