"""Task A: dictation cleanup. Usage: python cleanup.py <model_id|rules|rules+sage> <p1|p2|-> <tag>
Writes runs/A_<tag>.jsonl (one row per item)."""
import sys, json, re, time
from common import HERE, DEVICE, load_lm, generate

SYS_P1 = """Ты корректор текста, распознанного из речи. Текст уже с пунктуацией и заглавными буквами. Исправь в нём только:
1) слова-паразиты и звуки-заминки (ну, вот, короче, как бы, типа, это самое, то есть, э, ээ, эээ, э-э, эм, ммм) — удаляй их, только если они не несут смысла;
2) случайные повторы слов подряд («мы мы» → «мы»);
3) самоисправления говорящего: «в среду, нет, в четверг» → «в четверг» — оставь только исправленный вариант;
4) явные ошибки распознавания: неверная форма слова, разбитое или склеенное слово («по этому» → «поэтому»), опечатки, неверно записанные названия.
Больше ничего не трогай: не перефразируй, не меняй порядок слов, числа, имена и отрицания, не добавляй новых слов, не меняй пунктуацию без необходимости.
Ответь ТОЛЬКО JSON-массивом правок: [{"from": "точный фрагмент исходного текста", "to": "замена"}]. Для удаления пиши "to": "". Включай в "from" соседние запятые, чтобы после правки пунктуация осталась правильной. Если исправлять нечего, ответь []."""

FEWSHOT = [
    ("Ну, короче, я завтра приду, эээ, к девяти.",
     '[{"from": "Ну, короче, я", "to": "Я"}, {"from": "приду, эээ, к", "to": "приду к"}]'),
    ("Созвон в пятницу, нет, в субботу в полдень.",
     '[{"from": "в пятницу, нет, в субботу", "to": "в субботу"}]'),
    ("Я я отправил письмо в отдел кадры, по этому жду ответа.",
     '[{"from": "Я я", "to": "Я"}, {"from": "в отдел кадры", "to": "в отдел кадров"}, {"from": "по этому", "to": "поэтому"}]'),
    ("Как бы ты поступил на моём месте?", "[]"),
    ("Это самое главное, вот что я хочу сказать.", "[]"),
    ("Скинь, пожалуйста, ммм, таблицу в телеграм.",
     '[{"from": ", ммм,", "to": ""}]'),
]


def msgs_for(prompt, text):
    if prompt == "p3":
        m = [{"role": "system", "content": SYS_P3}]
        for src, ans in FEWSHOT:
            fixed, _ = apply_edits(src, json.loads(ans))
            m += [{"role": "user", "content": src}, {"role": "assistant", "content": fixed}]
        m.append({"role": "user", "content": text})
        return m
    m = [{"role": "system", "content": SYS_P1}]
    if prompt == "p2":
        for src, ans in FEWSHOT:
            m += [{"role": "user", "content": src}, {"role": "assistant", "content": ans}]
    m.append({"role": "user", "content": text})
    return m


def parse_edits(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        edits = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(edits, list):
        return None
    out = []
    for e in edits:
        if not isinstance(e, dict) or "from" not in e:
            return None
        out.append({"from": str(e["from"]), "to": str(e.get("to", "") or "")})
    return out


def tidy(src, out):
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"\s+([,.?!])", r"\1", out)
    out = re.sub(r",\s*,", ",", out)
    out = re.sub(r"^[,\s]+", "", out)
    out = re.sub(r",([.?!])$", r"\1", out)
    if out and src[:1].isupper():
        out = out[0].upper() + out[1:]
    return out


def _find(out, f):
    """exact match, else case-insensitive, else without trailing punctuation. Returns (start, end, stripped_tail)."""
    if not f:
        return None
    i = out.find(f)
    if i >= 0:
        return i, i + len(f), False
    m = re.search(re.escape(f), out, re.I)
    if m:
        return m.start(), m.end(), False
    f2 = f.rstrip(".!? ")
    if f2 and f2 != f:
        m = re.search(re.escape(f2), out, re.I)
        if m:
            return m.start(), m.end(), True
    return None


def apply_edits(src, edits, lenient=True):
    out, applied = src, 0
    for e in edits:
        f, t = e["from"], e["to"]
        if lenient:
            hit = _find(out, f)
        else:
            i = out.find(f) if f else -1
            hit = (i, i + len(f), False) if i >= 0 else None
        if hit:
            a, b, stripped = hit
            if stripped:
                t = t.rstrip(".!? ")
            out = out[:a] + t + out[b:]
            applied += 1
    return tidy(src, out) if applied else src, applied


SYS_P3 = SYS_P1.split("Ответь ТОЛЬКО")[0] + "Ответь ТОЛЬКО исправленным текстом, без пояснений. Если исправлять нечего, повтори текст без изменений."


# --- rules baseline ---
HES = r"(?:э+|ээ+|э-э|эм+|м+м|ммм+)"
FILL = r"(?:ну|вот|короче|типа|как бы|это самое|в общем|" + HES + r")"


PAREN = {"пожалуйста", "слушай", "смотри", "кстати", "например"}


def rules(src):
    s = src
    # leading chain of fillers: "Ну вот, короче, я" -> "я"
    s2 = re.sub(r"^(?:" + FILL + r")(?:[ ,]+(?:" + FILL + r"))*\s*,\s*", "", s, flags=re.I)
    if s2 == s:
        s2 = re.sub(r"^(?:(?:ну|короче|типа|" + HES + r")\s+)+(?=\w)", "", s2, flags=re.I)
    s = s2
    # mid-sentence ", filler," (chains too)
    s = re.sub(r"(\w+)?,\s*(?:" + FILL + r")(?:\s*,\s*(?:" + FILL + r"))*\s*,\s*",
               lambda m: (m.group(1) or "") + (", " if (m.group(1) or "").lower() in PAREN else " "), s, flags=re.I)
    # hesitation without commas
    s = re.sub(r"\s+" + HES + r"\s+", " ", s, flags=re.I)
    # immediate repetitions (word word / word, word)
    for _ in range(3):
        s = re.sub(r"\b(\w+)(?:,?\s+\1)\b", r"\1", s, flags=re.I)
    return tidy(src, s)


def main():
    model_id, prompt, tag = sys.argv[1:4]
    items = [json.loads(l) for l in open(HERE / "data/dictation_ru.jsonl")]
    if len(sys.argv) > 4:
        items = items[:int(sys.argv[4])]
    rows = []
    if model_id.startswith("rules"):
        sage = None
        if "sage" in model_id:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            name = "ai-forever/sage-fredt5-distilled-95m"
            stok = AutoTokenizer.from_pretrained(name)
            smod = AutoModelForSeq2SeqLM.from_pretrained(name).to(DEVICE).eval()
        for it in items:
            t0 = time.perf_counter()
            out = rules(it["input"])
            ntok = 0
            if "sage" in model_id:
                with torch.inference_mode():
                    enc = stok(out, return_tensors="pt").to(DEVICE)
                    g = smod.generate(**enc, max_length=int(enc["input_ids"].shape[1] * 1.5) + 5, do_sample=False)
                    torch.mps.synchronize() if DEVICE == "mps" else None
                out = stok.decode(g[0], skip_special_tokens=True).strip()
                ntok = int(g.shape[1])
            rows.append({**it, "output": out, "raw": out, "valid": True, "n_in": 0, "n_out": ntok,
                         "sec": time.perf_counter() - t0})
    else:
        tok, model = load_lm(model_id)
        generate(tok, model, msgs_for(prompt, "Проверка."), 8)  # warmup
        for it in items:
            pre = rules(it["input"]) if prompt == "p3r" else it["input"]  # p3r: rules first, then LLM rewrite
            raw, n_in, n_out, dt, _ = generate(tok, model, msgs_for(prompt.rstrip("r"), pre), 160)
            if prompt.startswith("p3"):
                txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip().split("\n")[0].strip()
                rows.append({**it, "output": txt or pre, "pre": pre, "raw": raw, "edits": None, "valid": bool(txt),
                             "applied": 0, "n_in": n_in, "n_out": n_out, "sec": dt})
                print(f"{it['id']} {dt:.2f}s {raw[:120]!r}", flush=True)
                continue
            edits = parse_edits(raw)
            out, applied = apply_edits(it["input"], edits) if edits is not None else (it["input"], 0)
            rows.append({**it, "output": out, "raw": raw, "edits": edits, "valid": edits is not None,
                         "applied": applied, "n_in": n_in, "n_out": n_out, "sec": dt})
            print(f"{it['id']} {dt:.2f}s {raw[:120]!r}", flush=True)
    (HERE / "runs").mkdir(exist_ok=True)
    with open(HERE / f"runs/A_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", tag, len(rows))


if __name__ == "__main__":
    main()
