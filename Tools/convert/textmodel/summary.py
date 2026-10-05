"""Task B: call summary. Usage: python summary.py <model_id> <tag>. Writes runs/B_<tag>_<call>.md + runs/B_<tag>.json"""
import sys, json
from common import HERE, load_lm, generate

SYS = "Ты помощник, который точно и кратко пересказывает рабочие созвоны на русском языке. Пиши только то, что есть в расшифровке; ничего не придумывай."
USER = """Ниже расшифровка созвона. Составь итог строго в таком формате (Markdown):

## Краткое резюме
2–4 предложения: о чём созвон и главный итог.

## Решения
- окончательные решения (если решение в ходе созвона поменяли, укажи только итоговое и отметь, что оно пересмотрено)

## Задачи
- Кто — что — срок

## Открытые вопросы
- что осталось нерешённым

Расшифровка:
"""


def main():
    model_id, tag = sys.argv[1:3]
    tok, model = load_lm(model_id)
    generate(tok, model, [{"role": "user", "content": "Привет"}], 4)
    res = {}
    for c in ["call1", "call2", "call3"]:
        tr = (HERE / f"data/{c}.txt").read_text()
        out, n_in, n_out, dt, _ = generate(tok, model, [{"role": "system", "content": SYS},
                                                        {"role": "user", "content": USER + tr}], 900)
        res[c] = {"n_in": n_in, "n_out": n_out, "sec": dt, "text": out}
        (HERE / f"runs/B_{tag}_{c}.md").write_text(out)
        print(c, n_in, n_out, f"{dt:.1f}s", flush=True)
    (HERE / f"runs/B_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
