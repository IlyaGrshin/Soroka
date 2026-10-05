# Text model bake-off: dictation cleanup + call summary (PyTorch only)

Run on 2026-10-05 on an M4 with 24 GB RAM. Setup: PyTorch 2.13 on MPS, bf16, transformers 5.9.0, using the venv from `../qwen/.venv`. All decoding is greedy. Each eval ran in its own subprocess (`run_all.sh`, `run_phase2.sh`). Nothing crashed. Timings are indicative only: they are Python/HF `generate` on MPS, not Core AI.

## Files
| file | what |
|---|---|
| `data/dictation_ru.jsonl` | 107 items. The original 20 from `../qwen/tasks.py` plus 87 new ones. Categories: fillers 35, repeats 11, self-corrections 10, ASR form/split/homophone/proper-noun errors 27, typos 3, clean 21 (including traps such as «Как бы мне хотелось…», «Это самое сложное…», «То есть ты не придёшь…»). An `alts` field lists other acceptable golds. Built by `make_data.py`. |
| `cleanup.py` | Task A runner. Prompts `p1` (zero-shot JSON edits), `p2` (`p1` + 6 few-shot turns), `p3` (same rules and few-shots, but the model answers with the corrected text), `p3r` (rules first, then `p3`). Edits are applied programmatically: exact match → case-insensitive match → match without trailing punctuation. Then a comma/space tidy, plus re-capitalization of the first letter. Also holds the `rules` and `rules+sage` baselines. |
| `score_a.py` | Metrics. Writes `runs/A_diffs_<run>.txt` with every miss, for reading. |
| `guard.py` | Offline safety guard that needs no gold. It rejects an output and falls back to the `rules` output when: a non-filler input word has no near-form in the output, the count of «не» changes, or digits appear that were not in the input. |
| `data/call{1,2,3}.txt`, `data/facts.md` | Three synthetic RU calls and their judge fact sheets. Each call has 3–4 named speakers, dates, numbers, owners and one decision reversed mid-call. |
| `summary.py` | Task B runner. Output: `runs/B_<model>_<call>.md`. |

**Meaning-change heuristic** (`score_a.meaning_change`):
- **dropped:** a word that the speaker said and the gold keeps, which is missing from the output with no near-form (SequenceMatcher ≥ .75).
- **invented:** an output word that is in neither the gold nor the input and has no near-form.
- **negation:** a «не» count that differs from the gold.

Fillers are ignored. I read every flagged item (see "Spot-check" below). The heuristic misses same-stem damage such as созвон→созван or Загрузи→Загрузил, so I counted those by hand.

## A. Dictation cleanup (107 items, 21 clean)

| run | exact | loose¹ | clean unchanged | dirty fixed | old-20 | meaning chg (heur.) | invalid JSON | mean out tok | s/item (MPS) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B p1 (JSON, 0-shot) | 45 (42%) | 55 | 18/21 | 27/86 | 6/20 | 11 | 26 | 41 | 2.2 |
| Qwen3-1.7B p2 (JSON, few-shot) | 50 (47%) | 61 | 13/21 | 37/86 | 10/20 | 16 | 0 | 37 | 2.6 |
| Qwen3-1.7B p3 (rewrite) | 58 (54%) | 61 | 16/21 | 42/86 | 6/20 | 9 | 0 | 16 | 1.6 |
| QVikhr-3-1.7B p1 | 47 (44%) | 49 | 13/21 | 34/86 | 8/20 | 14 | 0 | 36 | 2.2 |
| QVikhr-3-1.7B p2 | 38 (36%) | 46 | 12/21 | 26/86 | 6/20 | 18 | 3 | 28 | 2.3 |
| QVikhr-3-1.7B p3 (rewrite) | 64 (60%) | 65 | 17/21 | 47/86 | 10/20 | 13 | 0 | 15 | 1.7 |
| Qwen3.5-2B p1 | 3 (3%) | 3 | 0/21 | 3/86 | 1/20 | 103 | 0 | 26 | 2.1 |
| Qwen3.5-2B p2 | 59 (55%) | 65 | 9/21 | 50/86 | 10/20 | 18 | 0 | 33 | 3.3 |
| Qwen3.5-2B p3 (rewrite) | 74 (69%) | 76 | 16/21 | 58/86 | 10/20 | 7 | 0 | 14 | 1.7 |
| rules only | 66 (62%) | 67 | 21/21 | 45/86 | 16/20 | 0 | – | – | ~0 |
| **rules + sage-fredt5-95m** | **79 (74%)** | 82 | 19/21 | 60/86 | 15/20 | 1 (manual: **3**) | – | 12 | 0.10 |
| Qwen3.5-2B p3 + guard | 73 (68%) | 74 | 20/21 | 53/86 | 12/20 | 0 | – | 14 | 1.7 |
| QVikhr p3 + guard | 66 (62%) | 67 | 20/21 | 46/86 | 12/20 | 1 | – | 15 | 1.7 |
| **rules → QVikhr p3 → guard** | **80 (75%)** | 81 | 20/21 | 60/86 | **18/20** | 2 (manual: 0, two harmless paraphrases) | – | 15 | 1.6 |

¹ loose = equal after lowercasing, ё→е and stripping punctuation.

Per category (exact):

| run | fillers 35 | repeats 11 | self-corr 10 | asr form 8 | asr split 9 | homophone 4 | proper noun 6 | typo 3 | clean 21 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B p3 | 10 | 11 | 3 | 6 | 6 | 3 | 2 | 1 | 16 |
| QVikhr p3 | 16 | 9 | 3 | 6 | 5 | 3 | 3 | 2 | 17 |
| Qwen3.5-2B p3 | 24 | 11 | 3 | 6 | 7 | 2 | 3 | 2 | 16 |
| rules + sage | 33 | 11 | 0 | 5 | 8 | 1 | 0 | 2 | 19 |
| rules → QVikhr p3 → guard | 33 | 11 | 0 | 6 | 5 | 2 | 1 | 2 | 20 |

### Spot-check (read by hand)
- **The JSON edit-list format hurts small models.**
  - Qwen3-1.7B p1 produced invalid JSON 26 times. It often copied the placeholder `"точный фрагмент исходного текста"` from the prompt.
  - QVikhr lowercases `from` and copies whole sentences.
  - Qwen3.5-2B p1 answered `{"from": <whole sentence>, "to": ""}` on almost every item, deleting the text.
  - Asking for the corrected text (`p3`) is better for every model, by 7–15 points, with less than half the output tokens.
- **Real meaning changes in raw LLM outputs:**
  - «Встреча … в четверг, не в пятницу» → «… в четверг»: all three models in `p3`.
  - «Ни кто» → «Ни один».
  - «проделанной» → «обработанной».
  - «в среду в три часа» → «в четверг» (QVikhr p1).
  - Whole sentences deleted (Qwen3.5-2B p1/p2).
  - Dropped «пожалуйста», «уже», «где-то».
  - Numbers rewritten as digits («двадцатое» → «20-е»).
- **rules + sage, manual meaning changes (3):**
  - «созвон» → «созван»
  - «Загрузи» → «Загрузил»
  - «сбп» → «СПб»

  Sage also adds commas and «ё», which only the loose score forgives. It fixes none of the self-corrections or proper nouns (гит хаб, слаг, пэ дэ эф).
- **Self-corrections («в среду, нет, в четверг»)** are the hardest category. No setup does better than 3/10 without also creating meaning changes elsewhere. The guard rejects these edits by design, because they delete content words.
- **Caveat: these scores are optimistic.**
  - I adjusted the filler regex and the guard after looking at this set.
  - Each configuration ran once.
  - The 20 original items have no commas in places where the new items have them. Gold follows the input.

## B. Call summary (3 calls; ~1,000–1,400 words each, 2.5–3.5k tokens)
The calls are shorter than a real 15–25 min call: about 8–11 min of speech. This kept the bake-off fast.

The prompt asks for four sections: резюме, решения, задачи (кто/что/срок), открытые вопросы. Generation is greedy with up to 900 new tokens. I judged each summary against `data/facts.md`. An error is a claim that contradicts the transcript. Omissions are listed separately.

| model | call1 errors | call2 errors | call3 errors | total (critical²) | tasks listed with correct owner (of 16) | time per summary (MPS) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 1 | 3 | 3 | **7 (2)** | 10/16 | 24–30 s (call1: 146 s³) |
| QVikhr-3-1.7B | 2 | 4 | 3 | **9 (3)** | 8/16 | 22–33 s (call1: 129 s³) |
| Qwen3-4B | 1 | 3 | 0 | **4 (0)** | 15/16 | 65–91 s |

² Critical = the summary states a reversed decision as the final one.

³ The first long prompt in each process was slow on MPS: probably a warm-up or allocation effect, not throughput. The 4B times are steady-state.

**Errors found:**
- **Qwen3-1.7B**
  - call1: the review owner is given as «за мной» (ambiguous).
  - call2: final terms given as **8% + quarterly prepayment** (reversed; the final terms are 7%, monthly); the site visit is assigned to Глеб (it is Андрей); the 1С cost check is assigned to Елена (it is Андрей).
  - call3: **rollback to PG14 on 10–11 Oct listed as a decision** (it was cancelled); task «Максим: план отката» (obsolete); letters to clinics assigned to Ольга (it is Светлана).
- **QVikhr-3-1.7B**
  - call1: the résumé says **«отказ от поддержки планшетов»** (reversed), which contradicts its own decision list; «Тимур: упростить регресс» (wrong).
  - call2: **8% + quarterly prepayment**; price «33 640 руб.» (it is 38.64/39.06 ₽); the visit is assigned to Глеб; insurance and 1С integration are presented as decided.
  - call3: **rollback to PG14 as a decision**; «Максим: план отката»; the alert task is given to Рустам (it is Максим).
- **Qwen3-4B**
  - call1: «отзывы в соцсетях» (it is the app stores).
  - call2: «39,6 руб.» (it is 39.06); pilot «на 2 месяца» (it is 2 weeks); «155 паллетомест» (it is 150).
  - call3: none. All 5 tasks have the correct owner and deadline, and the reversal is handled correctly.

**Shared omissions:**
- Глеб's task (legal position on liability by 20 Oct) is missing in all three models.
- The 10% compensation decision in call3 is missing in all three.
- The 1.7B models drop most deadlines in call3.

## Recommendation
- **Neither 1.7B model reaches the bar with the requested JSON edit-list prompt** (≥75% exact and ~0 meaning changes; best is 47%, with 11–18 meaning changes). Asking for the corrected text instead is better for every model, by 7–15 points, but still has 7–13 meaning changes.
- **rules + sage-95m is the best cheap baseline:** 74% exact, 19/21 clean, ~0.1 s per item. Its weaknesses are three same-stem word corruptions, comma insertion, and no self-correction or proper-noun fixes.
- **The best overall result was rules → QVikhr-1.7B rewrite → word-level guard (fallback to rules):** 75% exact (18/20 on the old 20), 20/21 clean, and 0 real meaning changes. That meets the bar on paper, but it was tuned on this test set, so I would expect a few points less on fresh data. Qwen3.5-2B rewrite + guard reached 68% without the rules front-end; I did not test it with the rules front-end.
- **For summaries, 4B is materially better.** Both 1.7B models restated a reversed decision as final in 2 of 3 calls (critical errors) and swapped task owners. 4B handled all three reversals and every owner correctly, but still makes small numeric slips. It takes about 2.5× longer.

## Downloads (HF cache in `Tools/convert/textmodel/.hf`, safe to delete)
| model | size | status |
|---|---|---|
| Qwen/Qwen3-1.7B | 4.06 GB | downloaded, then deleted after its runs |
| Qwen/Qwen3.5-2B | 4.55 GB | downloaded, then deleted after its runs |
| Vikhrmodels/QVikhr-3-1.7B-Instruction-noreasoning | 3.44 GB | **on disk** |
| Qwen/Qwen3-4B | 8.04 GB | **on disk** |
| ai-forever/sage-fredt5-distilled-95m | 0.38 GB | **on disk** |

On disk now: about 11 GB (`du -sh .hf`). Peak disk use was about 12.5 GB. Total transferred was about 20.5 GB, because the requested model set alone, at Qwen3-1.7B + QVikhr + Qwen3-4B, already comes to 15.5 GB. To remove everything: `rm -rf Tools/convert/textmodel/.hf`.
