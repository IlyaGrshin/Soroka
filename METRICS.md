# Метрики Soroka: текущее табло

Единственное место с **текущими** значениями метрик продукта: точка отсчёта для улучшений. Каждое число взято из
источника в репозитории (или из живого теста / релиза, указано в столбце «Источник»). Старые
значения и причины изменений остаются в сообщениях коммитов, команды и наборы описаны в `Bench/README.md`.

**Как обновлять.** Перезапустить команду из столбца «Как мерить» и заменить строку целиком: значение, дата, источник
(папка `Bench/results/...`). Старое значение сюда не переносится: если оно важно, запишите его в
сообщении коммита вместе с причиной изменения. Метрика без свежего замера переезжает в «Не измерено / устарело».

**Стенд.** Apple M4, 24 ГБ, macOS 27.0, сборка 26A428, от сети (`environment` в `Bench/baselines/*.json`). Бенч `soroka-bench` (`Packages/SorokaKit`, `swift build -c release`)
исполняет те же конвейеры, что приложение. `<models>` = `~/Library/Application Support/Soroka/models`.
Цели и бюджеты: P50 / P95, M4, от сети; для бенча они в `PerfBudgets.swift`.
**Рантайм.** Core ML (`.mlmodelc`), единственный с 0.2.5 (Core AI удалён). Строки
с датой до 2026-10-09 сняты на Core AI и стоят здесь, пока их не перемерят на Core ML; в сравнении в одной сессии
(`Bench/results/ab_runtime_1009`) задержки двух рантаймов расходились не больше чем на 5 %, качество не больше чем на
0.2 п. п. Где есть замер Core ML, стоит он.

## 1. Диктовка (RU, GigaAM v3 e2e_rnnt pal6_v2 + Silero VAD)

Цепочка задержек: набор `tts_paused_ru` (4 диктовки × 3 фразы, паузы 0.6 с), реальное время, Fn отпущен через 250 мс.

| Метрика | Сейчас | Цель/бюджет | Как мерить | Источник, дата |
|---|---|---|---|---|
| Fn↑ → текст готов в конвейере (хвост ASR + обработка) | P50 0.62 / P95 1.11 мс | ASR tail ≤ 80 / 150 мс | `soroka-bench perf-dictation --engine gigaam-rnnt --model <rnnt> --step-dir <fused> --vad <silero> --manifest Bench/manifests/tts_paused_ru.jsonl --warmup 1 --repeat 10` → `perf_gate.py` | `Bench/baselines/perf-dictation-gigaam-rnnt.json`, 2026-10-05 (pal6 v1) |
| Конец речи → сегмент (без Smart Turn) | P50 351.6 / P95 362.3 мс | ≤ 150 мс после Fn↑ | то же | живой тест 2026-10-06 (perf-dictation pal6_v2, ANE, 1 прогрев + 5 повторов) |
| Конец речи → сегмент (Smart Turn 0.7, по умолчанию выкл.) | P50 232 / P95 713 мс; решение 10.5 мс | — | то же + `--smart-turn <smart_turn_v3_2_fp16.mlmodelc> --turn-threshold 0.7` | `Bench/baselines/perf-dictation-gigaam-rnnt-smartturn.json`, 2026-10-05 |
| Конец речи → сегмент (Smart Turn 0.7 + текст гипотезы, по умолчанию выкл.) | P50 232 / P95 351 мс (golos: 234 / 362; колебания TTS: 241 / 713) | — | то же + `--smart-turn … --turn-threshold 0.7 --turn-text 1 --turn-text-threshold 0.7 --incomplete-pause 0.7` (`Tools/convert/smart_turn/run_eval.sh`) | `Tools/convert/smart_turn/results/text_1007`, 2026-10-07 (1 прогон, параллельно бенч другого агента, load 2–4.5) |
| Энкодер на сегмент (ANE) | P50 15.9 / P95 24.9 мс (медианы 3 прогонов) | — | perf-dictation, `asr.encoder_ms` | 2026-10-09, `Bench/results/ab_runtime_1009` |
| Распознавание сегмента | P50 23.3 / max 44 мс | — | perf-dictation, `asr.segment_ms` | живой тест 2026-10-06 |
| Слово сказано → видно в оверлее | P50 64.1 / P95 381 мс (медианы 3 прогонов) | — | perf-dictation, `dictation.word_visible_ms` | 2026-10-09, `Bench/results/ab_runtime_1009` |
| Слово сказано → вставлено в поле (AX, вставка во время речи) | P50 779 мс; P95 1.36 с | — | perf-dictation `--live-insert 1 --insert-target ax --live-hold 1 --live-punct-hold 2`, `dictation.word_inserted_ms` | P50: живой тест 2026-10-06; P95: `Bench/results/live_insert_1006`, 2026-10-06 (pal6 v1) |
| Расхождений вставки на диктовку | ≈ 0 (P95 1, исправляется на месте); итоговый текст 12/12 | — | то же, `live_divergences_per_item`, `live_identical` | `Bench/results/live_insert_1006`, 2026-10-06 |
| Частичные гипотезы: частота / счёт / перерисовки | 3.65 обновл./с; P50 16 / P95 27 мс на обновление; 32 слова/мин | шаг 0.32 с, ≤ 25 % времени | perf-dictation `--streaming-partials 1 --partial-hop 0.32` | `Bench/results/live_insert_1006`, 2026-10-06 |
| Счёт диктовки на 1 с звука (ANE + CPU), FLEURS‑ru 30 | 57 мс/с (43 + 14) | — | perf-dictation `--manifest fleurs_ru_test_100.jsonl` (30 фраз) | `Bench/results/router_conditions_1006`, 2026-10-06 (машина делилась) |
| Потеря речи при холодном старте микрофона (`mic.cold_lost_ms`, встроенный микрофон) | P50 30.4 / P95 31.3 мс (бэкенд `avengine-input`, stop-prepared, по умолчанию); stop 31.0 / 31.3; pause 31.0 / 31.3. Для сравнения: `avengine` (прежний) 53.1 / 58.1, `auhal` 31.6 / 50.5 | 0 % слов (pre-roll) | `soroka-bench mic-start --backend all --idle all --cycles 20` (3 чередующихся круга, медианы) | замер 2026-10-07 (машина делилась, load 3–13) |
| Запуск микрофона / первый звук доставлен (холодный старт, stop-prepared, `avengine-input`) | `mic.engine_start_ms` 31.6 / 32.9 мс; `mic.first_audio_ms` 38.2 / 39.0 мс | — | то же | то же |
| WER / CER FLEURS‑ru (775) | 4.44 / 1.48 | — | `soroka-bench asr --engine gigaam-rnnt --compute ane --model <rnnt> --step-dir <fused> --manifest Bench/manifests/fleurs_ru_test.jsonl` → `score.py` | `Bench/results/ab_runtime_1009/asr_g_fleurs_ml`, 2026-10-09 |
| WER / CER Golos farfield (1915) | 5.82 / 2.08 | — | то же, `golos_farfield_test.jsonl` | `Bench/results/ab_runtime_1009/asr_g_farfield_ml`, 2026-10-09 |
| WER / CER / пунктуация F1, FLEURS‑ru 100, pal6_v2 | 4.95 / 1.67 / 84.7 | — | то же, `fleurs_ru_test_100.jsonl` | `Bench/results/gigaam_v2_1006`, 2026-10-06 |
| WER диктовки через конвейер (нарезка VAD, хвост), FLEURS‑ru 100 / то же −30 дБ / Golos farfield 100 | 5.52 / 6.15 / 6.79 (Silero 6.3 + АРУ на входе VAD); шум без речи, 7 видов: 0 слов | — | `soroka-bench perf-dictation --engine gigaam-rnnt --compute cpu --model <rnnt> --step-dir <fused> --vad <silero> --manifest … --speed 50 --warmup 1 --repeat 1` → `score.py` | `Bench/results/silero63_1215`, 2026-12-15 |
| Пунктуация F1, FLEURS‑ru (775) | 86.5 | — | `score.py` | `Bench/results/apple_dictation_1007/gigaam_pal6_v2`, 2026-10-07 (pal6_v2; машина делилась с другим агентом) |
| Определение языка RU/EN (каскад, ~1300 фраз, 9 наборов) | 92.7 / 97.9 / 99.7 / 99.9 % на 0.5 / 1 / 2 / 3 с; счёт P50 18.5 / P95 70 мс | — | `soroka-bench lid …` → `lid_eval.py` | замер 2026-10-06 |
| LID, русский с английскими терминами | 65 % на 1 с, 100 % на 2 с | — | то же, `tts_codeswitch_ru.jsonl` | то же |
| Встроенный словарь дизайна и разработки: термины в точном написании / WER, `tts_it_ru` (90 фраз TTS, 140 терминов) | 58.6 % / 19.17 (без словаря 22.1 % / 29.60); слова-двойники не тронуты 8/8 сверх ошибок самой модели | — | `soroka-bench asr --engine gigaam-rnnt … --manifest Bench/manifests/tts_it_ru.jsonl --vocab builtin` → `score_it.py` | `Bench/results/vcx_it4_*`, 2026-10-09 |
| WER / CER со встроенным словарём (по умолчанию вкл.), FLEURS‑ru (775) / Golos farfield (1915) | 4.44 / 1.50; 5.75 / 1.99; декодер на фразу FLEURS P50 3.69 / 3.65 мс (без словаря 3.73 / 4.12, A B B A); замены 0.14 мс | — | то же + `--vocab builtin` → `score.py` | `Bench/results/vcx_fleurs_ru_test_*`, `vcx_golos_farfield_test_*`, `vcx_ab*`, 2026-10-09 |

### 1a. Диктовка в настоящем приложении (Soroka Dev, живые нажатия)

Мало данных: 4 диктовки (n у каждой строки). Снято с экрана Настройки → Диагностика («Задержки за этот запуск», только
в памяти). Smart Turn был включён, микрофон по запросу (не держать включённым). Перемерить на 20+ диктовках.

| Метрика | Сейчас (P50 / P95) | Цель/бюджет P95 | Как мерить | Источник, дата |
|---|---|---|---|---|
| Нажатие клавиши → обработчик | 0.1 / 0.1 мс (n 4) | 5 мс | Диагностика | живой тест 2026-10-06 23:58 |
| Первый звук после нажатия | **61.6 / 74.3 мс** (n 4) | 30 мс, превышен | Диагностика; `soroka-bench mic-start` | то же |
| Звук потерян до первого сэмпла (`mic.cold_lost_ms`) | **54.7 / 61.5 мс** (n 3) | 0 мс (начало речи не теряется) | Диагностика | то же |
| Запуск микрофона (`mic.engine_start_ms`) | 59.8 / 66.3 мс (n 3) | — | Диагностика | то же |
| Отпускание клавиши → распознано | 0.5 / 0.7 мс (n 4) | 150 мс | Диагностика | то же |
| Хвост записи | 0.5 / 0.6 мс (n 4) | 25 мс | Диагностика | то же |
| Отпускание клавиши → текст | 0.8 / 251.2 мс (n 4) | 300 мс | Диагностика | то же |
| Вставка текста | 0.0 / **250.4 мс** (n 4) | 30 мс, превышен (P95 = путь через буфер обмена) | Диагностика | то же |
| Вставка фрагмента во время речи | 260.9 / 263.1 мс (n 3) | — | Диагностика | то же |
| Частичная гипотеза (`dictation.partial_ms`) | 47.1 / 106.3 мс (n 15) | — | Диагностика | то же |
| Спекулятивный хвост | 41.8 / 90.5 мс (n 10), попадание 4 из 4 | — | Диагностика | то же |
| Энкодер GigaAM (ANE) | 24.9 / 62.3 мс (n 26) | бенч: 18.5 / max 34 | Диагностика | то же |
| Сегмент GigaAM | 44.8 / 90.9 мс (n 26) | бенч: 23.3 / max 44 | Диагностика | то же |
| Декодер GigaAM | 8.0 / 13.1 мс (n 26) | — | Диагностика | то же |
| Smart Turn: фронтенд / модель | 60.4 / 66.4 и 5.7 / 7.2 мс (n 5); весь шаг 67.4 / 72.2 | — | Диагностика | то же |
| Загрузка модели (из кэша) | 1.9 / 341.8 мс (n 4) | 300 мс, превышен | Диагностика | то же |

### 1c. Диктовка, Core ML: подробности (замер на macOS 27)

GigaAM `gigaam_v3_e2e_rnnt_fp16_ane.mlmodelc` + `…_step_fp16.mlmodelc` (`Tools/convert/gigaam/coreml`), Swift-декодер.
На настоящих macOS 15 / 26 не мерили. Строки без своей даты: замер 2026-10-08.

| Метрика | Значение | Как мерить |
|---|---|---|
| WER / CER FLEURS‑ru (775) / Golos farfield (1915) | 4.44 / 1.48; 5.82 / 2.08 (2026-10-09, `Bench/results/ab_runtime_1009`) | `soroka-bench asr --engine gigaam-rnnt --model <dir> --step-dir <fused> --manifest …` → `score.py` |
| Энкодер подряд, P50 5 / 10 / 15 / 20 / 30 с | 5.92 / 14.7 / 26.7 / 39.8 / 73.4 мс (медианы 3 прогонов) (2026-10-09, `Bench/results/ab_runtime_1009`) | `soroka-bench runner-load --model <…_fp16_ane.mlmodelc> --compute ane --calls 50` |
| perf-dictation: энкодер P50 / P95; декодер P50 / P95; partial P50 / P95; слово видно P50 / P95 | 15.9 / 24.9; 4.68 / 9.59; 21.0 / 33.9; 64.1 / 381 мс (медианы 3 прогонов, 1+6, load 1–2.6) (2026-10-09, `Bench/results/ab_runtime_1009`) | команда §1 (`--repeat 6`) |
| Декодер на фразу, FLEURS‑ru 100 подряд, P50 / P95 | 3.48 / 6.84 мс (2026-10-09) | `soroka-bench asr --engine gigaam-rnnt … --manifest fleurs_ru_test_100.jsonl`, `asr.decode_ms` |
| Холодная подготовка ANE (5 корзин, специализация default) / тёплая загрузка | 57.7 с (8.4 / 14.6 / 9.3 / 10.0 / 15.5) (2026-10-09) / 1.37 с (1.08–1.37, 3 прогона) (2026-10-09, `Bench/results/ab_runtime_1009`) | `SOROKA_COREML_SPECIALIZATION=default soroka-bench runner-load --model <…_fp16_ane.mlmodelc> --compute ane` под новым именем бинаря |
| Первый запуск с мостом на CPU | ответ 1.6 с, вызов 5 с 53 мс; ANE через 125 с | то же + `--per-function 0 --cpu-bridge 2000` |
| Размер: энкодер / шаг | 171.8 / 3.18 МБ | `export.py` → `out/sizes.json` |

### 1d. Остальные модели, Core ML (замер на macOS 27)

Silero VAD, Smart Turn, Nemotron very_low_pal6, Parakeet Unified EN v3: `<имя>.mlmodelc` из
`Tools/convert/<модель>/coreml`. На настоящих macOS 15 / 26 не мерили. Строки без своей даты:
замер 2026-10-09.

| Метрика | Значение | Как мерить |
|---|---|---|
| Silero: мкс на окно P50 / P95 | 35.5 / 39.5 (медианы 3 прогонов) (2026-10-09, `Bench/results/ab_runtime_1009`) | тогда `runtime-parity --kind vad` (удалён в 0.2.5); перемер: `soroka-bench step-profile --model <silero_vad_v6_fp32_explicit.mlmodelc> --functions main` |
| Smart Turn: вызов P50 / P95 (модель + фронтенд) | 2.00 / 2.16 мс; модель 1.40 / 1.52, фронтенд 0.61 / 0.66 (2026-10-09, `Bench/results/ab_runtime_1009`) | тогда `runtime-parity --kind turn` (удалён в 0.2.5); модель: `soroka-bench runner-load --model <smart_turn_v3_2_fp16.mlmodelc> --compute ane --calls 200` |
| Parakeet: WER офлайн FLEURS‑en / LS clean / LS other (по 100) | 4.13 / 1.56 / 3.41 (2026-10-09, `Bench/results/ab_runtime_1009`) | `soroka-bench asr --engine parakeet --model <…_ane_pal6.mlmodelc> --manifest …` → `score.py` |
| Parakeet поток, FLEURS‑en 100: слово видно P50 / P95; зафиксировано P50 / P95; шаг P50 / P95 | 94.6 / 175; 734 / 1220; 14.0 / 14.9 мс, 3 прогона (2026-10-09, `Bench/results/ab_runtime_1009`) | то же |
| Parakeet: энкодер подряд P50, 5 / 15 / 30 с / окно потока | 9.23 / 26.5 / 61.5 / 12.3 мс; окно через 560 мс простоя 25.0; медианы 3 прогонов (2026-10-09, `Bench/results/ab_runtime_1009`) | `soroka-bench runner-load --model <…_ane_pal6.mlmodelc> --compute ane --calls 50 [--gap-ms 560]` |
| perf-dictation EN (Parakeet, tts_smoke_en, Silero, 1+10): Fn↑ → текст P50 / P95; partial P50 / P95 | 44.8 / 68.1; 31.3 / 43.1 мс, 3 прогона (2026-10-09, `Bench/results/ab_runtime_1009`) | `perf-dictation --engine parakeet --model <…> --vad <silero> --manifest Bench/manifests/tts_smoke_en.jsonl --streaming-partials 1 --warmup 1 --repeat 10` |
| Холодная компиляция ANE (специализация default) / тёплая загрузка: Smart Turn, Nemotron, Parakeet (4 функции) | 0.46 с / 20 мс; 10.8 с / 96 мс; 70.2 с (поток 15.9, корзины 13.9 / 16.8 / 23.5) / 1.93 с (1.22–1.93) (2026-10-09) | `runner-load --model <x.mlmodelc> --compute ane` под новым именем бинаря |
| Parakeet, первый запуск с мостом на CPU: ответ; ANE готов | офлайн 3.5 с (5 с на CPU 95 мс), ANE через 165 с; поток 1.7 с (шаг на CPU 105 мс), ANE через 34 с | то же + `--only … --per-function 0 --cpu-bridge 2000` |
| Кэш Core ML после загрузки на CPU (мост) / на ANE | 442 МБ на корзину GigaAM, 1.2 ГБ на функцию Parakeet / 28 КБ | `runner-load --compute cpu\|ane --only encoder_5s --per-function 0 --linger 30`, `du ~/Library/Caches/<процесс>` |
| Кэш Core ML после первого запуска с мостом: на пике / после перехода на ANE и уборки / после 2 перезапусков | GigaAM 2213 МБ / 156 КБ / 156 КБ; Parakeet 2443 + 1221 МБ / 48 КБ / 48 КБ (2026-10-09) | `runner-load --compute ane --per-function 0 --cpu-bridge 2000 --linger 40`, затем `--leftovers 1`, под новым именем бинаря |
| Утечка на ANE, путь раннера: GigaAM encoder_5s × 20 000, Parakeet окно потока × 10 000 | роста нет (2026-10-09) | тогда `soroka-bench leak` (удалён в 0.2.5 вместе с Core AI); перемер: память процесса в «Ресурсах» Инструментов разработчика на долгой диктовке |
| Размер `.mlmodelc`: Silero / Smart Turn / Nemotron / Parakeet ANE + шаг | 1.26 / 16.1 / 83.2 / 544.5 + 16.6 МБ | `export.py` → `out/sizes.json` |
| Пакеты (вариант `coreml`), установлено: core / ru / en | 17.4 (загрузка 17.8; без Nemotron, собрано 2026-12-29) / 178.3 / 561.3 МБ | `soroka-pack files` / `build` (тестовые ключи) |

### 1e. TinyASR: маленькие модели (CPU, int4)

`soroka-bench asr --engine tinyasr --model <models>/tinyasr/<файл>.tzf --lang <язык> --manifest Bench/manifests/<набор>.jsonl` →
`score.py`. Источник всех строк: `Bench/results/tinyasr_1229`, 2026-12-29.

| Набор (100 фраз) | Файл | WER / CER | Пунктуация F1 |
|---|---|---|---|
| FLEURS-ru | en-ru-uk | 5.47 / 1.81 | 82.5 |
| FLEURS-ru −30 дБ | en-ru-uk | 5.63 / 1.87 | — |
| Golos farfield | en-ru-uk | 14.99 / 4.44 | — |
| FLEURS-en | en-ru-uk | 8.26 / 3.77 | 74.7 |
| LibriSpeech other | en-ru-uk | 8.37 / 3.74 | — |
| FLEURS-uk | en-ru-uk | 7.51 / 2.31 | 83.6 |
| FLEURS-de | fr-de | 7.77 / 2.15 | 86.8 |
| FLEURS-fr | fr-de | 9.15 / 3.17 | 77.2 |
| FLEURS-es | en-es-it-pt | 5.26 / 1.84 | 77.3 |
| FLEURS-it | en-es-it-pt | 5.56 / 1.57 | 66.9 |
| FLEURS-pt | en-es-it-pt | 7.39 / 3.17 | 78.8 |

Остальные языки: `Bench/results/tinyasr_langs_1229`, 2026-12-29, первые 100 фраз теста FLEURS (`fleurs_<код>_head_100`).
У языков без пробелов между словами только CER; у сербского обе стороны сравниваются латиницей. Узбекский: после перевода
в официальный алфавит (`UzbekLatin`). Нет записей и замера: ba, ku, nn, si, sq, tk, tt, uz-Cyrl, zh-Hant.

| Язык | Файл | WER / CER |
|---|---|---|
| af | nl-sv-no-da-is-af | 18.07 / 7.38 |
| am | am | 17.24 / 5.12 |
| ar | ar | 4.65 / 1.73 |
| as | gu-bn-pa-si-or-as | 20.31 / 5.62 |
| az | tr-az | 9.37 / 2.53 |
| be | be | 12.29 / 5.45 |
| bg | bg-sr-hr-bs-sl-mk | 8.73 / 2.76 |
| bn | bn | 13.38 / 3.87 |
| bs | bg-sr-hr-bs-sl-mk | 8.26 / 2.24 |
| ckb | ku | 31.63 / 8.32 |
| cs | pl-cs-sk | 8.87 / 2.88 |
| da | nl-sv-no-da-is-af | 14.97 / 6.04 |
| el | el | 11.15 / 5.3 |
| et | hu-fi-et | 9.83 / 1.97 |
| fa | fa | 10.26 / 3.22 |
| fi | hu-fi-et | 8.79 / 2.46 |
| gu | gu-bn-pa-si-or-as | 18.71 / 5.03 |
| he | he | 19.1 / 8.88 |
| hi | hi-mr-ur | 10.61 / 5.56 |
| hr | bg-sr-hr-bs-sl-mk | 7.35 / 2.1 |
| hu | hu-fi-et | 13.46 / 3.73 |
| hy | ka-hy | 8.01 / 1.99 |
| id | id-ms | 5.4 / 1.83 |
| is (46 фраз) | nl-sv-no-da-is-af | 10.94 / 4.34 |
| ja | ja | — / 7.11 |
| ka | ka-hy | 12.49 / 3.07 |
| kk | kk-ky | 8.15 / 1.93 |
| km | en-km | — / 8.63 |
| kn | ta-te-kn-ml | 16.55 / 4.33 |
| ko | ko | 13.91 / 5.03 |
| ky | kk-ky | 10.21 / 3.31 |
| lo | th-lo | — / 11.34 |
| lt | lt-lv | 11.52 / 6.49 |
| lv | lt-lv | 6.96 / 2.07 |
| mk | bg-sr-hr-bs-sl-mk | 6.26 / 2.01 |
| ml | ta-te-kn-ml | 19.77 / 5.37 |
| mn | mn | 13.82 / 5.57 |
| mr | hi-mr-ur | 20.97 / 9.07 |
| ms | id-ms | 7.71 / 2.35 |
| my | my | — / 6.8 |
| nb | nl-sv-no-da-is-af | 10.29 / 4.64 |
| nl | nl-sv-no-da-is-af | 11.8 / 3.47 |
| or | gu-bn-pa-si-or-as | 21.74 / 5.28 |
| pa | gu-bn-pa-si-or-as | 17.74 / 6.87 |
| pl | pl-cs-sk | 7.94 / 2.67 |
| ro | ro-sq | 11.21 / 3.62 |
| sk | pl-cs-sk | 5.17 / 1.87 |
| sl | bg-sr-hr-bs-sl-mk | 12.58 / 5.46 |
| sr | bg-sr-hr-bs-sl-mk | 6.11 / 2.39 |
| sr-Latn | bg-sr-hr-bs-sl-mk | 6.11 / 2.46 |
| sv | nl-sv-no-da-is-af | 14.21 / 4.12 |
| ta | ta-te-kn-ml | 28.17 / 10.46 |
| te | ta-te-kn-ml | 20.34 / 5.09 |
| tg | tg | 12.2 / 5.12 |
| th | th-lo | — / 10.23 |
| tr | tr-az | 6.08 / 1.48 |
| ur | hi-mr-ur | 14.81 / 5.31 |
| uz | uz | 10.51 / 2.68 |
| vi | vi | 6.12 / 3.25 |
| yue | yue | — / 11.61 |
| zh-Hans | zh | — / 8.99 |

| Метрика | Сейчас | Источник, дата |
|---|---|---|
| Распознавание фразы, FLEURS-en 100 (`asr.segment_ms`) | P50 51.5 / P95 115.4 мс | `latency_en`, 2026-12-29 |
| Распознавание фразы, FLEURS-de 100 (`asr.segment_ms`) | P50 106.5 / P95 211.7 мс | `latency_de`, 2026-12-29 |
| Пиковая память процесса бенча, en / de | 242 / 349 МБ | `/usr/bin/time -l`, 2026-12-29 |

### 1b. Конкурент: системная диктовка Apple (`DictationTranscriber`, 0 МБ)

Движок `apple-dictation` (ru-RU ассет `com.apple.siri.asr.assistant.ru_RU` 3100.50009.81609, en-US 3100.50017.81609),
batch: весь клип одним буфером, пресет `.longDictation` (= `[.punctuation]`). Сравнение с GigaAM / Parakeet в тех же
строках выше. Машина делилась с другим агентом (load 2–4).

| Метрика | Сейчас | Цель/бюджет | Как мерить | Источник, дата |
|---|---|---|---|---|
| WER / CER / пунктуация F1, FLEURS‑ru (775) | 11.98 / 3.46 / 1.1 (пунктуации нет); 222 мс P50 на фразу | — | `soroka-bench asr --engine apple-dictation --lang ru --manifest Bench/manifests/fleurs_ru_test.jsonl` → `score.py` | `Bench/results/apple_dictation_1007`, 2026-10-07 |
| WER / CER Golos crowd (990) | 19.73 / 10.48; с 0.5 с тишины по краям и нормировкой пика 16.70 / 7.46 | — | то же + `--empty-on-error` (1 клип даёт `RecogFailed`); `--pad 0.5 --normalize 0.5` | `apple_dictation_1007`, `apple_dictation_1007/pad05_norm`, 2026-10-07 |
| WER / CER Golos farfield (1915) | 31.52 / 23.63 (250 пустых ответов на тихих клипах); с `--pad 0.5 --normalize 0.5` 15.78 / 8.61 (GigaAM на том же входе 5.87 / 2.04) | — | то же | то же |
| WER / CER / пунктуация F1, FLEURS‑en 100 | `DictationTranscriber` 11.41 / 5.22 / 33.9; `SpeechTranscriber` 6.77 / 2.96 / 74.0 | — | `asr --engine apple-dictation --lang en` / `--engine apple --lang en`, `fleurs_en_test_100.jsonl` | `apple_dictation_1007`, 2026-10-07 |

Разделы 2 (субтитры) и 3 (звонки) убраны вместе с функциями; последние значения в теге `v0.2.15`.

## 4. Ресурсы

| Метрика | Сейчас | Цель/бюджет | Как мерить | Источник, дата |
|---|---|---|---|---|
| Пакет `core` (Silero, Smart Turn) | 17.8 МБ загрузки | — | `zsh Tools/pack_models.sh build` | сборка пакетов 2026-12-29, ещё не опубликована |
| Пакет `ru` (GigaAM) | 176.2 МБ | — | то же | release 0.2.0 |
| Пакет `en` (Parakeet Unified v3) | 620.8 МБ | — | то же | release 0.2.0 |
| Модели установлены, всего (core + ru + en) | 0.88 ГБ | ≤ 1.5 ГиБ | `uv run Bench/scripts/check_budget.py` | release 0.2.0 |
| Полная установка с Worker'а | 899.7 МБ за 43.5 с | — | онбординг «Языки» / `soroka-pack install` | живой тест 2026-10-06 |
| Скорость загрузки одной части пакета (95 МиБ, HTTP/3 через Worker) | один запрос: медиана 29.2 МБ/с; 2 / 4 / 8 параллельных Range в одной сессии 25.9 / 27.8 / 27.4 МБ/с, в отдельных сессиях 25.8 / 24.1 / 25.8 МБ/с | — | `soroka-pack probe --base https://soroka-nest.<домен> --repeats 3` (env `SOROKA_NEST_HMAC`) | замер 2026-10-07 |
| Приложение (.app) | 10.0 МБ | ≤ 40 МБ | `check_budget.py --app <Soroka.app>` (шаг `Tools/release.sh`) | release 0.2.0 |
| DMG | 5.0 МБ | ≤ 40 МБ | `Tools/release.sh` | release 0.2.0 |
| Подготовка для Neural Engine при первом запуске (M4, 26A428, Core ML, специализация default) | GigaAM 57.7 с, Parakeet 70.2 с, Nemotron 10.8 с, Smart Turn 0.46 с | в фоне, не на критическом пути | `SOROKA_COREML_SPECIALIZATION=default soroka-bench runner-load --model <x.mlmodelc> --compute ane` под новым именем бинаря (= первый запуск: своих программ ANE в системном кэше у Core ML нет) | замер 2026-10-09 |
| Диктовка до готовности ANE (мост на CPU), GigaAM | первый ответ через 1.6 с, вызов на 5 с звука 53 мс; ANE через 125 с | готово ≤ 2 с | `runner-load --model <…_fp16_ane.mlmodelc> --compute ane --per-function 0 --cpu-bridge 2000` под новым именем бинаря | замер 2026-10-08 |
| Тесты SorokaKit | 388 | все зелёные | `cd Packages/SorokaKit && swift test` | прогон 2026-12-29 |

## 5. Модели в продукте

Совпадает с `Packages/SorokaKit/Sources/SorokaRouter/Resources/routing.json` (ячейки normal; lowPower/hot меняют
только шаг partials) и `SorokaDelivery/Resources/packs.json`.

| Модель | Вариант, файлы | Размер | Качество | Вычислитель | Где |
|---|---|---|---|---|---|
| GigaAM v3 e2e_rnnt | pal6_v2 (6-бит LUT, корзины 5–30 с) + шаг decoder/joint fp16 + веса Swift-декодера | 169.4 + 3.2 + 3.2 МБ (`cells.json`) | FLEURS‑ru 4.44 / farfield 5.82 (полные наборы, Core ML) | ANE (энкодер), CPU (декодер) | диктовка RU |
| Parakeet Unified EN v3 | один ANE-ассет pal6: корзины 5/15/30 с + поток 560 мс; step fp16 | 576 МБ с шагом (`RESULTS_split.md` v3) | офлайн FLEURS‑en 4.13 / LS clean 1.56 / other 3.41; поток 6.12 / 2.26 / 4.15 | ANE, CPU (шаг) | диктовка EN |
| Silero VAD v6.3 | fp32 explicit | 1.2 МБ | WER диктовки через конвейер (§1); 0 ложной речи на шумах (диктовка) | CPU, 35 мкс на окно | паузы, нарезка |
| Smart Turn v3.2 | fp16 | 15 МБ | конец речи → сегмент P50 352 → 232 мс | ANE, 2.0 мс на вызов (модель + фронтенд) | конец фразы (по умолчанию выкл.) |

## 6. Не измерено / устарело

| Метрика | Почему нет числа | Как мерить |
|---|---|---|
| Fn↑ → текст **виден в настоящем приложении** (главный KPI, ≤ 150 / 300 мс) | бенч вставляет в симулированное поле; стенда `SorokaTestHost` в `soroka-bench` нет | Soroka Dev → Настройки → Диагностика → «Инструменты разработчика», надиктовать, затем `python3 Bench/scripts/journal_report.py` |
| Доля успешных вставок по приложениям (≥ 99 %) | не мерили | то же, по TextEdit / Notes / Safari / Chrome / VS Code / Slack / Telegram |
| Задержка клавиши (CGEvent → callback, ≤ 2 / 5 мс) | в бенче нажатие синтетическое (0.001 мс) | `journal_report.py` по журналу Debug |
| WER на своих диктовках | набора нет | включить «Данные для бенча» в Soroka Dev, затем `soroka-bench asr --manifest dev --engine gigaam-rnnt …` |
| Задержки EN-диктовки на FLEURS‑en (слово видно, конец речи → сегмент) | perf-dictation EN мерили только на 6 фразах tts_smoke_en (§1d) | `soroka-bench perf-dictation --engine parakeet --model <parakeet_unified_en_ane_pal6.mlmodelc> --vad <silero> --manifest Bench/manifests/fleurs_en_test_100.jsonl --streaming-partials 1` |
| Пиковая RAM (диктовка ≤ 300 МБ), CPU в покое, энергия | не мерили | `/usr/bin/time -l .build/release/soroka-bench perf-dictation …` (max RSS); вкладка «Ресурсы» Инструментов разработчика; `sudo powermetrics --samplers cpu_power,ane_power,tasks -i 1000` |
| Запуск → готово к диктовке (тёплый кэш ≤ 500 мс), выход из сна (≤ 300 мс) | не мерили | журнал Debug (источники загрузки моделей) или Instruments |
| Диктовка под нагрузкой, батарея и `thermalState` | условия lowPower/hot мерили только как меньший шаг, не на батарее | `perf-dictation` на батарее и под нагрузкой |
| WER / CER Golos crowd (990) | на Core ML не мерили; прежний замер (Core AI, 2026-10-07): 9.81 / 5.49 | `soroka-bench asr --engine gigaam-rnnt … --manifest Bench/manifests/golos_crowd_test_1k.jsonl` → `score.py` |
| Устарело: perf-gate baselines | `perf-dictation-gigaam-rnnt*.json` сняты 2026-10-05 с pal6 v1 на Core AI (ключи `@coreai:`, новые прогоны пишут `@coreml:`, гейт их не сопоставит); `perf-dictation-gigaam.json` (ctc) и `perf-dictation-parakeet.json` (Ultra) относятся к моделям, которых нет в продукте | перезапустить perf-dictation с pal6_v2 (1 прогрев + 10 повторов) и обновить baseline отдельным коммитом |
