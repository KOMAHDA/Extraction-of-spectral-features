# Extraction-of-spectral-features

НИР: спектральная классификация новообразований кожи по гиперспектральным
кубам (151 канал, 450–750 нм, шаг 2 нм), 8 классов:
MM, BCC, SCC, DF, PP, HE, SK, NE.

## Данные

Датасет лежит отдельно: `D:\Projects\Целый датасет (Разложенный)`
(≈330 ГБ): `registered_cubes\` (468 выровненных кубов), `FINAL_MASKS_ALL\`
(476 масок), `Изначальный датасет\`, а также CSV-отчёты по регистрации.
Все скрипты обращаются к этому пути напрямую (захардкожен).

## Структура проекта

| Каталог / файл | Назначение |
|---|---|
| `Предобработка*.py`, `kalman_tracker.py`, `registered_cubes.py`, `align_and_save_hypercube.py`, `evaluate_alignment.py` | Регистрация (выравнивание) кубов: DoG+CLAHE, трекинг Калмана, warpAffine, метрики NCC/SSIM/MI |
| `extract_baseline.py`, `extract_3_methods.py`, `fusion_baselin.py`, `test_3_methods.py` | Извлечение признаков (среднее / медиана / ст. откл. / производная) + ABCDE, early fusion |
| `experiments_extra.py`, `rerun_*.py` | Дополнительные эксперименты, повторённая CV, бинарные задачи |
| `normalisation/step1_protocol.py` | **Ядро протокола**: splits.json (5-fold × 10 повторов = 50 блоков), модели, метрики, t-тест Надо–Бенжио, поправка Холма. Все `step*_*.py` импортируют его |
| `normalisation/step2…step15_*.py` | Шаги отчёта 1–15: нормировки, метрики по классам, бинарные задачи, пиксельные модели, CNN (step9), MIL (step10), самообучение SimCLR (step11), кривая обучения (step12), признаки H1–H4 (step13), текстуры GLCM (step14), блендинг (step15) |
| `normalisation/stepfix_*.py` | Исправления после проверки: веса XGB (a), пороги sens@spec по train (b), SNV-базы без ABCD (c) |
| `normalisation/fix_report_issues.py` | Пересчёт семейств Холма (шаги 3, 6b, 9) и парных тестов шага 5 на исправленных данных |
| `normalisation/Отчёты/` | Отчёты о ходе НИР, актуальный — **`otchet_shagi_1-14_v9.docx`** |
| `features/`, `extra_results/`, `normalisation/results_step1/` | CSV с признаками и результатами, графики |

## Порядок запуска (основной протокол)

```text
1. Регистрация кубов:      align_and_save_hypercube.py  (или evaluate_alignment.py)
2. Извлечение признаков:   extract_3_methods.py         -> features\features_*_abcde.csv
3. Протокол и базы:        normalisation\step1_protocol.py  (создаёт splits.json)
4. Шаги отчёта:            normalisation\step2_*.py … step15_*.py
5. Исправления:            normalisation\stepfix_*.py, fix_report_issues.py
```

Запускать шаги из каталога `normalisation\` в venv проекта:
`venv\Scripts\python.exe step2_tests.py`.

## Протокол оценки

- 467 пациентов, 8 классов; разбиения по **пациентам** (не по пикселям),
  зафиксированы в `normalisation\results_step1\splits.json` (seed 42).
- 5-fold CV × 10 повторов = 50 блоков; блоки 0–14 / 15–29 / 30–44 —
  подбор и «финальный» прогон (одни и те же пациенты в разных блоках —
  это повторённый CV, а не независимый hold-out).
- Метрики: accuracy, balanced accuracy, macro-F1 (на уровне пациента).
- Статистика: парный t-тест Надо–Бенжио
  (`1/J + n_test/n_train`, `step1_protocol.corrected_ttest`) + поправка
  Холма по явно заданному семейству тестов.

## Исправления версии 9 отчёта (методологическая проверка)

1. Таблица шага 13: подписи половин блоков были перепутаны (таблица
   содержит блоки 25–49, а не 0–24) — исправлено.
2. Семейства Холма шагов 3 (9), 6b (18), 9 (24) приведены к отчёту
   (`fix_report_issues.py`, исходники сохранены как `*_before_fix.csv`).
3. Парные тесты шага 5 пересчитаны на исправленных данных
   (`step5fix_model_pairs.csv`): min p = 0,033, p_holm = 0,60 —
   вывод «различий нет» сохраняется.
4. Пути в `extract_3_methods.py`, `fusion_baselin.py`, `test_3_methods.py`
   исправлены (`features\`), утечка `StandardScaler` до CV устранена
   (скейлер в Pipeline).
5. Добавлены `requirements.txt` и этот README.

## Известные ограничения / не воспроизводится

- `step3a_skin_spectra.py` (шаг 3a) и скрипт «первых запусков» шага 9
  (блоки 0–14) удалены — остались только CSV; числа этих разделов
  пересчитать невозможно.
- `experiments_extra.py`: 66 тестов без поправки на множественность и
  порог ROC по OOF — не использовать p-значения в отчёте (помечено в
  докстринге).
- Команды запусков нигде не зафиксированы; конфигурации восстанавливаются
  по именам CSV (`w0.5_ls0_s5`, `b30-45`, `pre800` и т.п.).
