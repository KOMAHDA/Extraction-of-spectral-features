# ITNT audit (ИТНТ, разделы 01–02 + экспорт статистики из 07)

Проверка входных данных, состава выборки и разбиений для статьи ИТНТ
«спектральная классификация новообразований кожи».
Каталог создаётся заново; **существующие файлы проекта и датасет открываются
только для чтения**.

## 1. Структура каталога `itnt_audit/`

| Путь | Содержимое |
|---|---|
| `input/manifest.csv` | относительный путь, base (project/dataset), назначение, размер в байтах, SHA-256, версия (git-хеш или дата) |
| `input/cohort.csv` | состав выборки: 602 строки = 480 известных + 122 «не установлено (нет на диске)» |
| `input/key_mapping PRIVATE.csv` | **PRIVATE, не для статьи**: pid ↔ обезличенный `patient_key` |
| `checks/splits.csv` | 50 блоков + 10 повторов: размеры, пустое пересечение (assert), классы в train/test, покрытие повтора |
| `checks/cohort_flow.csv` | поток 602 → 480 → 467 → 466 (skin) с причинами по шагам |
| `checks/stat_export.csv` | экспорт статистики (раздел 07): p для таблицы 20, все нулевые p, атрибуция 4203, контроль размеров OOF |
| `predictions/`, `metrics/`, `figures/`, `release/` | зарезервированы под разделы 03–08 (созданы, пустые) |
| `cache/` | служебные кэши других проверок itnt_ (не относятся к разделам 01–02) |

## 2. Порядок запуска проверок

Из каталога проекта `D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features`:

```bat
venv\Scripts\python.exe normalisation\itnt_audit_input.py    :: input/manifest.csv, input/cohort.csv, checks/cohort_flow.csv
venv\Scripts\python.exe normalisation\itnt_audit_splits.py   :: checks/splits.csv  (assert: остановка при нарушении)
venv\Scripts\python.exe normalisation\itnt_audit_stat.py     :: checks/stat_export.csv
venv\Scripts\python.exe normalisation\itnt_audit_log.py      :: запись experiment_id=itnt_input в experiments_log.md (добавление, повторный запуск идемпотентен)
```

Каждый скрипт печатает ASCII-отчёт и завершается кодом 0 только при отсутствии
нарушений. Повторный запуск перезаписывает только файлы `itnt_audit/*`.

## 3. Версии

| Компонент | Значение |
|---|---|
| git HEAD (состояние проекта) | `9d0627e73e9b32725d53553dba1738a981fc4ad4` — отчёт по волнам 5–6 |
| Коммит кода волны 6 | `4d023f35f3e1920e412932c780c490134b993793` — шаги 15д-BoSW, 25в, 19б, 25и |
| Коммит волны 5 (из ТЗ) | `77d9fb9` |
| Python | 3.12.4 (`venv\Scripts\python.exe`) |
| numpy | 2.5.1 |
| scipy | 1.18.0 (`scipy.stats.t.sf` для пересчёта p) |
| pandas | 3.0.5 |
| scikit-learn | 1.9.0 |
| xgboost | 3.4.1 |
| torch | 2.15.0+cu132, torchvision 0.29.2+cu132 |
| matplotlib | 3.11.1, seaborn 0.13.2 |
| Прочее | lightgbm 4.7.0, scikit-image 0.26.0, pillow 12.3.0, tqdm 4.70.0, joblib 1.5.3 |

Все версии в `manifest.csv` для отслеживаемых git-файлов записаны как
`git:9d0627e (tracked)`, для остальных — `mtime:ГГГГ-ММ-ДД`, для масок датасета —
`dataset-mtime:ГГГГ-ММ-ДД`.

## 4. Пути

| Роль | Путь | Доступ |
|---|---|---|
| Проект | `D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features` | чтение + `itnt_audit/` на запись |
| Датасет | `D:\Projects\Целый датасет (Разложенный)` | **только чтение** |
| Маски | `...\FINAL_MASKS_ALL\*.png` (476 файлов) | только чтение |
| Изначальный датасет | `...\Изначальный датасет\<класс>\<pid>` (488 папок = 480 пациентов + 8 служебных `FINAL_MASKS`) | только чтение |
| Результаты шагов | `normalisation\results_step1\` | только чтение |
| Лог экспериментов | `experiments_log.md`, experiment_id `itnt_input` | только дополнение |

## 5. Ожидаемые размеры файлов (проверено после запуска)

| Файл | Строк (данных) | Столбцов | Байт |
|---|---|---|---|
| `input/manifest.csv` | 480 (13 объектов + 467 масок) | 6 | 106 838 |
| `input/cohort.csv` | 602 (480 + 122) | 19 | 268 803 |
| `input/key_mapping PRIVATE.csv` | 480 | 7 | 16 124 |
| `checks/splits.csv` | 60 (50 блоков + 10 повторов) | 26 | 5 139 |
| `checks/cohort_flow.csv` | 9 | 7 | 2 453 |
| `checks/stat_export.csv` | 55 | 9 | 16 088 |

Контрольные величины: метки 467 (NE 130, BCC 87, SK 86, PP 52, MM 49,
HE 34, DF 20, SCC 9 = 467); на диске 480 пациентов; кандидатов 13;
блоков 50, в каждом `n_train + n_test = 467`, `|train ∩ test| = 0`;
внутри повтора объединение 5 тестовых частей = 467 уникальных пациентов
(каждый ровно 1 раз); 10 повторов.
Дополнительные контроли: skin-ветка 466 (в когорте 467: ok 442, recovered 18,
recovered_lowconf 6, rejected_final 1 = 675495); разрез по NCC — на 467:
284/183, на общей когорте 466: **283/183** (совпадает с ТЗ, таблица 11).

## 6. Известные расхождения (зафиксированы в `checks/stat_export.csv`)

1. **`step25_3d_tests.csv` (таблица 20) и `step25b_tests.csv` всё ещё хранят
   `p = 0.0`** (строки `3D vs RF+H2/f1` и `C3/f1`), хотя фикс `fix_pvalues.py`
   от 14.12.2026 их не затрагивал. Точный пересчёт:
   * t = −8.09272, df = 14 → **p = 1.197237e-06** (ожидание ТЗ ≈ 1.197e-06),
     p_Holm (семейство из 3) = 3.591712e-06;
   * t = −11.52401, df = 14 → p = 1.569730e-08, p_Holm (семейство из 9) =
     1.412757e-07.
   В отчётах волн 5–6 эти строки выведены как «< 1e-16».
2. **Атрибуция числа 4203**: ТЗ относит 4203 к шагу 25и. Фактически
   `step25_3d_oof.csv` = 4203 строки (3 модели × 1401), `step25b_oof.csv` =
   4203 (3 конфигурации × 1401), а `step25i_oof.csv` = **5604** (4 варианта
   A/B/C/D × 1401); 1401 = 467 × 3 (15 блоков, 3 повтора). Формулировка отчёта
   «D−C = 0 (из 4203 предсказаний)» не воспроизводится: C и D совпадают на всех
   1401 парах.
3. **602 — протокольный список** (отчёт v8, §1), на диске отсутствует;
   вложенность 480 ⊃ 467 подтверждена по ключам; 13 кандидатов — в 480 и не в
   467. Для 122 недостающих записей причина: «не установлено (нет на диске)».
4. **Сведения о диагнозе/источнике/съёмке/разрешении** в проекте отсутствуют:
   в `cohort.csv` колонки `diagnosis_confirmation`, `scanning_params`,
   `permission` (и сводный комментарий к `source`) заполнены как
   «не установлено — запросить у ответственного». Гистологическое подтверждение
   всем пациентам не приписывается.
5. `675495` — в выборке 467, но исключён только из skin-ветки
   (`status=rejected_final`) → 466 пациентов в skin-опытах.

## 7. Повторяемость

* Разбиения читаются из `normalisation/results_step1/splits.json`
  (seed 42, формируется `step1_protocol.py`) и не пересчитываются.
* SHA-256 в `manifest.csv` считается по байтам файла (`hashlib`, чтение);
  изменение файла меняет контрольную сумму.
* Соответствие pid ↔ `patient_key = sha256(str(pid))[:12]` хранится только в
  `input/key_mapping PRIVATE.csv` и не предназначено для публикации.
* Новые файлы создаются исключительно внутри `itnt_audit/`; скрипты имеют
  префикс `itnt_` и лежат в `normalisation/`.

## 8. Release (раздел 08 ТЗ «комплект для статьи»)

Каталог `release/` содержит таблицы и исходные данные рисунков, `figures/` —
рисунки F1–F4 (SVG + PNG). Ничего не пересчитывается: только агрегация и
оформление готовых CSV из `input/`, `checks/`, `metrics/`, `predictions/`.

### 8.1 Порядок запуска всех скриптов `itnt_*` по этапам

| Этап | Скрипт (запуск из корня проекта, `venv\Scripts\python.exe normalisation\...`) | Основные выходы |
|---|---|---|
| 01–02 вход, выборка, разбиения | `itnt_audit_input.py` → `itnt_audit_splits.py` → `itnt_audit_stat.py` → `itnt_audit_log.py` | `input/manifest.csv`, `input/cohort.csv`, `checks/splits.csv`, `checks/cohort_flow.csv`, `checks/stat_export.csv` |
| 03 эталонная база | `itnt_baseline_diff.py` | `checks/baseline_diff.csv`, `checks/decision.md` |
| 04 мультикласс B/H/W/HW/Wcv/H1 | `itnt_multiclass.py` | `predictions/multi_oof.csv` (28 020), `metrics/folds.csv` (300), `metrics/repeats.csv` (60), `metrics/summary.csv`, `checks/k_selection.csv` |
| 05 статистика 5 контрастов | `itnt_stats_stage05.py` | `metrics/paired_tests.csv` (5 строк), `checks/stages05_*.csv` |
| 06 бинарные задачи | `itnt_bin_direction.py` → `itnt_bin_stats.py` → `itnt_bin_thresholds.py` | `predictions/binary_oof.csv` (44 520), `metrics/binary_summary.csv`, `metrics/thresholds.csv`, `checks/auc_direction.csv`, `checks/tests_15v.csv` |
| 07 QC-секции, ошибки, группы | `itnt_qc_section07.py` → `itnt_errors.py` → `itnt_qc_groups_strict.py` | `checks/qc.csv`, `checks/deviations.csv`, `metrics/per_class.csv`, `confusion_counts/rates.csv`, `class_contributions.csv`, `disagreements.csv`, `checks/itnt_qc_groups_strict_*.csv` |
| 08 передача (release) | `itnt_release_tables.py` → `itnt_release_figures.py` → `itnt_release_claims.py` → `itnt_release_verify.py` → `itnt_release_log.py` | `release/T1…T6`, `release/F*_data.csv`, `release/claims.csv`, `figures/F1…F4`, `checks/release_verify.csv` |

`results_step1/` и датасет читаются только на чтение; модели не переобучаются.
Запуск этапа 08 идемпотентен: повторный запуск перезаписывает те же файлы.

### 8.2 Ожидаемые размеры файлов (фактически измерено 22.12.2026)

| Файл `release/` | Строк | Байт |
|---|---|---|
| `T1_cohort.csv` | 22 | 3 622 |
| `T2_multiclass.csv` | 7 | 2 911 |
| `T3_contrasts.csv` | 5 | 1 473 |
| `T4_diagnoses.csv` | 24 | 4 656 |
| `T5_binary.csv` | 24 | 7 865 |
| `T6_checks.csv` | 55 | 17 532 |
| `claims.csv` | 36 | 12 500 |
| `F2_data.csv` | 5 | 1 251 |
| `F3_data.csv` | 128 | 12 355 |
| `F4_roc_data.csv` | 1 212 | 310 485 |
| `F4_pr_data.csv` | 1 212 | 399 765 |
| `F4_scale_check.csv` | 3 | 433 |

| Файл `figures/` | SVG, байт | PNG, байт |
|---|---|---|
| `F1_scheme` (схема, исходной таблицы нет) | 22 737 | 229 113 |
| `F2_delta_bacc` (источник `release/F2_data.csv`) | 16 360 | 91 425 |
| `F3_confusion` (источник `release/F3_data.csv`) | 63 680 | 218 272 |
| `F4_roc_pr` (источники `release/F4_roc_data.csv`, `F4_pr_data.csv`) | 145 175 | 719 343 |

Контроль: `checks/release_verify.csv` — 23 строки, 0 FAIL (пересборка T2/T3 в
чистом временном каталоге совпала с release-файлами до 1e-12, фактический
максимум 0.0; утечек идентификаторов и путей в `release/*.csv` и `figures/*`
нет; контрольные суммы 467, 1790/4670/4670, 28020 — подтверждены).
`claims.csv` связывает 36 утверждений со строками таблиц T1–T6, метрикой,
значением, ограничением и файлом-источником.
