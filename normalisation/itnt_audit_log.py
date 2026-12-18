# -*- coding: utf-8 -*-
"""Append the itnt_input entry to experiments_log.md (append-only)."""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features"
           ) / "experiments_log.md"

ENTRY = """
---

### 18.12.2026 - ИТНТ, разделы 01-02 (входные данные, выборка, разбиения) + экспорт статистики из 07

| Поле | Значение |
|---|---|
| experiment_id | `itnt_input` |
| дата | 18.12.2026 |
| шаг плана | ТЗ «ИТНТ_ТЗ_проверка_результатов», раздел 01 (п. «Восстановить состав выборки и разбиения») + пункт «Сверить экспорт статистики» из раздела 07 |
| состояние проекта | git HEAD `9d0627e` (отчёт волн 5-6); код волны 6 - `4d023f3`; коммит волны 5 - `77d9fb9` |
| что сделано | Создан каталог `itnt_audit/` (input, predictions, metrics, figures, checks, release). Новые скрипты `normalisation/itnt_audit_input.py`, `itnt_audit_splits.py`, `itnt_audit_stat.py` (исходные файлы и датасет читаются только для чтения). |
| input/manifest.csv | 480 строк = 13 объектов (splits.json, метки features_median_abcde.csv, step13_features.npz H2 tmed/disp/idx, step19_features.npz, конфиги step20b_fix / 20b_fix_binary / 25б / 25в / 25и, прогнозы step15a_oof / 20b_fix_oof / 20b_fix_binary_oof / 15c_folds) + 467 масок; поля: relative_path, base, purpose, size_bytes, sha256 (hashlib, по байтам), version (git:9d0627e либо mtime). |
| input/cohort.csv | 602 строки = 480 доступных (Изначальный датасет) + 122 «не установлено (нет на диске)»; included=467; 13 кандидатов с причинами (9 без регистрации куба, 3 в bad_ids, 1 - 467492, причина не установлена); 675495 - в 467, но исключён только из skin-ветки (rejected_final). Псевдонимы: patient_key=sha256(str(pid))[:12], lesion_key=patient_key_№ (у 4 пациентов с двумя масками оба ключа в lesion_keys_all, выбран - первый по sorted). |
| input/key_mapping PRIVATE.csv | 480 строк pid<->key, помечен PRIVATE - не для статьи. |
| checks/splits.csv | 50 блоков: n_train+n_test=467, пустое пересечение train/test (assert), числа 8 классов в train и test; 10 повторов: объединение 5 тестовых частей = 467 уникальных, каждый ровно 1 раз (assert). Нарушений: 0. |
| checks/cohort_flow.csv | 602 -> 480 (-122: NE36 BCC27 SK24 PP7 MM15 HE5 DF6 SCC2) -> 467 (-13: BCC6 NE1 SK1 PP2 MM1 HE1 SCC1) -> 466 skin (-1: 675495). Итог: NE130 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9 = 467. |
| checks/stat_export.csv | 55 строк. (a) таблица 20: t=-8.09272, df=14 -> p=1.197237e-06 (ожидание ТЗ ~1.197e-06), p_Holm=3.591712e-06; в файле p=p_holm=0.0. (b) нулевые p: 4 ячейки в актуальных файлах (step25_3d_tests.csv, step25b_tests.csv), 29 в архивах *_before_pfix.csv (все совпали с исправленными файлами), 3 строки «< 1e-16» в docx-отчётах волн 5 и 5-6; в step22b_tests.csv и файлах, исправленных 14.12 (step2, step18, step21a, step22, step22b, step9b_b30-45), нулевых p нет - полная точность подтверждена. |
| (c) атрибуция 4203 | ТЗ относит 4203 к шагу 25и - не подтверждается: step25_3d_oof=4203 (3x1401), step25b_oof=4203 (3x1401), step25i_oof=5604 (4x1401); 1401=467x3. «D-C = 0 из 4203» в отчёте не воспроизводится (C и D совпадают на всех 1401 парах). |
| (d) размеры | step15a_oof: 6x4670=28020; step20b_fix_oof: 7x4670=32690; step20b_fix_binary_oof: 4670 (MM_vs_rest, malignant_vs_benign) и 1790 (MM_vs_NE=179x10); step15c_folds: 18x50=900; 25б/25в/25и: по 1401 на конфиг/модель/вариант. |
| решение | Разделы 01-02 приняты: нарушений в разбиениях и составе выборки нет. Расхождения (нулевые p в 25б и 25в, атрибуция 4203, отсутствие списка 602 на диске, отсутствие сведений о подтверждении диагноза/источнике/съёмке/разрешении) зафиксированы в `itnt_audit/checks/stat_export.csv` и `itnt_audit/README.md`. |
| артефакты | `itnt_audit/input/manifest.csv`, `input/cohort.csv`, `input/key_mapping PRIVATE.csv`, `checks/splits.csv`, `checks/cohort_flow.csv`, `checks/stat_export.csv`, `itnt_audit/README.md`; скрипты `normalisation/itnt_audit_{input,splits,stat,log}.py`. |
| ограничения | 602 - протокольный список (отчёт v8), на диске отсутствует; 122 записи не идентифицируемы, классы приведены из отчёта и не перепроверяются. Каталоги predictions/metrics/figures/release оставлены под разделы 03-08. |
"""


def main():
    text = LOG.read_text(encoding="utf-8")
    if "experiment_id | `itnt_input`" in text:
        print("entry already present, nothing to do")
        return
    with open(LOG, "a", encoding="utf-8", newline="") as fh:
        fh.write(ENTRY)
    print("appended itnt_input entry to experiments_log.md (%d chars)"
          % len(ENTRY))


if __name__ == "__main__":
    main()
