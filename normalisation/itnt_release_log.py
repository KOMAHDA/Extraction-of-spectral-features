# -*- coding: utf-8 -*-
"""Append the itnt_release entry to experiments_log.md (append-only)."""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features"
           ) / "experiments_log.md"

ENTRY = r"""
---

### 22.12.2026 - ИТНТ, раздел 08 (передача): комплект материалов для статьи

| Поле | Значение |
|---|---|
| experiment_id | `itnt_release` |
| дата | 22.12.2026 |
| шаг плана | ТЗ «ИТНТ_ТЗ_проверка_результатов», раздел 09 / 08 «КОМПЛЕКТ ДЛЯ СТАТЬИ» (строки 149-171) |
| что сделано | Из готовых CSV (модели НЕ переобучались, `results_step1/` и датасет только чтение) собраны таблицы T1-T6, рисунки F1-F4 (SVG+PNG), `claims.csv`, дополнен `README.md` (раздел 8) и написан финальный контроль. |
| release/T1_cohort.csv | 22 строки: 8 диагнозов (NE130 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9, assert суммы = 467), 4 этапа отбора (602 -> 480 -> 467 -> 466 skin) из `checks/cohort_flow.csv`, 5 причин пропусков (122 не на диске, 9 без регистрации куба, 3 bad_ids, 1 не установлено, 1 rejected_final) из `input/cohort.csv`, 3 бинарные задачи (49/130 = 1790 OOF-строк на метод, 49/418 = 4670, 145/322 = 4670). |
| release/T2_multiclass.csv | 7 строк (B,H,W,HW,Wcv,H1 + строка выбора K): размерности 157/250/67/317/19-35-67/157; две схемы колонок - `blocks50_*` (среднее±sd по 50 блокам из `metrics/folds.csv`) и `repeats10_*` (pooled по 10 повторам из `metrics/repeats.csv`); значения сверены с `metrics/summary.csv` (max\|diff\| = 0). Строка K: K16 -> 9, K32 -> 14, K64 -> 27 блоков (`checks/k_selection.csv`). |
| release/T3_contrasts.csv | 5 строк (H-B, W-B, HW-B, W-H, Wcv-H): d, delta_pp, CI95, t, df, p_raw, p_Holm, вывод; колонка `search_character` = retrospective для всех пяти. Значимы только HW-B (p_Holm=0.004481) и W-B (0.016258); H-B, W-H, Wcv-H - «не подтверждено». |
| release/T4_diagnoses.csv | 24 строки (B, H, W x 8 классов): n, recall/precision/F1 (mean), вклад в ΔBAcc для пар W-H и H-B (`metrics/class_contributions.csv`), union `tp_unique_ever_correct`, `rare=1` для SCC(9) и DF(20). SCC: recall=0, precision=0, tp_unique=0 у всех трёх методов; MM даёт основной вклад в H-B (+0.039917). |
| release/T5_binary.csv | 24 строки (3 задачи x 4 метода x SVM primary / RF descriptive): n_pos/n_neg, ROC-AUC, AP (=average_precision, НЕ трапеция), sens@90, фактическая spec (средняя), средний порог из `metrics/thresholds.csv` (rule=new_maxspec90_ge, 50 блоков; сверено с binary_summary, max\|diff\| < 1e-6). AUC SVM: H 0.7837/0.8195/0.7935, HW 0.7944/0.8371/0.7975. |
| release/T6_checks.csv | 55 строк: 10 девиаций (`checks/deviations.csv`, включая НЕ ДОСТУПНО для 602 и 2 FIXED_STRICT с пометкой «в статью брать strict_bacc»), 33 QC (`checks/qc.csv`: 29 OK, 4 DEVIATION), 8 baseline_diff (все match after rounding), 4 канонические реализации из `checks/decision.md`. |
| release/F*_data.csv | F2_data (5 строк, CI95 контрастов), F3_data (128 строк, confusion_rates H и W), F4_roc_data и F4_pr_data (по 1212 строк = 3 задачи x 4 метода x 101 точка общей сетки), F4_scale_check (std скоров по методам внутри задачи: 1.17 / 1.18 / 1.06 - все <= 1.20, шкалы сопоставимы). |
| figures/F1_scheme | Схема: маска (PNG>127) -> медиана без отсечения -> SNV -> +ABCD = B(157); tmed (5%) -> SNV -> +ABCD+disp = H(250); пул TRAIN-пикселей -> PCA(10) -> KMeans K=64 (обе помечены «fit: TRAIN») -> 64 доли + энтропия + расстояния = W(67); классификатор RF fit на TRAIN-части каждого из 50 блоков. Исходной таблицы нет (схема) - отмечено в claims. |
| figures/F2_delta_bacc | 5 контрастов, CI95, вертикальная линия нуля, подписи «confirmed (search, retrospective)» / «not confirmed»; источник `release/F2_data.csv`. |
| figures/F3_confusion | 2 панели H и W, ОДНА цветовая шкала (max = 0.678 по обеим матрицам), подписи строк - класс + n пациентов, значения - средние доли из `metrics/confusion_rates.csv`; источник `release/F3_data.csv`. |
| figures/F4_roc_pr | 3 задачи x 2 панели (ROC, PR); кривые считаются внутри каждого из 50 блоков, TPR/precision усредняются на общей сетке 0..1 (101 точка); в легенде числа из T5 (SVM). Пересчёт block-mean AUC/AP из `predictions/binary_oof.csv` совпал с `binary_summary` до 1.6e-4 (скоры в файле округлены до 6 знаков). |
| release/claims.csv | 36 утверждений: claim_id, claim_text, table (T1..T6), row_or_filter, metric, value, limitation, source_file. Покрыты эталонные числа (0.2959/0.3343/0.3606), значимые и неподтверждённые контрасты, SCC=0, вклад MM, AUC бинарных задач, пороги sens/spec, STRICT-числа групп, девиации (602 нет на диске, 15/467 vs 14/466, насыщение), происхождение рисунков F1-F4 (у F1 исходной таблицы нет - схема), ограничения (повторная CV != внешняя валидация, Wcv без подтверждения, «не цитировать 0.3571» - артефакт паддинга). |
| README | `itnt_audit/README.md`, раздел 8: порядок запуска всех `itnt_*` скриптов по этапам 01-08 и ожидаемые размеры всех файлов `release/` и `figures/`. |
| финальный контроль | Скрипт `normalisation/itnt_release_verify.py` -> `checks/release_verify.csv` (23 строки, 0 FAIL): (а) пересборка T2/T3 из `metrics/` в чистом временном каталоге - max\|diff\| = 0.0 (порог 1e-12); (б) скан `release/*.csv` и `figures/*` на patient_id/абсолютные пути/названия папок датасета - 0 находок (patient_key не используется в release); (в) контрольные суммы 467, 1790/4670/4670, 28020 - подтверждены. |
| артефакты | `itnt_audit/release/{T1_cohort,T2_multiclass,T3_contrasts,T4_diagnoses,T5_binary,T6_checks,claims,F2_data,F3_data,F4_roc_data,F4_pr_data,F4_scale_check}.csv`, `itnt_audit/figures/F{1_scheme,2_delta_bacc,3_confusion,4_roc_pr}.{svg,png}`, `itnt_audit/checks/release_verify.csv`; скрипты `normalisation/itnt_release_{tables,figures,claims,verify,log}.py`. |
| ограничения | Все числа - внутренние OOF-оценки повторной 5-фолдной CV (10 повторов), внешней валидации нет; контрасты непредрегистрированные (поисковый характер); Wcv(H0.3503) не подтверждён значимостью (p_Holm=0.609); групповые числа - только STRICT-колонки; 0.3571 (K32 до фикса) не цитировать. |
"""


def main():
    text = LOG.read_text(encoding="utf-8")
    if "experiment_id | `itnt_release`" in text:
        print("entry already present, nothing to do")
        return
    with open(LOG, "a", encoding="utf-8", newline="") as fh:
        fh.write(ENTRY)
    print("appended itnt_release entry to experiments_log.md (%d chars)"
          % len(ENTRY))


if __name__ == "__main__":
    main()
