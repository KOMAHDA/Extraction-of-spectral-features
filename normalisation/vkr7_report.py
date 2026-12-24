# -*- coding: utf-8 -*-
"""Report generator for wave 7 (VKR steps 7.1-7.6 + 8.1). print ASCII in logs."""
import os
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

PROJ = r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features"
OUT = os.path.join(PROJ, "normalisation", "Отчёты", "Отчёт_волна7_шаги_7.1-8.1.docx")


def h(doc, text, level):
    doc.add_heading(text, level=level)


def p(doc, text, bold=False, italic=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    return par


def bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")


def table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    for j, cell_text in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.text = str(cell_text)
        for par in cell.paragraphs:
            for run in par.runs:
                run.bold = True
                run.font.size = Pt(9)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = str(val)
            for par in cell.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph()
    return t


def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading("Отчёт о волне 7: сверка данных, ансамбль H+W и устойчивость словаря", level=0)

    p(doc, "ВКР: спектральная классификация новообразований кожи (467 пациентов, 8 классов, 151 канал). "
           "Этапы 7.1-7.6 и 8.1 по ТЗ «ВКР - волны 7-9» от 24.12.2026. Дата отчёта: 24.12.2026.")
    p(doc, "Каталог itnt_audit/ не изменялся (только чтение). Все новые файлы - в vkr_next/. "
           "Датасет D:\\Projects\\Целый датасет (Разложенный) - только чтение. "
           "Эксперименты: vkr7_reconcile, vkr7_binary, vkr7_ensemble, vkr81_stability (experiments_log.md).")

    # 0. Summary
    h(doc, "1. Краткие итоги", 1)
    table(doc,
          ["Этап", "Результат", "Статус"],
          [
              ["7.1 Сверка OOF", "38 проверок: STOP=0, DIFF=0; ключи/метки/порядки/split_id сходятся", "OK"],
              ["7.2 Две схемы усреднения", "контрольные числа ТЗ сошлись; sum_check 10/10 (max|Δ|=2.1e-17)", "OK"],
              ["7.3 Бинарная сверка", "0 UNRESOLVED: расхождения 0.7692/0.8371 vs 0.7777/0.8278 объяснены (K + словарь per-task)", "OK"],
              ["7.4 Взаимодополняемость", "доли 29.9/14.3/11.0/44.8 %, oracle 55.2 % воспроизведены", "OK"],
              ["7.5 Ансамбль H+W", "главный тест vs W: ΔBAcc=+0.003096, p=0.869, знак 8/10", "выполнен"],
              ["7.6 Решение", "критерий Δ≥+0.005 НЕ пройден → без перебора весов, маршрут 8.1+8.3", "ОТРИЦАТЕЛЬНЫЙ РЕЗУЛЬТАТ"],
              ["8.1 Устойчивость K=64", "5 конфигов × 15 частей; знак W−H стабилен; разброс ≤0.0085", "гейт не сработал"],
          ])

    # 2. 7.1
    h(doc, "2. Этап 7.1 - сверка прогнозов и состава", 1)
    p(doc, "Источники (только чтение): itnt_audit/predictions/multi_oof.csv (28 020 строк), "
           "binary_oof.csv (44 520), results_step1/splits.json, release/T1-T6, metrics/folds.csv, repeats.csv.")
    p(doc, "Результат: 38 проверок, все OK (0 STOP, 0 DIFF). Ни одно сравнение не блокировано.")
    bullet(doc, "multi_oof: 28 020 строк; ключ (method, task, repeat, patient) без дублей; 4670 на каждый из 6 методов; "
                "каждый пациент ровно 1 раз за повтор на метод; 467 пациентов покрыты полностью.")
    bullet(doc, "split_id = repeat*5+fold совпал с splits.json во всех 300 группах multi и 600 группах binary "
                "(0 расхождений); одинаковое разбиение у всех методов.")
    bullet(doc, "Счётчики классов = T1 (NE130, BCC87, SK86, PP52, MM49, HE34, DF20, SCC9); "
                "суммы 8 вероятностей = 1 ± 2.22e-16 (28 020/28 020 в допуске 1e-6).")
    bullet(doc, "y_pred = argmax: согласие 0.9920; все 224 расхождения - точные ничьи из-за округления p до 3 знаков "
                "(не дефект, худших ответов нет).")
    bullet(doc, "chosen_K непустой только у Wcv, значения {16,32,64}, во всех 50 блоках совпадает с checks/k_selection.csv.")
    bullet(doc, "binary_oof: 1790/4670/4670 на метод x 4 метода; балансы 49/130, 49/418, 145/322 = T1; "
                "y_pred = (score >= threshold) - 0 нарушений из 44 520; пороги = thresholds.csv (600/600 блоков).")

    # 3. 7.2
    h(doc, "3. Этап 7.2 - две схемы усреднения", 1)
    p(doc, "Схема А - среднее по 50 частям; схема В - среднее по 10 повторам (объединение 5 частей -> метрика на 467). "
           "Независимый пересчёт из multi_oof: folds.csv max|Δ|=5.55e-17, repeats.csv max|Δ|=5.55e-17, "
           "class_contributions.csv max|Δ|=6.9e-18.")
    table(doc,
          ["Пара", "Δ, 50 частей (А)", "Δ, 10 повторов (В)", "ТЗ А", "ТЗ В"],
          [
              ["H−B", "0.038313440644", "0.038222807660", "0.038313", "0.038223"],
              ["W−B", "0.064645156314", "0.064346406396", "-", "-"],
              ["HW−B", "0.057494342259", "0.057473501368", "-", "-"],
              ["W−H", "0.026331715670", "0.026123598736", "0.026332", "0.026124"],
              ["Wcv−H", "0.015999201779", "0.015722416318", "-", "-"],
          ])
    bullet(doc, "Контрольные числа ТЗ сошлись: расхождения только на уровне округления до 6 знаков (<=4.4e-7); "
                "T3 (50 частей) воспроизведён до 7e-18.")
    bullet(doc, "sum_check: 10/10 PASS - сумма 8 вкладов = ΔBAcc, max|Δ|=2.08e-17 <= 1e-9 (обе схемы, 5 пар).")
    bullet(doc, "Меланома H−B: схема А = 0.039916666667 (= T4/class_contributions точно), "
                "схема В = 0.040051020408 (= (0.5041-0.1837)/8 из округлённых полнот). "
                "Причина расхождения A-B = -1.344e-4: А усредняет разности recall по 50 частям (часть ~93 пациента, "
                "поддержка класса 1..10), В - по 467 пациентам; среднее разностей != разность средних + округление. "
                "Единственный задокументированный DIFF.")

    # 4. 7.3
    h(doc, "4. Этап 7.3 - сверка бинарных вариантов и параметров словаря", 1)
    p(doc, "Задача: свести «прежнюю таблицу VI» (step20b_fix_binary) и новые числа F4/release (binary_oof).")
    table(doc,
          ["Задача", "Метод", "AUC old→new (Δ)", "Причина", "Статус"],
          [
              ["MM_vs_NE", "W", "0.7777→0.7692 (−0.0085)", "K −0.0014 + словарь per-task −0.0073", "EXPLAINED"],
              ["MM_vs_NE", "HW", "0.8278→0.8371 (+0.0093)", "K +0.0036 + словарь +0.0058", "EXPLAINED"],
              ["MM_vs_rest", "W/HW", "≤0.002", "только K", "EXPLAINED"],
              ["malignant", "W", "0.7717→0.7640 (−0.0077)", "только K", "EXPLAINED"],
              ["malignant", "HW", "0.7975→0.7975 (0)", "K ≈ 0", "EXPLAINED"],
              ["все H-строки", "H/h2", "0 (бит-в-бит)", "идентичные модели", "EXPLAINED"],
          ])
    p(doc, "Метод доказательства (без подгонки): изоляция по блокам + контрольный рефит «одна модель, один набор».")
    bullet(doc, "H == h2 побитово (max|dscore| = 0) -> splits, scaler, SVM-параметры, порядок классов идентичны.")
    bullet(doc, "Full-cohort задачи (MM_vs_rest, malignant): на блоках K=64 скоры W/HW побитово равны старым "
                "(max|dscore| = 0) -> словарь/PCA/KMeans/seed/пул идентичны; весь сдвиг - в блоках K≠64 (причина: K).")
    bullet(doc, "MM_vs_NE: различия и на блоках K=64 -> второй фактор - набор пикселей словаря "
                "(train-подмножество 179 пациентов против всех пикселей внешнего train). "
                "Контрольный рефит (словарь per-task + K=64) на 30 блоках K=64 воспроизводит старый экспорт "
                "(max|dscore| = 5e-7); телескопирование точное (residual <= 1e-18).")
    bullet(doc, "Исключено 13 факторов (6 SAME / 7 differs): кэш-версия (step20b_fix_v1_no_padding, bitwise=1), "
                "порядок классов, SVM (C=1, gamma=scale, class_weight=balanced, random_state=42), splits, порог (AUC на сырых скорах).")
    bullet(doc, "Частоты K: 11/20/19 = ref_chosen, вариант h2_bosw (свой inner-CV); 9/14/27 = chosen, "
                "вариант bosw_only/Wcv (свои inner-OOF). Совпадение выбора в 13/50 блоках - не ошибка; claim C05 в точности.")
    bullet(doc, "Остаточные 1e-4 в новых MM_vs_NE W/HW: скоры в binary_oof округлены до 6 знаков, "
                "связки-ничьи (W: 20 дублей в 14 блоках) дают сдвиг. Файловые значения сходятся с цитатами <=3e-5.")
    bullet(doc, "reconciliation.csv: 48 строк - EXPLAINED=36, EXPLAINED_CODE=12 (RF: нет по-блочных скор в "
                "itnt_audit, причина доказана кодом), UNRESOLVED=0 -> blocks_binary_conclusion=false везде.")
    p(doc, "Гигиена релиза (копии в vkr_next/release/, itnt_audit не тронут):", bold=True)
    bullet(doc, "T1: patient-id 675495 -> PAT-01 (T1_cohort_clean.csv, маппинг в t1_removed_ids.csv).")
    bullet(doc, "Скан свободных текстов T1-T6 + claims: 168 совпадений; реальные id также в T6 (710085) и claims "
                "-> очищенные копии T6_checks_clean.csv, claims_clean.csv; ложные срабатывания (дроби p, счётчики) размечены.")
    bullet(doc, "T5: все 24 строки уже содержат method+model (0 пропусков) - отдельный файл не потребовался; "
                "проверка t5_method_check.csv; таблицу в отчёте рендерить с колонкой метода.")

    # 5. 7.4
    h(doc, "5. Этап 7.4 - взаимодополняемость H и W", 1)
    table(doc,
          ["Доля", "Пересчёт", "Отчёт"],
          [
              ["оба верны", "0.298501", "29.9 %"],
              ["только W", "0.142827", "14.3 %"],
              ["только H", "0.110278", "11.0 %"],
              ["оба неверны", "0.448394", "44.8 %"],
              ["oracle (1 − оба неверны)", "0.551606", "55.2 %"],
          ])
    bullet(doc, "Все четыре доли сошлись с отчётом; сверка с disagreements.csv: max|Δ| = 0. "
                "Разрезы: errors_by_class.csv (88 строк), complementarity.csv (248 строк).")
    bullet(doc, "Повторные матрицы H/W/HW (10 повторов x 8x8, порядок T1, подписи с n классов) сверены с "
                "confusion_counts.csv (max|Δ| = 0) и confusion_rates.csv (1.1e-16).")
    bullet(doc, "Путаница (среднее count/повтор, H/W/HW): NE→SK 24.2/22.2/26.8; SK→NE 20.4/19.2/21.0; "
                "NE→MM 22.0/13.0/18.2; MM→NE 6.4/8.6/5.6.")
    bullet(doc, "Меланома на полный повтор (из 49 FN / 418 FP): H - FN 24.3, FP 44.6; W - FN 24.9, FP 43.1; "
                "HW - FN 22.5, FP 39.7. Ансамбль/HW минимизируют оба.")

    # 6. 7.5
    h(doc, "6. Этап 7.5 - ансамбль H+W (главный опыт)", 1)
    bullet(doc, "P(c) = 0.5*H(c) + 0.5*W(c) на каждого пациента и повтор; argmax с ничьей - явный приоритет "
                "порядка NE,BCC,SK,PP,MM,HE,DF,SCC из YAML (не порядок numpy); ΣP = 1 ± 1e-16; "
                "ensemble_oof.csv - 4670 строк, method=ensemble_HW; ничьих в ансамбле - 30 строк.")
    bullet(doc, "configs/ensemble.yaml записан ДО расчётов: веса 0.5/0.5, порядок классов, правило ничьей, "
                "критерий 7.6, m=50, q=0.2500021505 (из paired_tests.csv), df=49, seed=42.")
    p(doc, "Защита весами (0,1)→W и (1,0)→H:", bold=True)
    bullet(doc, "Вероятности побитово идентичны (max|dP| = 0). При правиле ничьей ТЗ - 27 (W) и 50 (H) расхождений; "
                "при исходном алфавитном правиле RF - 0 и 0. Все расхождения - точные ничьи "
                "(RF разрешал алфавитно: BCC первый; ТЗ фиксирует NE первый). Не баг - задокументировано "
                "(audit/weights_protection.csv, 77 строк).")
    p(doc, "Главный тест (ансамбль vs W, 50 частей, d_i пересчитаны, SE = sqrt((1/m+q)*s^2)):", bold=True)
    table(doc,
          ["Сравнение", "ΔBAcc", "CI95", "p", "Знак по 10 повторам"],
          [
              ["ансамбль vs W (главное)", "+0.003096 (+0.31 pp)", "[−0.034553, +0.040745]", "0.869422", "8/10 (+ + + + + − + + + −)"],
              ["ансамбль vs H (опис.)", "+0.029428", "[−0.011156, +0.070011]", "-", "-"],
              ["ансамбль vs HW (опис.)", "+0.010247", "[−0.023428, +0.043922]", "-", "-"],
          ])
    bullet(doc, "s² = 0.00129997, SE = 0.018735, t = 0.1653, df = 49, m = 50, q = 0.2500021505. "
                "Одна заранее заданная проверка - поправка Холм не нужна.")
    bullet(doc, "Описательно: macro-F1 - ансамбль 0.3435, W 0.3405, H 0.3197, HW 0.3343; "
                "precision_MM - 0.4139 / 0.3590 / 0.3576 / 0.4014; recall_MM - ансамбль 0.5102 vs W 0.4918.")
    bullet(doc, "Фигура: vkr_next/figures/ensemble_delta.png (d_i по 50 частям, нулевая линия, CI).")

    # 7. 7.6
    h(doc, "7. Этап 7.6 - решение по критерию (зафиксирован ДО расчёта)", 1)
    p(doc, "Критерий продолжения 7.6: ΔBAcc vs W >= +0.005 И потеря recall_MM относительно W <= 0.02.")
    table(doc,
          ["Условие", "Наблюдено", "Итог"],
          [
              ["ΔBAcc >= +0.005", "+0.003096 (не дотягивает в 1.6x)", "FAIL"],
              ["потеря recall_MM <= 0.02", "−0.0184 (ансамбль лучше W по меланоме)", "PASS"],
          ])
    p(doc, "Вывод: критерий НЕ пройден -> отрицательный результат -> переход к 8.1 и 8.3 БЕЗ перебора весов "
           "(маршрут 8.2 не открывается). Критерий - рабочий порог затрат, а не статистическая значимость "
           "(p = 0.869 и так не значим). Знак эффекта неоднороден (8/10) - при чуть большем Δ критерий "
           "всё равно был бы нестабилен. Зафиксировано в vkr_next/metrics/ensemble_decision.md.",
        bold=True)

    # 8. 8.1
    h(doc, "8. Этап 8.1 - устойчивость словаря K=64", 1)
    p(doc, "5 конфигураций x 15 частей (блоки 0-14), K=64, RF-seed и PCA-seed зафиксированы; "
           "control - исходный запуск из кэша (не пересчитан). Свой кэш results_step1/vkr81_cache/ "
           "(возобновляемость проверена).")
    table(doc,
          ["Конфиг", "mean BAcc (min-max)", "recall_MM", "доля смен ответов", "W−H"],
          [
              ["control", "0.360903 (0.2994-0.4120)", "0.478", "0", "+0.0285"],
              ["pool_seed 17", "0.360636 (0.3175-0.4373)", "0.451", "0.2120", "+0.0282"],
              ["pool_seed 73", "0.357602 (0.3126-0.4351)", "0.464", "0.2284", "+0.0252"],
              ["km_seed 17", "0.355780 (0.2754-0.4208)", "0.453", "0.2298", "+0.0234"],
              ["km_seed 73", "0.352360 (0.3056-0.4038)", "0.484", "0.2256", "+0.0199"],
          ])
    bullet(doc, "Разброс отдельно по факторам: pool-seed 0.003300, km-seed 0.008542 - оба <= 0.01.")
    bullet(doc, "Знак W−H положителен на всех 5 конфигурациях (min +0.0199) - не меняется.")
    bullet(doc, "ГЕЙТ ТЗ НЕ СРАБОТАЛ -> полная сетка на 50 частях не запускалась; решение записано в "
                "stability_gate.md ДО какого-либо запуска 50. Лучший seed не выбирался, конфигурации равноправны.")
    bullet(doc, "Контроль: control = точная копия step20b_fix_folds (max|Δ| = 0); пересчёт из OOF - 4.96e-7 "
                "(округление CSV).")
    bullet(doc, "Интерпретация: ~21-23 % ответов пациент x часть меняются при смене seed, но средняя BAcc "
                "сдвигается <= 0.0085 - метрика устойчива при неустойчивости отдельных предсказаний; "
                "recall_MM 0.451-0.484 (control 0.478). Референсы на тех же 15 частях: W = 0.360903, H = 0.332414. "
                "Разброс km-seed (0.0085) близок к порогу 0.01, но не превышает (при пересчёте только по новым "
                "seed'ам - 0.0034); обе версии зафиксированы.")

    # 9. Files
    h(doc, "9. Артефакты", 1)
    bullet(doc, "Скрипты: normalisation/vkr7_reconcile.py, vkr7_binary_reconcile.py, vkr7_ensemble.py, "
                "vkr81_stability.py, vkr7_report.py (этот файл).")
    bullet(doc, "vkr_next/audit/: oof_verification.csv (38), reconciliation.csv (15 + 48 бинарных), "
                "config_comparison.csv, k_frequencies.csv, t1_removed_ids.csv, release_removed_ids.csv, "
                "free_text_scan.csv, t5_method_check.csv, complementarity.csv, weights_protection.csv, ensemble_qc.csv.")
    bullet(doc, "vkr_next/metrics/: aggregation_check.csv, ensemble_oof.csv, paired_folds.csv, paired_blocks.csv, "
                "ensemble_repeats.csv, errors_by_class.csv, confusion_fullrepeat_{H,W,HW}.csv, "
                "ensemble_decision.md, stability.csv, stability_summary.csv, stability_gate.md, "
                "reproduce_check.csv, per_block_delta.csv, decomposition_summary.csv, factor_decomposition.csv.")
    bullet(doc, "vkr_next/release/: T1_cohort_clean.csv, T6_checks_clean.csv, claims_clean.csv.")
    bullet(doc, "vkr_next/configs/: ensemble.yaml, vkr7_reconcile.json, vkr81_stability_config.json, "
                "stability_gate.json; vkr_next/figures/: ensemble_delta.png.")
    bullet(doc, "Кэши (новые, свои): results_step1/vkr81_cache/. Журналы: vkr_next/logs/, audit/*.log.")
    bullet(doc, "experiments_log.md: vkr7_reconcile, vkr7_binary, vkr7_ensemble, vkr81_stability (по одной записи каждый).")

    # 10. Next
    h(doc, "10. Следующие шаги (по ТЗ)", 1)
    bullet(doc, "8.3 - H vs H1 (+0.03493 из OOF) и ablation W (64 частоты / без добавок / 3 сводных) - "
                "маршрут открыт, т.к. 8.2 закрыт критерием 7.6.")
    bullet(doc, "8.4 - пространственный контроль (соседи по маске + перемешивание меток).")
    bullet(doc, "Волна 9 (шаг 24): 9.1 зависимость от съёмки (STRICT-группы на 466), 9.2 редкие классы "
                "(построчные журналы по 9 SCC и 20 DF, запросы руководителю), 9.3 фиксация семейств и остановка поиска.")
    bullet(doc, "Запуск следующей волны - по команде пользователя.")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print("report saved:", OUT)


if __name__ == "__main__":
    main()
