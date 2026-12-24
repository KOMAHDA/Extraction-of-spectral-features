# -*- coding: utf-8 -*-
"""Report generator for wave 9 (VKR stage 24: steps 9.1-9.3). print ASCII."""
import os
from docx import Document
from docx.shared import Pt

PROJ = r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features"
OUT = os.path.join(PROJ, "normalisation", "Отчёты", "Отчёт_волна9_шаг24_9.1-9.3.docx")


def p(doc, text, bold=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    return par


def bullet(doc, text, bold=False):
    par = doc.add_paragraph(style="List Bullet")
    run = par.add_run(text)
    run.bold = bold
    return par


def table(doc, header, rows):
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
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)

    doc.add_heading("Отчёт о волне 9: ограничения и итог ВКР (шаг 24, этапы 9.1-9.3)", level=0)
    p(doc, "ВКР: спектральная классификация новообразований кожи (467 пациентов, 8 классов, 151 канал). "
           "Этапы 9.1-9.3 по ТЗ «ВКР - волны 7-9» от 24.12.2026. Дата отчёта: 24.12.2026. "
           "Пре-регистрация семейств ДО расчётов: vkr_next/configs/wave9_prereg.yaml (main_metric=BAcc, "
           "семейства волны 9 - описательные, тестов нет).")
    p(doc, "Каталоги itnt_audit/, results_step1/ и датасет - только чтение. Всё новое - в vkr_next/. "
           "Эксперименты: vkr9_1_subgroups, vkr9_2_rare, vkr9_2_melanoma, vkr9_3_fixation "
           "(по одной записи в experiments_log.md каждый).")

    doc.add_heading("1. Краткие итоги", level=1)
    table(doc,
          ["Этап", "Результат", "Статус"],
          [
              ["9.1 Зависимость от съёмки", "466 = 467 − 675495 (skin rejected, = EXCL_ID STRICT); ncc<0.8: H 0.291 vs W 0.332; ансамбль ≥ W во всех группах", "DIFF (466) объяснён; удержанной серии нет"],
              ["9.2 Редкие классы", "SCC 0/90 у всех шести (CONFIRMED); журнал 29×58, ранг SCC 7.12, DF 5.01; 480/467/602 FIXED", "журнал, 0 удалений"],
              ["9.2 Меланома", "HW лучший AUC/AP во всех задачах; 0.8857 = T5 стр.14 воспроизведён (delta 2.9e-6); sens≥0.90 не достигает ни одна строка", "OK; meets_target=False везде"],
              ["9.3 Фиксация (шаг 24)", "38 семейств (21/17), ledger 45 опытов, ключевые числа 10/10 VERIFIED, rebuild 51 путь - 0 отсутствует", "ПРИНЯТО; поиск остановлен"],
          ])

    doc.add_heading("2. Этап 9.1 - зависимость от качества съёмки", level=1)
    bullet(doc, "Подвыборка 466: пересечение «прогнозы ∩ метаданные» = 467 (DIFF с ТЗ задокументирован); "
                "466 = 467 − пациент 675495 (NE, skin_status=rejected_final, cohort_flow 3_467_to_466_skin) - "
                "ЭТО ЖЕ EXCL_ID, что захардкожен в STRICT (itnt_qc_groups_strict.py) → рабочая выборка = STRICT. "
                "Состав: NE129 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9.")
    bullet(doc, "Схема: объединение 5 частей внутри повтора → 1 предсказание/пациент → подгруппы по метаданным "
                "(состав константен во всех 10 повторах, assert); моделей в подгруппах НЕ переобучали. "
                "Пороги зафиксированы ДО в configs/vkr9_1_subgroups.yaml (ncc 0.8 и медиана 0.82945, "
                "area_px/ mask_px64 медианы, sat 5%).")
    table(doc,
          ["Группа", "n", "BAcc H", "BAcc W", "BAcc ансамбль", "rec_MM H/W/Ens"],
          [
              ["overall", "466", "0.3346", "0.3608", "0.3640", "0.504/0.492/0.510"],
              ["ncc ≥0.8", "283", "0.3355", "0.3545", "0.3606", "0.557/0.489/0.522"],
              ["ncc <0.8", "183", "0.2905", "0.3321", "0.3257", "0.342/0.500/0.475"],
              ["area >медианы", "233", "0.3385", "0.3827", "0.3866", "0.538/0.577/0.574"],
              ["sat >5% (7 классов)", "14", "0.2571", "0.4524", "0.4381", "НЕЛЬЗЯ СРАВНИВАТЬ"],
          ])
    bullet(doc, "Ключевое: при ncc <0.8 H падает сильнее всех (0.2905 vs 0.3355), W/ансамбль держатся лучше; "
                "ансамбль ≥ W по BAcc во всех группах. SCC recall = 0.0 у всех методов везде; в sat>5% "
                "класса SCC нет → «нет данных» (не 0/NaN).")
    bullet(doc, "STRICT-сверка (17 строк): 15 MATCH (n=466, исключение, метки, группы 283/183, 14/452, "
                "233/233, режим обучения, splits), 1 DIFF (пересечение 467 vs 466 - объяснён), "
                "qc_status вырожден (ok_cached у всех), удержанная серия NOT_AVAILABLE - "
                "полей дат/серий съёмки нет нигде (scanning_params: «запросить у ответственного»). "
                "Числа ТЗ 0.1747/0.1249/p=0.010 - источник процитирован (experiments_log).")
    bullet(doc, "Нюанс: area_px и mask_px64 дают одинаковые 233/233, но разные партиции (212 пациентов "
                "расходятся) - обе группы вынесены отдельно, вывод по площади зависит от выбора поля.")
    p(doc, "Выходы: metrics/vkr9_1_{groups,group_counts,decision_row}.csv, audit/vkr9_1_{strict_check,subsample}.csv, "
           "configs/vkr9_1_subgroups.yaml, normalisation/vkr9_1_subgroups.py.")

    doc.add_heading("3. Этап 9.2а - редкие классы (SCC, DF)", level=1)
    bullet(doc, "«Ни один из шести методов не распознал SCC» - CONFIRMED: 0/90 (9 пациентов × 10 повторов) "
                "у каждого из B, H, W, HW, Wcv, H1. DF: верный ответ хотя бы раз - 6/20 пациентов "
                "(лучший Wcv 10/200 строк).")
    bullet(doc, "Журнал vkr9_2_rare_journal.csv: 29 строк × 58 колонок (1 строка = пациент: маска, "
                "регистрация, ответы всех методов по повторам, типичные ошибки, ранг, tie_share, "
                "flagged_for_review). Удалён 0 случаев; flagged 20/29 (SCC 7/9, DF 13/20) - "
                "только пометка, порог ncc<0.80 зафиксирован ДО.")
    bullet(doc, "Типичные ошибочные ответы (класс-уровень): SCC → SK 0.252 / BCC 0.226 / MM 0.198; "
                "DF → SK 0.252 / NE 0.249 / BCC 0.215. Средний ранг правильного класса: "
                "SCC 7.12 из 8 (почти всегда последний), DF 5.01. Правило ничьи - порядок T1, в YAML ДО.")
    bullet(doc, "Фиксация когорты (FIXED с источниками): 480 = manifest/key_mapping/cohort (available=1); "
                "467 = included=1, cohort_flow 4_final, T1; 602 = 480 + 122 «не установлено», "
                "в README (протокол v8) - на диске отсутствует → НЕ ПРОВЕРЯЕМО. Новая когорта закрыта.")
    bullet(doc, "Запрос руководителю - черновик vkr9_2_supervisor_request.md (не отправлялся): 4 пункта ТЗ "
                "дословно + верификация 9/20 диагнозов, гистология, условия съёмки; идентификаторов "
                "пациентов в тексте 0 (скан).")
    p(doc, "Выходы: metrics/vkr9_2_rare_{journal,decision_row}.csv, audit/vkr9_2_cohort_fixation.csv, "
           "docs/vkr9_2_supervisor_request.md, configs/vkr9_2_rare.yaml, normalisation/vkr9_2_rare.py.")

    doc.add_heading("4. Этап 9.2б - ранжирование меланомы и специфичность", level=1)
    table(doc,
          ["Задача", "B AUC/AP", "H AUC/AP", "W AUC/AP", "HW AUC/AP"],
          [
              ["MM_vs_rest", "0.6708/0.2516", "0.7837/0.3448", "0.7702/0.3730", "0.7944/0.3797"],
              ["MM_vs_NE", "0.6904/0.5026", "0.8195/0.6458", "0.7691/0.6159", "0.8373/0.6801"],
              ["malignant_vs_benign", "0.7506/0.6310", "0.7935/0.6650", "0.7640/0.6327", "0.7975/0.6745"],
          ])
    bullet(doc, "Среда по 50 блокам (ddof=1); повторная схема (10) даёт типичные те же. Во всех трёх задачах "
                "H > W по AUC, HW - лучший, B - худший. Кросс-сверка с binary_summary: max|Δ|=1.54e-4 "
                "(округление экспорта до 6 знаков, подтверждено полноточностным кэшем <2e-7).")
    bullet(doc, "Порог только внутри обучения - подтверждено по коду (itnt_bin_thresholds.py: inner 3-fold OOF "
                "на внешнем train → choose_threshold → фиксированный порог на тесте; «к тестовым диагнозам "
                "доступа нет»). Замечание: имя правила maxspec90 вводит в заблуждение - код максимизирует "
                "чувствительность при spec ≥ 0.90.")
    bullet(doc, "Контроль 0.8857: = T5_binary.csv строка 14 (MM_vs_rest, W, SVM, spec_actual 0.885697), "
                "воспроизведено из binary_oof+thresholds, delta vs 0.8857 = −2.9e-6 → OK. "
                "В F4 специфичности нет (там только AUC/AP) - число живёт в T5.")
    bullet(doc, "spec < 0.90 в 4 строках из 12 (MM_vs_rest W 0.8857 и HW 0.8928, MM_vs_NE W 0.8892, "
                "malignant HW 0.8984); sens ≥ 0.90 НЕ достигает ни одна строка (максимум 0.5128) → "
                "meets_target=False везде - честно зафиксировано.", bold=True)
    p(doc, "Выходы: metrics/vkr9_2_melanoma_{ranking,threshold_performance,decision_row}.csv, "
           "audit/vkr9_2_f4_row_check.csv, configs/vkr9_2_melanoma.yaml, normalisation/vkr9_2_melanoma.py.")

    doc.add_heading("5. Этап 9.3 - фиксация результата (шаг 24)", level=1)
    bullet(doc, "Реестр семейств: 38 семейств всей работы (волны 1-6, ИТНТ, 7-8, 9) - "
                "fixed_before_computation: yes = 21 (пять основных с доказательством mtime-порядка, "
                "семейства ТЗ, все гейты/тесты волн 7-8, wave9_prereg.yaml), no = 17 (только волны 1-6: "
                "фиксация была в плане/ТЗ, отдельного файла-конфига нет; отклонения плана 36→27 и 36→45 "
                "задокументированы).")
    bullet(doc, "Ledger опыта: 45 записей (все experiment_id журнала), 0 пустых ячеек; "
                "гипотеза/результат/неопределённость/решение по каждой; WEAK=30 (гипотеза в журнале не "
                "зафиксирована), OK=11.")
    bullet(doc, "Ключевые числа: 10/10 VERIFIED по файлам-источникам (H2 0.3343, W 0.3606, HW 0.3534, "
                "p_holm 0.004481/0.016258, ансамбль +0.0031 p=0.87, H−H1 +0.03493, ablation p_holm 3.9e-08, "
                "spatial +0.0017).")
    bullet(doc, "Команда пересборки: rebuild_command.md - раздел A (10 команд волн 7-8), раздел B "
                "(41 скрипт волн 1-6 + приёмки, 51 путь, 0 отсутствует - только проверка путей), "
                "раздел C (GPU-шаги, датасет только чтение, кэши вне git: step20b_fix_cache, vkr81_cache, "
                "vkr84_cache и др.).")
    bullet(doc, "Версии: configs/vkr9_3_versions.csv (python/numpy/pandas/scipy/sklearn/matplotlib, "
                "git HEAD, версии кэшей, seed=42, sha256 splits.json).")
    bullet(doc, "Финальные statements (docs/vkr9_3_final_statements.md): главная метрика BAcc + протокол; "
                "«независимых данных нет - выводы ограничены внутренней проверкой»; "
                "«поиск останавливается после этих проверок, даже если ансамбль не улучшил W; возврат к "
                "3D-CNN/фазовой аугментации/новым архитектурам - только при новой гипотезе или новых данных».",
           bold=True)
    p(doc, "Выходы: audit/vkr9_3_{families,experiment_ledger,key_numbers,versions}.csv, "
           "docs/{rebuild_command,vkr9_3_final_statements}.md, normalisation/vkr9_3_fixation.py.")

    doc.add_heading("6. Итог ВКР (волны 1-9) - ключевые числа для статьи", level=1)
    bullet(doc, "Эталон RF: base 0.2959, H2 0.3343, W(K64) 0.3606, HW 0.3534, Wcv 0.3503, H1 0.2993.")
    bullet(doc, "Значимы только HW−B (+5.75 pp, p_holm 0.0045) и W−B (+6.46 pp, p_holm 0.0163); "
                "H−B/W−H/Wcv−H - не подтверждены.")
    bullet(doc, "Ансамбль H+W: +0.0031 vs W, p=0.87, знак 8/10 - критерий 7.6 не пройден → 8.2 закрыт.")
    bullet(doc, "H−H1: +0.03493 (знак 10/10, но p=0.076 на 50 частях vs 0.008 на повторах - обе схемы указывать).")
    bullet(doc, "Ablation W: 3 сводных показателя обязательны (p_holm 3.9e-08), добавки нестабильны (p=0.764).")
    bullet(doc, "Пространственная структура: +0.0017 < гейта 0.005 - не продолжено (каждый признак по "
                "отдельности дал бы больше - post-hoc, не результат).")
    bullet(doc, "Стабильность K=64: разброс seed ≤0.0085, знак W−H стабилен на 5 конфигурациях.")
    bullet(doc, "Меланома: HW лучший AUC/AP; специфичность W 0.8857 при цели 0.90; sens ≥ 0.90 не достигается.")
    bullet(doc, "SCC не распознаётся никем (0/90 × 6), DF - 6/20 пациентов; когорта 480/467/602 "
                "(602 не проверяемо), новая когорта закрыта.")
    bullet(doc, "Все группы/подгруппы - STRICT, pooled-повтор; выводы - внутренняя валидация.")

    doc.add_heading("7. Артефакты волны 9", level=1)
    bullet(doc, "Скрипты: normalisation/vkr9_1_subgroups.py, vkr9_2_rare.py, vkr9_2_melanoma.py, "
                "vkr9_3_fixation.py, vkr9_report.py (этот файл).")
    bullet(doc, "configs: wave9_prereg.yaml (ДО расчётов), vkr9_1_subgroups.yaml, vkr9_2_rare.yaml, "
                "vkr9_2_melanoma.yaml, vkr9_3_versions.csv.")
    bullet(doc, "metrics: vkr9_1_{groups,group_counts,decision_row}.csv, vkr9_2_rare_{journal,decision_row}.csv, "
                "vkr9_2_melanoma_{ranking,threshold_performance,decision_row}.csv.")
    bullet(doc, "audit: vkr9_1_{strict_check,subsample}.csv, vkr9_2_cohort_fixation.csv, "
                "vkr9_2_f4_row_check.csv, vkr9_3_{families,experiment_ledger(45),key_numbers,versions}.csv.")
    bullet(doc, "docs: vkr9_2_supervisor_request.md (черновик), rebuild_command.md, "
                "vkr9_3_final_statements.md.")
    bullet(doc, "experiments_log.md: vkr9_1_subgroups, vkr9_2_rare, vkr9_2_melanoma, vkr9_3_fixation "
                "(ровно по одной записи каждый).")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print("report saved:", OUT)


if __name__ == "__main__":
    main()
