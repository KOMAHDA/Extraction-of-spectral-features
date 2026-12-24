# -*- coding: utf-8 -*-
"""Report generator for wave 8 (VKR stages 8.3-8.4). print ASCII in logs."""
import os
from docx import Document
from docx.shared import Pt

PROJ = r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features"
OUT = os.path.join(PROJ, "normalisation", "Отчёты", "Отчёт_волна8_шаги_8.3-8.4.docx")


def p(doc, text, bold=False, italic=False):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    return par


def bullet(doc, text, bold=False, italic=False):
    par = doc.add_paragraph(style="List Bullet")
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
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

    doc.add_heading("Отчёт о волне 8: проверка источника прироста (этапы 8.3-8.4)", level=0)
    p(doc, "ВКР: спектральная классификация новообразований кожи (467 пациентов, 8 классов, 151 канал). "
           "Этапы 8.3 (H vs H1 и ablation W) и 8.4 (пространственный контроль) по ТЗ «ВКР - волны 7-9» "
           "от 24.12.2026. Этап 8.1 выполнен в волне 7; этап 8.2 закрыт критерием 7.6 (отрицательный "
           "результат ансамбля - без перебора весов). Дата отчёта: 24.12.2026.")
    p(doc, "Каталоги itnt_audit/, step20b_fix_cache/, pixels/ и датасет - только чтение. Всё новое - в vkr_next/. "
           "Эксперименты: vkr83_hh1, vkr83_ablation, vkr84_recon, vkr84_spatial (experiments_log.md, по одной записи).")

    # 1. Summary
    doc.add_heading("1. Краткие итоги", level=1)
    table(doc,
          ["Этап", "Результат", "Статус"],
          [
              ["8.3а H vs H1", "Δ = +0.034930 (+3.49 pp), знак 10/10; p = 0.0764 (50 частей) / 0.0078 (10 повторов)", "ПОДТВЕРЖДЕНО (неустойчиво к схеме)"],
              ["8.3б ablation W", "stats_only3 − full: p_holm = 3.94e-08 (знак 10/10); freqs_only − full: p = 0.764 (знак 4/10)", "3 сводных показателя необходимы; добавки нестабильны"],
              ["8.4 recon", "маски/координаты/кубы есть у 467/467; PCA не персистентна; 217 пациентов >5000 px", "PARTIAL → 8.4 выполним"],
              ["8.4 spatial (пилот 15)", "B − max(A, C) = +0.0017 < 0.005", "ГЕЙТ НЕ СРАБОТАЛ → STOP_AFTER_PILOT"],
          ])

    # 2. 8.3a
    doc.add_heading("2. Этап 8.3а - H против H1 (дополнительный поисковый анализ)", level=1)
    p(doc, "Сравнение из существующих OOF (multi_oof, методы H и H1) на одинаковых пациентах. "
           "Ключи и y_true идентичны (9340 строк, 0 дубликатов). Сверка с folds/repeats/per_class: "
           "max|Δ| ≤ 1.7e-16. Семейство записано в configs/h_vs_h1.yaml ДО расчётов: ЭКСПЛОРАТОРСКОЕ, "
           "не входит в пять основных Холм-тестов.")
    table(doc,
          ["Схема", "m", "ΔBAcc", "s²", "SE", "t", "p", "CI95"],
          [
              ["50 частей (протокол)", "50", "+0.034929852011 (+3.492985 pp)", "1.379294500997282e-03", "0.019297991643", "1.810025242885", "0.07642674203222503", "[−0.003850914121, +0.073710618143]"],
              ["10 повторов (pooled)", "10", "+0.035008472685 (+3.500847 pp)", "3.019002468749553e-04", "0.010279384011", "3.405697524997", "0.007802592422117171", "[+0.011754890515, +0.058262054854]"],
          ])
    bullet(doc, "Контроль ТЗ (+0,03493): Δ = 0.034929852011, расхождение −1.48e-07 - сошлось до 5 знаков; "
                "H = 0.334258, H1 = 0.299328 (0.3343/0.2993).")
    bullet(doc, "Знак по 10 повторам: 10/10 позитивен (обе схемы). sum_check: PASS (6.94e-18 / 1.39e-17 ≤ 1e-9).")
    bullet(doc, "Источник выигрыша - меланома: MM +0.038833 (0.5027 vs 0.1920 - весь выигрыш), PP +0.007182, "
                "BCC +0.001740, DF +0.000625; теряют SK −0.009902 (0.3505 vs 0.4297), NE −0.002596, HE −0.000952; "
                "SCC 0/0 (не распознаётся обоими).")
    bullet(doc, "Описательно: macro-F1 H 0.3177 / H1 0.2869; acc H 0.4087 / H1 0.3877.")
    bullet(doc, "ВЫВОД: подтверждено по направлению и величине, но значимость НЕУСТОЙЧИВА к схеме агрегирования "
                "(p = 0.076 на 50 частях - CI включает 0; p = 0.008 на 10 повторах) - в ВКР указывать обе схемы.",
           bold=True)
    p(doc, "Выходы: vkr_next/metrics/h_vs_h1_{paired,folds,contributions,repeats}.csv, "
           "vkr_next/configs/h_vs_h1.yaml, normalisation/vkr83_hh1.py.")

    # 3. 8.3b
    doc.add_heading("3. Этап 8.3б - ablation признаков W", level=1)
    p(doc, "Хранилище признаков проверено ДО расчётов (ТЗ «сначала проверить хранение»): файл-на-фолд, "
           "fold00..49.npz, F64 = 467×67 готов во всех 50 частях (150/150 present) - пересборка словарей "
           "не потребовалась. Три варианта на ОДНИХ и тех же словарях/пулах/PCA, обучается заново только "
           "лес (seed=42, RF протокольный), 50 частей. Семейство тестов записано в w_ablation.yaml ДО запуска: "
           "два сравнения, Холм внутри.")
    table(doc,
          ["Вариант", "mean BAcc", "mean F1", "recall_MM", "доля смен ответов vs full"],
          [
              ["full67 (= W, контроль)", "0.3606", "0.3396", "0.4918", "0"],
              ["freqs_only64 (без 3 добавок)", "0.3554", "0.3385", "0.4271", "17.1 %"],
              ["stats_only3 (только 3 сводных)", "0.1881", "0.1725", "0.3111", "70.8 %"],
          ])
    p(doc, "Контроль воспроизведения W: max|Δ| acc/bacc/f1 ≤ 4.96e-07 (округление csv), mean 0.360590 vs 0.3606.")
    table(doc,
          ["Пара", "s²", "SE", "t", "p", "p_holm", "CI95", "Δ (pp)", "знаки (10 повторов)"],
          [
              ["freqs_only64 − full67", "0.0010865893", "0.01712838", "−0.3024", "7.6365356952e-01", "7.6365356952e-01", "[−0.039600, +0.029242]", "−0.518", "4/10 «+», нестабилен"],
              ["stats_only3 − full67", "0.0024574126", "0.02575862", "−6.6951", "1.9689079487e-08", "3.9378158974e-08", "[−0.224220, −0.120693]", "−17.246", "10/10 «−»"],
          ])
    bullet(doc, "Убрать 3 сводных показателя (энтропия + медиана + p90 расстояний) НЕЛЬЗЯ: значимая потеря "
                "(p_holm = 3.94e-08), знак стабильный; теряют полноту все основные классы - BCC −0.453, "
                "HE −0.309, NE −0.232, MM −0.181, SK −0.139, PP −0.096 (выигрывает только DF +0.030).")
    bullet(doc, "Убрать 3 добавки из полного набора при сохранении частот - потеря НЕЗНАЧИМА и нестабильна "
                "по знаку; главная жертва - MM (recall 0.492→0.427, вклад −0.0081), далее SK −0.004, BCC −0.011; "
                "частично выигрывают DF +0.015, NE +0.011, PP +0.010.")
    p(doc, "sum_check: 0 (2.8e-17) и 0.0. SCC = 0 во всех трёх вариантах (9 пациентов - как и в W).")
    bullet(doc, "ВЫВОД: прирост от добавок небольшой и нестабильный по отдельности, но хвост не может быть "
                "убран - стабильность даёт связка «частоты + добавки». Лучший вариант НЕ выбран, "
                "W остаётся ориентиром (ТЗ). Анализ исследовательский (не из пяти основных).", bold=True)
    p(doc, "Выходы: vkr_next/metrics/representation_ablation{,_summary,_tests,_contributions}.csv, "
           "vkr_next/audit/feature_storage_check.csv (150 строк), vkr_next/configs/w_ablation.yaml, "
           "normalisation/vkr83_ablation.py.")

    # 4. 8.4 recon
    doc.add_heading("4. Этап 8.4 - разведка (recon) пространственных данных", level=1)
    table(doc,
          ["Проверка", "Факт", "Статус"],
          [
              ["Маски очагов", "FINAL_MASKS_ALL/*.png, 467/467 (сверено с mask_hashes_467.csv, area_match=1)", "OK"],
              ["Координаты", "pixels/{id}.npz: coords (N,2) = (row, col) + spectra (N,151) у 467/467", "OK"],
              ["Спектры полной маски", "registered_cubes/{id}/*_aligned.tif, 467/467; в npz подвыборка ≤5000 px (217 пациентов >5000)", "PARTIAL"],
              ["Метаданные качества", "step25a_roi_manifest.csv: sat_frac_roi64 >5% ровно у 14 (= ТЗ 9.1), ncc, area_px", "OK"],
              ["Файлы словаря", "fold00..49.npz: F64(467,67), C64(64,151); pixel_pool_fix.npz X(450765,151)", "OK"],
              ["PCA(10) персистентна", "НЕТ - пересобрать детерминированно: PCA(10, rs=42) на train-пуле блока", "PARTIAL"],
              ["Покрытие блоков 0-14", "1401 тест-слот, 467 уникальных пациентов, тройное покрытие 467/467", "OK"],
          ])
    p(doc, "Вердикт: PARTIAL (33 OK / 3 PARTIAL) - 8.4 выполним. Полная выгрузка: "
           "vkr_next/audit/spatial_recon.csv (37 строк), spatial_recon_files.csv, configs/vkr84_recon.json.")

    # 5. 8.4 spatial
    doc.add_heading("5. Этап 8.4 - пространственный контроль (пилот 15 частей)", level=1)
    p(doc, "Три варианта (configs/spatial.yaml записан ДО расчётов): A = частоты по полной маске без добавок "
           "(контроль 1); B = A + 2 пространственных признака (доля одинаковых 4-связных соседей + среднее "
           "расстояние между центрами одинаковых кластеров, реальные координаты); C = те же 2 признака на "
           "метках кластеров, перемешанных внутри маски (контроль 2, seed=42). RF протокольный, "
           "словари - C64 из кэша, PCA(10, rs=42) пересобрана как fit_fold.")
    table(doc,
          ["Вариант", "Роль", "mean BAcc", "std", "macro-F1", "acc"],
          [
              ["A_full_mask", "контроль 1", "0.3536", "0.0268", "0.3369", "0.4360"],
              ["B_spatial", "тестируемый", "0.3564", "0.0334", "0.3401", "0.4353"],
              ["C_shuffled", "контроль 2", "0.3547", "0.0319", "0.3339", "0.4368"],
          ])
    bullet(doc, "ГЕЙТ (записан до расчёта): mean(B) − max(mean(A), mean(C)) = 0.3564 − 0.3547 = +0.0017 "
                "< 0.005 → НЕ СРАБОТАЛ. Решение STOP_AFTER_PILOT зафиксировано в spatial_gate.md ДО "
                "возможного запуска 50; 50 частей и формальные Холм-тесты НЕ запускались.", bold=True)
    bullet(doc, "Описательные парные дельты: B−A = +0.0028 (знаки по повторам + − −), B−C = +0.0017 (+ + −). "
                "Референс W (пуловые частоты, 50 частей) = 0.3606 - все три варианта его не достигают: "
                "частоты полной маски слабее пуловых.")
    bullet(doc, "Качество признаков: same_frac в реальных масках 0.533 (min 0.255, max 0.960) против 0.140 "
                "при перемешивании (уровень случайности); center_dist 0.585 против 1.890. Пар на маску: "
                "min 440, медиана 8332. Структура сильная - но в паре признаки не дают устойчивого выигрыша.")
    bullet(doc, "Post-hoc разбиение B (ТОЛЬКО описательно, вне пре-регистрации, spatial_exploratory_split.csv): "
                "только same_frac → 0.3679 (+0.0143 к A), только center_dist → 0.3643 (+0.0107), оба вместе "
                "(пре-регистрированное B) → 0.3564. Каждый по отдельности больше, чем пара - ВЫБИРАТЬ "
                "постфактум нельзя, гейт считался по зафиксированному B и не прошёл.")
    bullet(doc, "По классам (pooled recall B, d = B−A/B−C): выигрыш сосредоточен на DF 0.083 (+0.067/+0.067), "
                "потери - SK 0.306 (−0.027/−0.043) и HE 0.657 (−0.029/−0.039); MM 0.442 (−0.014/−0.027); "
                "SCC 0.000 везде (9 пациентов, не распознаётся никем).")
    bullet(doc, "Подгруппы (пороги в YAML до расчётов): размер очага - крупные очаги легче "
                "(≤медианы 0.294 vs >медианы 0.381, Spearman r ≈ +0.05…0.07, p > 0.14 - слабо); "
                "качество регистрации (ncc_aligned, медиана 0.8294) - различия нет (r ≈ 0.00, p ≈ 0.93-0.99); "
                "насыщение sat_frac_roi64 - без корреляции (r ≈ 0.02, p = 0.61). Группа sat >5% "
                "(n = 14, 7 классов) во всех выходах помечена «напрямую с 8-классовым не сравнивать» (для 9.1).")
    bullet(doc, "Контроль словаря: точный рефит MiniBatchKMeans воспроизводит кэшированный C64 с ошибкой 0.0; "
                "«пул → F64» = 0.00e+00 на всех 15 частях (багфикс fp-tie внесён ДО результатов пилота, "
                "кэш признаков пересобран). Перечитано 6 047 858 пикселей полных масок (217 пациентов × 151 "
                "tifs-полоса + 250 из npz), пропусков 0, paired-набор = все 467.")
    p(doc, "Выходы: spatial_features.csv (21 015 строк × 69 кол.), spatial_pilot15.csv, spatial_summary.csv, "
           "spatial_by_subgroup.csv, spatial_per_class.csv, spatial_gate.md, spatial_fullmask_freqs.npz "
           "(контуры int32 + частоты 15×64 по patient_key), figures/spatial_pilot.png, "
           "configs/spatial.yaml; кэш results_step1/vkr84_cache/ (487 файлов, ~1.9 ГБ, в git не входит); "
           "скрипт normalisation/vkr84_spatial.py.")

    # 6. Wave conclusion
    doc.add_heading("6. Итог волны 8 и следующие шаги", level=1)
    bullet(doc, "Источник прироста W от H частично локализован: меланома даёт почти весь выигрыш H над H1; "
                "3 сводных показателя W обязательны (p_holm = 3.94e-08), но прирост добавок при сохранении "
                "частот нестабилен (p = 0.764); пространственные признаки (соседи/центры) на пилоте "
                "не проходят гейт (+0.0017 < 0.005) - но каждый признак по отдельности дал бы больше, "
                "что зафиксировано как post-hoc наблюдение, а не результат.")
    bullet(doc, "Честные отрицательные/неустойчивые результаты: 8.2 (критерий 7.6), 8.4 (гейт) - "
                "поиск по этим направлениям остановлен по правилам ТЗ.")
    bullet(doc, "Следующий шаг по ТЗ - волна 9 (шаг 24): 9.1 зависимость от съёмки (STRICT-подгруппы на 466, "
                "sat >5% - 14 пациентов), 9.2 редкие классы (журналы по 9 SCC и 20 DF, меланома ROC-AUC/AP, "
                "сверка специфичности 0.8857 в F4/T5), 9.3 фиксация семейств и остановка поиска.")
    bullet(doc, "Запуск волны 9 - по команде пользователя.")

    # 7. Artifacts
    doc.add_heading("7. Артефакты (дополнительно к отчёту волны 7)", level=1)
    bullet(doc, "Скрипты: normalisation/vkr83_hh1.py, vkr83_ablation.py, vkr84_recon.py, vkr84_spatial.py, "
                "vkr8_report.py (этот файл).")
    bullet(doc, "vkr_next/metrics/: h_vs_h1_{paired,folds,contributions,repeats}.csv, "
                "representation_ablation{,_summary,_tests,_contributions}.csv, "
                "spatial_{features,pilot15,summary,by_subgroup,per_class,exploratory_split}.csv, "
                "spatial_gate.md, spatial_fullmask_freqs.npz.")
    bullet(doc, "vkr_next/audit/: feature_storage_check.csv (150), spatial_recon.csv (37), "
                "spatial_recon_files.csv, spatial_fp_tie_fix.md; логи vkr84_spatial_pilot*.log.")
    bullet(doc, "vkr_next/configs/: h_vs_h1.yaml, w_ablation.yaml, spatial.yaml, vkr84_recon.json.")
    bullet(doc, "vkr_next/figures/: spatial_pilot.png. Кэш: results_step1/vkr84_cache/ (в git не входит).")
    bullet(doc, "experiments_log.md: vkr83_hh1, vkr83_ablation, vkr84_recon, vkr84_spatial "
                "(ровно по одной записи каждый, guard-проверено повторным запуском).")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print("report saved:", OUT)


if __name__ == "__main__":
    main()
