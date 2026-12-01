# src/report.py
"""
Сборка пояснительной записки: титульный лист + главы report/*.md + приложения
(листинги и таблицы подставляются из кода и results/, чтобы не расходиться с ними).
Результат — report/Пояснительная_записка.md и, если установлен pypandoc_binary, .docx.
"""
import re
import sys

import pandas as pd

from src.graph_builder import ROOT

REPORT_DIR = ROOT / "report"
OUT_MD = REPORT_DIR / "Пояснительная_записка.md"
OUT_DOCX = REPORT_DIR / "Пояснительная_записка.docx"

TITLE = """\
<div align="center">

[Наименование учебного заведения]

[Кафедра]

&nbsp;

**КУРСОВАЯ РАБОТА**

по дисциплине «Теория графов сервисной логистики»

**Моделирование и оптимизация сервисной сети муниципального пассажирского транспорта
на основе графовых и марковских моделей (на примере г. Чебоксары)**

&nbsp;

Выполнил: студент группы [группа] [ФИО]

Руководитель: [должность, ФИО]

&nbsp;

Чебоксары, 2026

</div>

# Индивидуальное задание

| Пункт | Содержание |
|---|---|
| Тема | Моделирование и оптимизация сервисной сети муниципального пассажирского транспорта на основе графовых и марковских моделей (на примере г. Чебоксары) |
| Объект | Аварийное обслуживание автобусов и троллейбусов на линии: 355 машин, 4 депо с выездными бригадами, склад запасных частей |
| Исходные данные | Маршруты и остановки, снапшот машин на линии (buscheb.ru); координаты депо, тариф, вакансии, цены деталей (собраны вручную); экспертные оценки отказов и времён ремонта |
| Управленческий вопрос | Как максимизировать коэффициент готовности парка при минимальных затратах: нанять бригаду или увеличить страховой запас; где разместить новый склад; кого обучать |
| Обязательные элементы | граф G (маршрут, поток, ≥ 3 характеристики, кластеризация); граф H (CTMC, стационарный режим, $K_г$); связь Q(G); имитация (≥ 1000 циклов, 95 % ДИ); baseline и ≥ 3 альтернативы |
| Средства | Python 3.11, NetworkX, NumPy, SciPy, pandas, Matplotlib, pytest |
"""

CHAPTERS = ["vvedenie.md", "glava1_predmetnaya_oblast.md", "glava2_servisnaya_set.md",
            "glava3_graf_sostoyaniy.md", "glava4_integraciya.md", "glava5_imitaciya.md",
            "glava6_scenarii.md", "glava7_verifikaciya.md", "zaklyuchenie.md", "istochniki.md"]

MERMAID = re.compile(r"```mermaid.*?```\n?", re.S)


def _listing(path, title):
    code = (ROOT / path).read_text(encoding="utf-8")
    return f"## {title}\n\nФайл `{path}`.\n\n```python\n{code.rstrip()}\n```\n"


def _kpi_table():
    s = pd.read_csv(ROOT / "results" / "scenarios_summary.csv")
    cols = {"title": "Сценарий", "mttr_h": "MTTR, ч", "availability": "K_г",
            "wait_crew_h": "Ожид. бригады, ч", "share_wait_part": "Доля ожид. детали",
            "crew_util_mean": "ρ ср.", "crew_util_max": "ρ max", "cost_per_day": "Затраты, ₽/сут"}
    t = s[list(cols)].rename(columns=cols)
    fmt = {"MTTR, ч": "{:.3f}", "K_г": "{:.5f}", "Ожид. бригады, ч": "{:.3f}",
           "Доля ожид. детали": "{:.3f}", "ρ ср.": "{:.3f}", "ρ max": "{:.3f}",
           "Затраты, ₽/сут": "{:,.0f}"}
    for c, f in fmt.items():
        t[c] = t[c].map(lambda v, f=f: f.format(v).replace(",", " "))
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    rows = "".join("| " + " | ".join(map(str, r)) + " |\n" for r in t.itertuples(index=False))
    return head + rows


def appendices():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"^# .*\n", "", readme, count=1).replace("\n## ", "\n### ")
    return "\n".join([
        "# Приложение А. Листинги функций расчёта вероятностей\n",
        "Функции связи G ↔ H (п. 5.7 задания): доступность A, срочность U, приоритет E, "
        "вероятность ожидания детали, интенсивности Q(G) для заявки и обратная связь H → G.\n",
        _listing("src/transitions.py", "А.1. Модуль transitions"),
        "# Приложение Б. Сводная таблица KPI сценариев\n",
        "Средние по 30 прогонам с общими seed (`results/scenarios_summary.csv`; "
        "доверительные интервалы — в главе 6 и в файле).\n",
        _kpi_table(),
        "\n# Приложение В. Состав проекта и запуск\n",
        readme,
    ])


def build():
    parts = [TITLE]
    for name in CHAPTERS:
        text = (REPORT_DIR / name).read_text(encoding="utf-8")
        parts.append(MERMAID.sub("", text))
    parts.append(appendices())
    md = "\n\n".join(p.strip() + "\n" for p in parts)
    OUT_MD.write_text(md, encoding="utf-8")
    words = len(re.sub(r"```.*?```", "", md, flags=re.S).split())
    print(f"{OUT_MD.name}: {words} слов без листингов, рисунков: {md.count('![')}")
    try:
        import pypandoc
    except ImportError:
        print("pypandoc_binary не установлен — .docx не собран")
        return
    pypandoc.convert_file(str(OUT_MD), "docx", outputfile=str(OUT_DOCX),
                          extra_args=["--toc", f"--resource-path={REPORT_DIR}",
                                      "--metadata=title:Пояснительная записка",
                                      "--metadata=toc-title:Содержание"])
    print(f"Собран {OUT_DOCX.name}")


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    build()
