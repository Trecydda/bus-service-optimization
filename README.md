# Сервисная сеть муниципального пассажирского транспорта (г. Чебоксары)

Курсовая работа по дисциплине «Теория графов сервисной логистики»: моделирование и оптимизация
сервисной сети на основе графовых и марковских моделей. Граф G — сеть остановок, депо и склада,
по которой едут ремонтные бригады; граф H — жизненный цикл отказа машины (цепь Маркова);
дискретно-событийная имитация связывает их и сравнивает стратегии обслуживания.

## Запуск

Python 3.11 (требуется ≥ 3.10). Версии библиотек — в [requirements.txt](requirements.txt).

```bash
pip install -r requirements.txt
python main.py && python -m pytest
```

`python main.py` выполняет весь расчёт (~3 мин): сеть G → граф H и аналитика → имитация baseline,
сверка с аналитикой, стресс → все сценарии → `results/` и рисунки `report/figures/`.
`python -m pytest` — 74 теста (инварианты, контрольные примеры, крайние случаи).

Отдельные этапы:

| Команда | Что делает | Результат |
|---|---|---|
| `python -m src.network_analysis` | сеть G: маршруты, поток, характеристики, зоны | `results/network_*`, `results/network_map.html` |
| `python -m src.markov_analysis` | граф H: Q, π, K_г, MTTR, M/M/c | `results/markov_*`, `results/mmc_crews.csv` |
| `python -m src.experiments` | имитация baseline, сверка с CTMC, задержки, стресс, чувствительность к запасу | `results/sim_*`, `results/event_log_baseline.csv`, `results/stock_sensitivity.csv` |
| `python -m src.scenarios` | все сценарии на общих seed, ответы на вопросы | `results/scenarios_summary.csv`, `results/scenarios_diff.csv`, `results/scenarios_answers.json`, `results/scenarios/` |
| `python -m src.report` | сборка пояснительной записки | `report/Пояснительная_записка.md` и `.docx` |
| `python -m src.viz` | карта графа на OpenStreetMap через `http://localhost:8765` | `results/graph_map.html` |

Данные (уже лежат в `data/`, пересобирать не нужно):

- `python -m src.graph_builder` — граф из сырых данных `cheb_data/`; машины маршрутов из
  `fleet.excluded_routes` не попадают, оторванные от города компоненты (> 1 км) удаляются;
- `python -m src.bus_parser` — сбор данных с buscheb.ru (`--night` — серия снимков для поиска депо);
- `python -m src.snapshot [путь]` — таблицы машин из снапшота.

## Сценарии

| Файл `config/` | Что меняется относительно baseline |
|---|---|
| `baseline.yaml` | все параметры модели с источниками |
| `alt1a_extra_crew.yaml` | +1 бригада в депо D1 |
| `alt1b_safety_stock.yaml` | страховой запас: s и S каждой детали +2 шт. |
| `alt2_new_warehouse.yaml` | второй склад у ост. «Театр юного зрителя», суммарный запас тот же |
| `alt3_stress.yaml` | стресс: у 30 % автобусов интенсивность отказов ×2 |
| `alt3b_stress_safety_stock.yaml` | стресс + страховой запас (комбинированное решение) |
| `training_C1…C4.yaml` | обучение одной бригады: квалификация 1,0 → 1,2 |

Альтернатива наследует baseline (ключ `base:`) и задаёт только отличия.

## Структура

| Каталог | Содержимое |
|---|---|
| `data/` | граф маршрутов `nodes.csv`, `edges.csv`; машины `vehicles.csv`, `route_fleet.csv` |
| `config/` | конфигурации baseline и альтернатив (YAML) |
| `src/` | `graph_builder`, `snapshot`, `bus_parser` — данные; `crew_network`, `network_analysis` — граф G; `markov`, `markov_analysis` — граф H; `transitions` — связь G ↔ H; `simulation`, `stats`, `experiments` — имитация; `scenarios` — сценарии; `entities`, `config` — объекты и параметры; `viz`, `report` — рисунки и записка |
| `tests/` | тесты pytest |
| `results/` | машиночитаемые итоги (CSV/JSON) и сводная таблица KPI `scenarios_summary.csv` |
| `report/` | пояснительная записка: главы `*.md`, рисунки `figures/`, собранная `Пояснительная_записка.md/.docx` |

## Словарь данных

`data/nodes.csv` — вершины (остановки):

| Поле | Описание | Единицы |
|---|---|---|
| `stid` | ID остановки на buscheb.ru | — |
| `stname` | название остановки | — |
| `lat`, `lng` | координаты | градусы WGS-84 |

`data/edges.csv` — рёбра (перегоны между соседними остановками маршрутов, в обе стороны):

| Поле | Описание | Единицы |
|---|---|---|
| `source`, `target` | `stid` начала и конца | — |
| `weight` | расстояние по прямой (формула гаверсинуса) | м |
| `n_routes` | число машин, прошедших по ребру (сырые JSON — прогнозы отдельных машин) | шт. |
| `routes` | ID машин (vid) через `;` | — |

`data/vehicles.csv` — машины на линии по снапшоту (`src/snapshot.py`):

| Поле | Описание | Единицы |
|---|---|---|
| `vid` | ID машины на buscheb.ru | — |
| `rid`, `rnum` | ID и номер маршрута | — |
| `gos_num` | госномер (автобус) или бортовой номер (троллейбус) | — |
| `type` | `bus` / `trolleybus` | — |
| `lat`, `lng` | средняя позиция за снапшот | градусы WGS-84 |
| `n_obs` | число снимков с этой машиной | шт. |
| `moved_m` | смещение за снапшот (< 5 м — стоит) | м |

`data/route_fleet.csv` — `rnum`, `n_vehicles` (машин на маршруте), `type` (преобладающий тип).

`results/scenarios_summary.csv` — по строке на сценарий: среднее KPI и границы 95 % ДИ
(`<kpi>_lo`, `<kpi>_hi`). KPI: `mttr_h` (ч), `availability` (доля), `wait_crew_h` (ч),
`share_wait_part` (доля), `crew_util_mean`, `crew_util_max` (доля времени), `cost_per_day` (₽/сут).

Параметры модели и их источники — `config/baseline.yaml`; обоснование — глава 1 записки.
