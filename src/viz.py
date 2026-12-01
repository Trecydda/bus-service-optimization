# src/viz.py
"""Визуализация: карты графа G (folium) и рисунки для записки (matplotlib)"""
import argparse
import functools
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull, QhullError  # noqa: E402

from src.graph_builder import ROOT, load_graph_csv  # noqa: E402

RESULTS_DIR = ROOT / "results"
CENTER = (56.12, 47.25)     # центр Чебоксар

# Тайлы OpenStreetMap отдаются только при заголовке Referer, а у карты, открытой как
# локальный файл (file://), его нет — сервер возвращает «Access blocked».
# Поэтому карту открываем через локальный веб-сервер (serve).
SERVE_PORT = 8765

FIG_DIR = ROOT / "report" / "figures"

# Цвета рисунков (палитра dataviz): синий — данные, оранжевый — выделенное,
# серый — фон, чернила — подписи и депо
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#b5b4ae"
BLUE, BLUE_LIGHT, ORANGE, GREEN = "#2a78d6", "#cde2fb", "#eb6834", "#008300"


def _edges_layer(G, name, color, weight=2, opacity=0.6):
    """Слой перегонов; по одной линии на пару вершин (граф двунаправленный)"""
    layer = folium.FeatureGroup(name=name)
    seen = set()
    for u, v, data in G.edges(data=True):
        if (v, u) in seen:
            continue
        seen.add((u, v))
        folium.PolyLine(
            [(G.nodes[u]["lat"], G.nodes[u]["lng"]), (G.nodes[v]["lat"], G.nodes[v]["lng"])],
            color=color, weight=weight, opacity=opacity,
            tooltip=f"{G.nodes[u]['name']} — {G.nodes[v]['name']}: "
                    f"{data.get('weight', 0):.0f} м, машин {data.get('n_routes', '?')}",
        ).add_to(layer)
    return layer


def _stops_layer(G, name, color, radius=3):
    layer = folium.FeatureGroup(name=name)
    for n, a in G.nodes(data=True):
        folium.CircleMarker(
            (a["lat"], a["lng"]), radius=radius, color=color, fill=True,
            fill_opacity=0.9, weight=1, tooltip=f"{a['name']} (stid {n})",
        ).add_to(layer)
    return layer


def plot_network_map(G, depots=(), warehouses=(), path=None, tiles="OpenStreetMap"):
    """
    Карта графа G: перегоны, остановки, депо и склады.
    tiles="Esri.WorldGrayCanvas" — подложка, которая работает и внутри Jupyter (без Referer)
    """
    m = folium.Map(location=CENTER, zoom_start=12, tiles=tiles)
    _edges_layer(G, f"Перегоны ({G.number_of_edges() // 2})", "#2b6cb0").add_to(m)
    _stops_layer(G, f"Остановки ({G.number_of_nodes()})", "#1a365d", 2).add_to(m)

    layer = folium.FeatureGroup(name="Депо и склады")
    for d in depots:
        folium.Marker((d.lat, d.lng), tooltip=f"Депо {d.id}: {d.name} ({d.kind})",
                      icon=folium.Icon(color="black", icon="wrench", prefix="fa")).add_to(layer)
    for w in warehouses:
        a = G.nodes[w.stid]
        folium.Marker((a["lat"], a["lng"]), tooltip=f"Склад {w.id} (у ост. {a['name']})",
                      icon=folium.Icon(color="green", icon="cubes", prefix="fa")).add_to(layer)
    layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    if path:
        m.save(path)
    return m


# --- рисунки сети G для записки (PNG) ---

def _xy(G, nodes):
    """Плоские координаты: долгота × cos(широты), широта — чтобы не искажать масштаб"""
    k = np.cos(np.radians(CENTER[0]))
    return np.array([[G.nodes[n]["lng"] * k, G.nodes[n]["lat"]] for n in nodes])


def _base_axes(title):
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=150)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    return fig, ax


def _draw_edges(ax, G, edges, color, width=0.6, alpha=1.0, style="-", zorder=1):
    for a, b in edges:
        (x1, y1), (x2, y2) = _xy(G, [a, b])
        ax.plot([x1, x2], [y1, y2], color=color, lw=width, alpha=alpha, ls=style,
                zorder=zorder, solid_capstyle="round")


def _draw_facilities(ax, G, depots, warehouses):
    for d in depots:
        x, y = _xy(G, [d.node])[0]
        ax.scatter(x, y, s=70, marker="s", color=INK, edgecolor="white", lw=1.5, zorder=6)
        ax.annotate(d.id, (x, y), xytext=(6, 6), textcoords="offset points",
                    fontsize=9, color=INK, zorder=7)
    for w in warehouses:
        x, y = _xy(G, [w.node])[0]
        ax.scatter(x, y, s=90, marker="^", color=GREEN, edgecolor="white", lw=1.5, zorder=6)
        ax.annotate(w.id, (x, y), xytext=(6, -12), textcoords="offset points",
                    fontsize=9, color=INK, zorder=7)


def _legend(ax, handles):
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9, labelcolor=INK_2)


def _h_line(color, label, width=1.5, style="-"):
    return plt.Line2D([], [], color=color, lw=width, ls=style, label=label)


def _h_dot(color, label, marker="o", size=7, hollow=False):
    return plt.Line2D([], [], color=color, marker=marker, ls="", markersize=size, label=label,
                      markerfacecolor="white" if hollow else color, markeredgewidth=1.4)


def plot_network_structure(network, depots, warehouses, path):
    """Сеть G: перегоны маршрутов (толщина ∝ числу машин), рёбра близости, депо, склад"""
    from src.crew_network import PROXIMITY, ROUTE, STOP

    G = network.G
    fig, ax = _base_axes("Сервисная сеть G: перегоны маршрутов и рёбра близости")
    prox = [(a, b) for a, b, k in G.edges(data="kind") if k == PROXIMITY]
    _draw_edges(ax, G, prox, MUTED, 0.5, style=(0, (2, 2)))
    for a, b, d in G.edges(data=True):
        if d["kind"] == ROUTE:
            _draw_edges(ax, G, [(a, b)], BLUE, 0.5 + 0.12 * d["n_routes"], zorder=2)
    stops = [n for n, k in G.nodes(data="kind") if k == STOP]
    xy = _xy(G, stops)
    ax.scatter(xy[:, 0], xy[:, 1], s=4, color=INK_2, zorder=3)
    _draw_facilities(ax, G, depots, warehouses)
    _legend(ax, [_h_line(BLUE, "перегон маршрута (толщина — число машин)"),
                 _h_line(MUTED, "ребро близости ≤ 600 м", 1, (0, (2, 2))),
                 _h_dot(INK, "депо", "s"), _h_dot(GREEN, "склад", "^")])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_critical(network, bridges, articulation, betweenness, depots, path, top=10):
    """Критические элементы: мосты, точки сочленения, узлы с наибольшим посредничеством"""
    G = network.G
    S = network.stops_graph()
    fig, ax = _base_axes("Критические элементы сети G")
    _draw_edges(ax, G, S.edges, MUTED, 0.5)
    _draw_edges(ax, G, bridges, ORANGE, 2.2, zorder=3)
    nodes = list(S)
    xy = _xy(G, nodes)
    bc = np.array([betweenness[n] for n in nodes])
    ax.scatter(xy[:, 0], xy[:, 1], s=4 + 400 * bc / bc.max(), color=BLUE, alpha=0.75,
               edgecolor="white", lw=0.5, zorder=4)
    art = _xy(G, articulation)
    ax.scatter(art[:, 0], art[:, 1], s=22, facecolor="white", edgecolor=ORANGE, lw=1.4, zorder=5)
    # топ узлов — номерами на карте, названия списком (подписи на коридоре слипаются)
    ranked = sorted(betweenness, key=betweenness.get, reverse=True)[:top]
    for i, n in enumerate(ranked, 1):
        x, y = _xy(G, [n])[0]
        ax.annotate(str(i), (x, y), xytext=(0, 9 if i % 2 else -13), textcoords="offset points",
                    fontsize=8, weight="bold", color=INK, ha="center", zorder=7)
    names = "\n".join(f"{i}. {G.nodes[n]['name']}" for i, n in enumerate(ranked, 1))
    ax.text(0.01, 0.02, "Наибольшее посредничество:\n" + names, transform=ax.transAxes,
            fontsize=8, color=INK_2, va="bottom", linespacing=1.4)
    _draw_facilities(ax, G, depots, [])
    _legend(ax, [_h_line(ORANGE, f"мост ({len(bridges)})", 2.2),
                 _h_dot(ORANGE, f"точка сочленения ({len(articulation)})", "o", 6, hollow=True),
                 _h_dot(BLUE, "посредничество (размер)"), _h_dot(INK, "депо", "s")])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_clusters(network, clusters, sites, depots, warehouses, path):
    """
    Зоны обслуживания (Louvain): контур и номер зоны вместо цвета — 9 зон
    цветом надёжно не различить; ★ — лучшее место склада в зоне (1-медиана).
    """
    G = network.G
    fig, ax = _base_axes("Зоны обслуживания (Louvain) и кандидаты на размещение склада")
    _draw_edges(ax, G, network.stops_graph().edges, MUTED, 0.4)
    for i, cluster in enumerate(clusters, 1):
        xy = _xy(G, cluster)
        ax.scatter(xy[:, 0], xy[:, 1], s=5, color=BLUE, zorder=3)
        try:
            hull = xy[ConvexHull(xy).vertices]
            ax.fill(hull[:, 0], hull[:, 1], facecolor=BLUE_LIGHT, edgecolor=BLUE,
                    alpha=0.45, lw=1.2, zorder=2)
        except (QhullError, ValueError):
            pass
        cx, cy = xy.mean(axis=0)
        ax.text(cx, cy, str(i), fontsize=13, weight="bold", color=INK, ha="center",
                va="center", zorder=8,
                bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=BLUE, lw=1))
    s = _xy(G, sites)
    ax.scatter(s[:, 0], s[:, 1], s=160, marker="*", color=ORANGE, edgecolor="white",
               lw=0.8, zorder=7)
    _draw_facilities(ax, G, depots, warehouses)
    _legend(ax, [_h_dot(BLUE, "остановка зоны"), _h_dot(ORANGE, "лучшее место склада в зоне", "*", 12),
                 _h_dot(INK, "депо", "s"), _h_dot(GREEN, "склад", "^")])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_crew_map(network, clusters, sites, bridges, depots, warehouses, path):
    """Интерактивная карта сети G: рёбра по видам, мосты, зоны, кандидаты на склад"""
    from src.crew_network import LINK, PROXIMITY, ROUTE

    G = network.G
    m = folium.Map(location=CENTER, zoom_start=12)

    def line(a, b, **kw):
        return folium.PolyLine([(G.nodes[a]["lat"], G.nodes[a]["lng"]),
                                (G.nodes[b]["lat"], G.nodes[b]["lng"])], **kw)

    groups = {ROUTE: folium.FeatureGroup(name="Перегоны маршрутов"),
              PROXIMITY: folium.FeatureGroup(name="Рёбра близости"),
              LINK: folium.FeatureGroup(name="Подъезды к депо")}
    for a, b, d in G.edges(data=True):
        tip = (f"{G.nodes[a]['name']} — {G.nodes[b]['name']}: {d['length_m']:.0f} м, "
               f"{d['time_h'] * 60:.1f} мин, машин {d['n_routes']}")
        if d["kind"] == ROUTE:
            line(a, b, color=BLUE, weight=1 + 0.25 * d["n_routes"], opacity=0.7, tooltip=tip)\
                .add_to(groups[ROUTE])
        else:
            line(a, b, color="#8a8984", weight=1.5, opacity=0.6, dash_array="4 4", tooltip=tip)\
                .add_to(groups[d["kind"]])
    for g in groups.values():
        g.add_to(m)

    crit = folium.FeatureGroup(name=f"Мосты ({len(bridges)})")
    for a, b in bridges:
        line(a, b, color=ORANGE, weight=5, opacity=0.9, tooltip="мост").add_to(crit)
    crit.add_to(m)

    zones = folium.FeatureGroup(name=f"Зоны обслуживания ({len(clusters)})", show=False)
    for i, cluster in enumerate(clusters, 1):
        pts = np.array([[G.nodes[n]["lat"], G.nodes[n]["lng"]] for n in cluster])
        try:
            folium.Polygon(pts[ConvexHull(pts).vertices].tolist(), color=BLUE, weight=1.5,
                           fill=True, fill_opacity=0.12, tooltip=f"Зона {i}: {len(cluster)} ост.")\
                .add_to(zones)
        except (QhullError, ValueError):
            pass
    for i, n in enumerate(sites, 1):
        folium.Marker((G.nodes[n]["lat"], G.nodes[n]["lng"]),
                      tooltip=f"Зона {i}: лучшее место склада — {G.nodes[n]['name']}",
                      icon=folium.Icon(color="orange", icon="star", prefix="fa")).add_to(zones)
    zones.add_to(m)

    fac = folium.FeatureGroup(name="Депо и склады")
    for d in depots:
        folium.Marker((d.lat, d.lng), tooltip=f"Депо {d.id}: {d.name}",
                      icon=folium.Icon(color="black", icon="wrench", prefix="fa")).add_to(fac)
    for w in warehouses:
        folium.Marker((w.lat, w.lng), tooltip=f"Склад {w.id} (у ост. {w.name})",
                      icon=folium.Icon(color="green", icon="cubes", prefix="fa")).add_to(fac)
    fac.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(path)
    return m


# Виды вершин G: (подпись, цвет, маркер matplotlib); порядок — приоритет, если вершина
# подходит под несколько видов (склад на точке сочленения считается складом)
VERTEX_KINDS = {
    "depot": ("депо", "#0b0b0b", "s"),
    "warehouse": ("остановка со складом", "#008300", "^"),
    "articulation": ("точка сочленения", "#eb6834", "D"),
    "depot_link": ("подъезд к депо (≤ 600 м)", "#6250d6", "o"),
    "merged": ("склеенная пара остановок", "#2a78d6", "o"),
    "single": ("одиночная остановка", "#b5b4ae", "o"),
}


def vertex_kinds(network, articulation, warehouses):
    """Вид каждой вершины сети G по приоритету VERTEX_KINDS"""
    from src.crew_network import FACILITY, LINK

    G = network.G
    wh = {w.node for w in warehouses}
    art = set(articulation)
    link = {n for a, b, k in G.edges(data="kind") if k == LINK for n in (a, b)}
    kinds = {}
    for n, a in G.nodes(data=True):
        if a["kind"] == FACILITY:
            kinds[n] = "depot"
        elif n in wh:
            kinds[n] = "warehouse"
        elif n in art:
            kinds[n] = "articulation"
        elif n in link:
            kinds[n] = "depot_link"
        elif len(a["stids"]) > 1:
            kinds[n] = "merged"
        else:
            kinds[n] = "single"
    return kinds


def plot_vertex_types(network, articulation, warehouses, path):
    """Рисунок: вершины сети G разного вида разным цветом и маркером"""
    G = network.G
    kinds = vertex_kinds(network, articulation, warehouses)
    fig, ax = _base_axes("Виды вершин сервисной сети G")
    _draw_edges(ax, G, G.edges, MUTED, 0.4, alpha=0.6)
    handles = []
    for z, (kind, (label, color, marker)) in enumerate(reversed(VERTEX_KINDS.items())):
        nodes = [n for n, k in kinds.items() if k == kind]
        if not nodes:
            continue
        xy = _xy(G, nodes)
        big = kind in ("depot", "warehouse")
        ax.scatter(xy[:, 0], xy[:, 1], s=80 if big else 14, marker=marker, color=color,
                   edgecolor="white", lw=1.2 if big else 0.4, zorder=3 + z)
        if big:
            wh_id = {w.node: w.id for w in warehouses}
            for n, (x, y) in zip(nodes, xy):
                ax.annotate(wh_id.get(n, n), (x, y), xytext=(6, 6 if kind == "depot" else -12),
                            textcoords="offset points", fontsize=9, color=INK, zorder=10)
        handles.append(_h_dot(color, f"{label} ({len(nodes)})", marker, 8 if big else 6))
    _legend(ax, handles[::-1])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_vertex_map(network, articulation, warehouses, path=None, tiles="OpenStreetMap"):
    """Интерактивная карта видов вершин G: каждый вид — отдельный слой"""
    G = network.G
    kinds = vertex_kinds(network, articulation, warehouses)
    m = folium.Map(location=CENTER, zoom_start=12, tiles=tiles)
    edges = folium.FeatureGroup(name="Рёбра")
    for a, b in G.edges:
        folium.PolyLine([(G.nodes[a]["lat"], G.nodes[a]["lng"]),
                         (G.nodes[b]["lat"], G.nodes[b]["lng"])],
                        color="#8a8984", weight=1, opacity=0.5).add_to(edges)
    edges.add_to(m)
    for kind, (label, color, _) in VERTEX_KINDS.items():
        nodes = [n for n, k in kinds.items() if k == kind]
        layer = folium.FeatureGroup(name=f"{label} ({len(nodes)})")
        big = kind in ("depot", "warehouse")
        for n in nodes:
            a = G.nodes[n]
            stids = ", ".join(map(str, a.get("stids", ()))) or "—"
            folium.CircleMarker((a["lat"], a["lng"]), radius=8 if big else 4, color=color,
                                fill=True, fill_opacity=0.9, weight=1,
                                tooltip=f"{a['name']} — {label}; вершина {n}, stid: {stids}")\
                .add_to(layer)
        layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    if path:
        m.save(path)
    return m


# --- граф H и аналитика (этап 4) ---

TYPE_LABELS = {"bus": "автобус", "trolleybus": "троллейбус"}
TYPE_COLORS = {"bus": BLUE, "trolleybus": ORANGE}

# Раскладка графа H: основной путь — слева направо, сверху — ожидание детали,
# снизу — эвакуация; возврат «Контроль → Работа» — дугой под всей схемой
_H_POS = {0: (0, 0), 1: (2.6, 0), 2: (5.2, 0), 3: (7.8, 1.5), 4: (10.4, 0),
          5: (7.8, -1.5), 6: (10.4, -1.5), 7: (13, 0)}
_H_BOTTOM = -2.6     # уровень ломаной «Контроль → Работа»


def _fmt_time(h):
    if h >= 10:
        return f"{h:.0f} ч"
    if h >= 1:
        return f"{h:.1f} ч"
    return f"{h * 60:.0f} мин"


def plot_state_diagram(Q, info, path):
    """
    Граф H: вершины — состояния со средним временем пребывания, рёбра — интенсивности q_ij.
    """
    from matplotlib.patches import FancyArrowPatch

    from src.markov import STATE_NAMES, State

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
    ax.axis("off")
    ax.set_title("Граф состояний H (автобус): среднее время в состоянии и интенсивности q_ij, 1/ч",
                 loc="left", fontsize=11, color=INK)
    sojourn = info["mean_sojourn_h"]
    for st in State:
        x, y = _H_POS[st]
        name = STATE_NAMES[st]
        t = sojourn[name]
        sub = "≈ 500 ч" if st == State.WORK else _fmt_time(t)
        ax.text(x, y, f"{name}\n{sub}", ha="center", va="center", fontsize=9, color=INK, zorder=4,
                bbox=dict(boxstyle="round,pad=0.5", fc=BLUE_LIGHT if st else "white",
                          ec=BLUE, lw=1.2))
    curved = {(7, 4): 0.6}
    n = len(Q)
    for i in range(n):
        for j in range(n):
            if i == j or Q[i, j] <= 0:
                continue
            (x1, y1), (x2, y2) = _H_POS[i], _H_POS[j]
            if (i, j) == (State.CONTROL, State.WORK):
                # возврат на линию — ломаной под схемой, чтобы не пересекать ветку эвакуации
                xs, ys = [x1, x1, x2], [y1 - 0.35, _H_BOTTOM, _H_BOTTOM]
                ax.plot(xs, ys, color=INK_2, lw=1.1, zorder=2)
                ax.add_patch(FancyArrowPatch((x2, _H_BOTTOM), (x2, y2 - 0.35), arrowstyle="-|>",
                                             mutation_scale=12, color=INK_2, lw=1.1, zorder=2))
                ax.text((x1 + x2) / 2, _H_BOTTOM, f"{Q[i, j]:.3g}", fontsize=8, color=INK,
                        ha="center", va="center", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
                continue
            rad = curved.get((i, j), 0.0)
            arrow = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                                    arrowstyle="-|>", mutation_scale=12, color=INK_2, lw=1.1,
                                    shrinkA=34, shrinkB=34, zorder=2)
            ax.add_patch(arrow)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if rad:     # середина дуги arc3 смещена на rad/2 · (dy, −dx)
                mx += rad * (y2 - y1) / 2
                my -= rad * (x2 - x1) / 2
            ax.text(mx, my, f"{Q[i, j]:.3g}", fontsize=8, color=INK, ha="center", va="center",
                    zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_xlim(-1, 14)
    ax.set_ylim(-2.9, 2.2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _line_chart(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2)
    ax.grid(axis="y", color="#e6e5e1", lw=0.8)
    return fig, ax


def plot_markov_recovery(analyzers, path, t_max=36):
    """P(машина на линии к моменту t | отказ в момент 0) — кривая восстановления"""
    from src.markov import State

    fig, ax = _line_chart("Вероятность вернуться на линию после отказа",
                          "время после отказа, ч", "P(Работа)")
    t = np.linspace(0, t_max, 241)
    for vtype, an in analyzers.items():
        p0 = np.eye(len(State))[State.WAIT_CREW]
        y = [an.transient(p0, x)[State.WORK] for x in t]
        # кривые типов почти совпадают — подписи у концов слиплись бы, хватает легенды
        ax.plot(t, y, color=TYPE_COLORS[vtype], lw=2, label=TYPE_LABELS[vtype])
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK_2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_markov_convergence(analyzers, path, t_max=150):
    """‖p(t) − π‖₁ при старте из «Ожидания бригады» — выход на стационарный режим"""
    from src.markov import State

    fig, ax = _line_chart("Сходимость к стационарному распределению",
                          "время, ч", "‖p(t) − π‖₁ (лог. шкала)")
    t = np.linspace(0, t_max, 301)
    for vtype, an in analyzers.items():
        pi = an.stationary()
        p0 = np.eye(len(State))[State.WAIT_CREW]
        y = [np.abs(an.transient(p0, x) - pi).sum() for x in t]
        ax.semilogy(t, y, color=TYPE_COLORS[vtype], lw=2, label=TYPE_LABELS[vtype])
    ax.axhline(1e-3, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.annotate("ε = 10⁻³", (t_max, 1e-3), xytext=(-4, 4), textcoords="offset points",
                ha="right", fontsize=8, color=INK_2)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK_2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --- интеграция G ↔ H и имитация (этапы 5–6) ---

AQUA, VIOLET = "#1baf7a", "#6250d6"
SERIES = [BLUE, ORANGE, AQUA]            # первые три слота палитры — различимы попарно


def _panels(n, title, width=11, height=4.2):
    fig, axes = plt.subplots(1, n, figsize=(width, height), dpi=150)
    axes = np.atleast_1d(axes)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def plot_p_wait_sensitivity(cfg, path):
    """P_wait = (1 − A)^(1/(U·E)): по доступности A при разных U и при разных E"""
    from src.transitions import p_wait_part

    A = np.linspace(0, 1, 201)
    fig, (a1, a2) = _panels(2, "Чувствительность вероятности ожидания детали P_wait")
    for color, U in zip(SERIES, (0.6, 0.8, 1.0)):
        a1.plot(A, [p_wait_part(a, U, 1.0) for a in A], color=color, lw=2, label=f"U = {U}")
    a1.set_title("E = 1,0; разная критичность U", fontsize=9, color=INK_2, loc="left")
    for color, E in zip(SERIES, (0.8, 1.0, 1.2)):
        a2.plot(A, [p_wait_part(a, 0.8, E) for a in A], color=color, lw=2, label=f"E = {E}")
    a2.set_title("U = 0,8; разный приоритет E", fontsize=9, color=INK_2, loc="left")
    for ax in (a1, a2):
        ax.set_xlabel("доступность деталей A", color=INK_2, fontsize=9)
        ax.set_ylabel("P_wait", color=INK_2, fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_recovery_hist(restore_h, mean_h, path):
    """Распределение времени восстановления (лог. шкала: типичный ремонт и хвост эвакуаций)"""
    fig, ax = _line_chart("Распределение времени восстановления (baseline, все прогоны)",
                          "время от отказа до возврата на линию, ч (лог. шкала)", "доля заявок")
    x = np.asarray(restore_h)
    bins = np.logspace(np.log10(max(x.min(), 0.1)), np.log10(x.max()), 45)
    ax.hist(x, bins=bins, weights=np.full(len(x), 1 / len(x)), color=BLUE, edgecolor="white", lw=0.6)
    ax.set_xscale("log")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.15)                 # место под подписи над столбцами
    med = np.median(x)
    for value, label, color, ls, ha, dx in ((mean_h, f"MTTR (среднее) = {mean_h:.2f} ч", INK, (0, (4, 3)), "left", 5),
                                            (med, f"медиана = {med:.2f} ч", INK_2, (0, (2, 2)), "right", -5)):
        ax.axvline(value, color=color, lw=1.2, ls=ls)
        ax.annotate(label, (value, top * 1.08), xytext=(dx, 0), textcoords="offset points",
                    ha=ha, fontsize=8.5, color=color,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _hbars(ax, labels, values, lo=None, hi=None, color=BLUE, fmt="{:.2f}"):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.6, edgecolor="white")
    if lo is not None:
        ax.errorbar(values, y, xerr=[np.asarray(values) - lo, np.asarray(hi) - values],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.set_yticks(y, labels, fontsize=8, color=INK_2)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6e5e1", lw=0.8)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, values):
        ax.annotate(fmt.format(v), (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)


def plot_critical_elements(crews, parts, path):
    """Загрузка бригад (с 95 % ДИ) и доля времени без запаса по деталям"""
    fig, (a1, a2) = _panels(2, "Критические элементы по имитации (baseline)", height=4)
    _hbars(a1, [f"{c} ({d})" for c, d in zip(crews["crew"], crews["depot"])],
           crews["mean"].values, crews["ci_low"].values, crews["ci_high"].values)
    a1.set_title("загрузка бригад ρ", fontsize=9, color=INK_2, loc="left")
    a1.set_xlim(0, max(crews["ci_high"]) * 1.25)
    _hbars(a2, parts["part"].tolist(), parts["stockout_share"].values, color=ORANGE, fmt="{:.0%}")
    a2.set_title("доля времени с нулевым запасом", fontsize=9, color=INK_2, loc="left")
    a2.set_xlim(0, parts["stockout_share"].max() * 1.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_stress(stress, path):
    """Рост λ у 30 % автобусов: загрузка бригад и дефицит деталей против baseline"""
    fig, (a1, a2) = _panels(2, "Стресс: у 30 % автобусов интенсивность отказов ×2", height=4)
    crews = list(stress["baseline"]["crew_util"])
    parts = list(stress["baseline"]["stockout"])
    for ax, keys, field_, label in ((a1, crews, "crew_util", "загрузка бригад ρ"),
                                    (a2, parts, "stockout", "доля времени без запаса")):
        y = np.arange(len(keys))
        for off, (name, color, lab) in zip((-0.18, 0.18), (("baseline", MUTED, "baseline"),
                                                           ("stress", ORANGE, "стресс"))):
            ax.barh(y + off, [stress[name][field_][k] for k in keys], height=0.34, color=color,
                    label=lab, edgecolor="white")
        ax.set_yticks(y, keys, fontsize=8, color=INK_2)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#e6e5e1", lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(label, fontsize=9, color=INK_2, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_stock_sensitivity(df, path):
    """Влияние уровня запаса (s и S × k) на ожидание детали и на затраты"""
    fig, (a1, a2) = _panels(2, "Влияние запаса деталей (s и S умножены на k)")
    k = df["factor"]
    a1.fill_between(k, df["share_wait_part_lo"], df["share_wait_part_hi"], color=BLUE_LIGHT)
    a1.plot(k, df["share_wait_part"], color=BLUE, lw=2, marker="o", ms=5)
    a1.set_title("доля заявок с ожиданием детали (95 % ДИ)", fontsize=9, color=INK_2, loc="left")
    a1.set_ylim(0, None)
    cost = df["cost_per_day"] / 1000
    a2.fill_between(k, df["cost_per_day_lo"] / 1000, df["cost_per_day_hi"] / 1000, color=BLUE_LIGHT)
    a2.plot(k, cost, color=BLUE, lw=2, marker="o", ms=5)
    # «колено»: наименьший k, затраты которого статистически неотличимы от минимальных
    knee = df.index[df["cost_per_day_lo"] <= df["cost_per_day_hi"].min()][0]
    a2.scatter([k[knee]], [cost[knee]], s=70, color=ORANGE, zorder=5)
    a2.annotate(f"k = {k[knee]}: дальше выигрыш\nв пределах ДИ", (k[knee], cost[knee]),
                xytext=(8, 14), textcoords="offset points", fontsize=8.5, color=INK)
    a2.set_title("суммарные затраты, тыс. ₽/сут (95 % ДИ)", fontsize=9, color=INK_2, loc="left")
    for ax in (a1, a2):
        ax.set_xlabel("множитель запаса k", color=INK_2, fontsize=9)
        ax.axvline(1.0, color=MUTED, lw=1, ls=(0, (3, 3)))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --- сценарный эксперимент (этап 7) ---

def _dot_ci(ax, labels, mean, lo, hi, ref=None, fmt="{:.3g}", highlight=()):
    """Точка + 95 % ДИ по каждому сценарию; ref — значение baseline (пунктир)"""
    y = np.arange(len(labels))
    colors = [ORANGE if i in highlight else BLUE for i in range(len(labels))]
    ax.errorbar(mean, y, xerr=[np.asarray(mean) - lo, np.asarray(hi) - mean], fmt="none",
                ecolor=INK_2, elinewidth=1.2, capsize=3, zorder=2)
    ax.scatter(mean, y, s=36, color=colors, zorder=3, edgecolor="white", lw=0.8)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(y, labels, fontsize=8, color=INK_2)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6e5e1", lw=0.8)
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, mean):
        ax.annotate(fmt.format(v), (v, yi), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7, color=INK)


def plot_scenarios(summary, path):
    """Сравнение сценариев: 4 KPI, точка — среднее, отрезок — 95 % ДИ, пунктир — baseline"""
    panels = [("mttr_h", "MTTR, ч", "{:.2f}", 1), ("availability", "коэффициент готовности K_г", "{:.4f}", 1),
              ("crew_util_max", "загрузка самой занятой бригады", "{:.2f}", 1),
              ("cost_per_day", "затраты, тыс. ₽/сут", "{:.0f}", 1000)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=150)
    fig.suptitle("Сравнение сценариев (среднее и 95 % ДИ по прогонам с общими seed)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    base = summary.set_index("scenario").loc["baseline"]
    best = summary["cost_per_day"].idxmin()
    for ax, (k, title, fmt, scale) in zip(axes.flat, panels):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=8)
        labels = summary["title"].tolist() if ax in axes[:, 0] else [""] * len(summary)
        _dot_ci(ax, labels, summary[k] / scale, summary[f"{k}_lo"] / scale, summary[f"{k}_hi"] / scale,
                base[k] / scale, fmt, highlight={summary.index.get_loc(best)})
        ax.set_title(title, fontsize=9, color=INK_2, loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_training(diffs, path):
    """Обучение каждой бригады: изменение MTTR и затрат против baseline (парные ДИ)"""
    fig, (a1, a2) = _panels(2, "Кого обучать: эффект обучения бригады (skill 1,0 → 1,2) против baseline",
                            height=3.6)
    for ax, k, title, scale, fmt in ((a1, "mttr_h", "изменение MTTR, мин", 60, "{:+.1f}"),
                                     (a2, "cost_per_day", "изменение затрат, ₽/сут", 1, "{:+.0f}")):
        d = diffs[diffs.kpi == k]
        labels = [s.replace("training_", "бригада ") for s in d["scenario"]]
        best = int(np.argmin(d["diff"].to_numpy()))
        _dot_ci(ax, labels, d["diff"] * scale, d["ci_low"] * scale, d["ci_high"] * scale, 0, fmt,
                highlight={best})
        ax.set_title(title, fontsize=9, color=INK_2, loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_warehouse_sites(sites, base, path):
    """Второй склад в разных кандидатах: затраты и K_г (95 % ДИ), пунктир — baseline"""
    fig, (a1, a2) = _panels(2, "Где разместить второй склад: кандидаты по зонам (имитация)", height=3.8)
    labels = [n if z == 0 else f"зона {z}: {n}" for z, n in zip(sites["zone"], sites["site_name"])]
    best = {int(np.flatnonzero(sites["zone"].to_numpy() > 0)[0])}   # лучший реальный кандидат
    _dot_ci(a1, labels, sites["cost_per_day"] / 1000, sites["cost_per_day_lo"] / 1000,
            sites["cost_per_day_hi"] / 1000, base["cost_per_day"] / 1000, "{:.1f}", highlight=best)
    a1.set_title("затраты, тыс. ₽/сут", fontsize=9, color=INK_2, loc="left")
    _dot_ci(a2, [""] * len(labels), sites["availability"], sites["availability_lo"],
            sites["availability_hi"], base["availability"], "{:.4f}", highlight=best)
    a2.set_title("коэффициент готовности K_г", fontsize=9, color=INK_2, loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def serve(path, port=SERVE_PORT):
    """Открывает HTML из results/ в браузере через http://localhost (до Ctrl+C)"""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(path.parent))
    with ThreadingHTTPServer(("localhost", port), handler) as httpd:
        url = f"http://localhost:{port}/{path.name}"
        print(f"Карта открыта: {url} (остановить — Ctrl+C)")
        webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    from src.config import load_config

    args = argparse.ArgumentParser(description="Карта графа G")
    args.add_argument("--no-serve", action="store_true", help="только сохранить HTML")
    opts = args.parse_args()

    cfg = load_config()
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "graph_map.html"
    plot_network_map(load_graph_csv(), cfg.depots, cfg.warehouses, path=path)
    print(f"Карта: {path}")
    if not opts.no_serve:
        serve(path)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
