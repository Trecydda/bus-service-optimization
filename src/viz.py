# src/viz.py
"""Визуализация: карта графа G и (на следующих этапах) графики результатов"""
import argparse
import functools
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import folium

from src.graph_builder import ROOT, load_graph_csv

RESULTS_DIR = ROOT / "results"
CENTER = (56.12, 47.25)     # центр Чебоксар

# Тайлы OpenStreetMap отдаются только при заголовке Referer, а у карты, открытой как
# локальный файл (file://), его нет — сервер возвращает «Access blocked».
# Поэтому карту открываем через локальный веб-сервер (serve).
SERVE_PORT = 8765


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


def plot_network_map(G, depots=(), warehouses=(), path=None):
    """Карта графа G: перегоны, остановки, депо и склады"""
    m = folium.Map(location=CENTER, zoom_start=12)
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
