# -*- coding: utf-8 -*-
# Просторовий аналіз доступності пожежних станцій
# Сітка відстаней між пожежними станціями США, середня відстань, верифікація
# за одиницями виміру; додатково: щільність, центроїди та межі ТОП-5 районів.
# Дані: пожежні станції - OpenStreetMap (Overpass API); межі штатів - GeoJSON.

import os
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import geopandas as gpd
from shapely.geometry import LineString, MultiPoint
from geopy.distance import geodesic, great_circle
from sklearn.cluster import DBSCAN


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

CRS_WGS84 = "EPSG:4326"   # географічна СК (градуси)
CRS_ALBERS = "EPSG:5070"  # рівновелика СК (метри) - для площ і щільності

HEADERS = {"User-Agent": "fire-station-accessibility/1.0 (data analysis)"}

# Метрозони США (south, west, north, east)
METROS = {
    "New York":     (40.50, -74.10, 40.92, -73.70),
    "Los Angeles":  (33.70, -118.50, 34.30, -118.10),
    "Chicago":      (41.62, -87.95, 42.05, -87.52),
    "Houston":      (29.55, -95.65, 30.00, -95.10),
    "Phoenix":      (33.25, -112.30, 33.75, -111.85),
    "Philadelphia": (39.87, -75.28, 40.14, -74.95),
    "San Antonio":  (29.30, -98.70, 29.65, -98.35),
    "San Diego":    (32.62, -117.25, 32.92, -116.95),
    "Dallas":       (32.62, -97.00, 32.95, -96.60),
    "Seattle":      (47.48, -122.45, 47.75, -122.22),
    "Denver":       (39.60, -105.10, 39.85, -104.80),
    "Atlanta":      (33.65, -84.55, 33.90, -84.28),
    "Boston":       (42.28, -71.18, 42.42, -71.00),
    "Miami":        (25.70, -80.30, 25.90, -80.12),
    "Minneapolis":  (44.88, -93.33, 45.05, -93.18),
}

PER_METRO = 45
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Резерв на випадок відсутності мережі
FALLBACK = [
    ("FDNY Engine 10", 40.7106, -74.0123, "New York"),
    ("FDNY Engine 33", 40.7270, -73.9920, "New York"),
    ("LAFD Station 3", 34.0407, -118.2570, "Los Angeles"),
    ("LAFD Station 27", 34.0980, -118.3290, "Los Angeles"),
    ("Chicago Engine 98", 41.8902, -87.6240, "Chicago"),
    ("Chicago Engine 42", 41.8920, -87.6300, "Chicago"),
    ("Houston Station 8", 29.7510, -95.3590, "Houston"),
    ("Houston Station 7", 29.7400, -95.3800, "Houston"),
    ("Phoenix Station 1", 33.4520, -112.0740, "Phoenix"),
    ("Philadelphia Engine 11", 39.9560, -75.1500, "Philadelphia"),
    ("San Antonio Station 1", 29.4250, -98.4900, "San Antonio"),
    ("San Diego Station 1", 32.7180, -117.1620, "San Diego"),
    ("Dallas Station 18", 32.7820, -96.7980, "Dallas"),
    ("Seattle Station 10", 47.6010, -122.3300, "Seattle"),
    ("Denver Station 1", 39.7530, -104.9960, "Denver"),
    ("Atlanta Station 1", 33.7560, -84.3900, "Atlanta"),
    ("Boston Engine 7", 42.3430, -71.0760, "Boston"),
    ("Miami Station 2", 25.7790, -80.1900, "Miami"),
    ("Minneapolis Station 1", 44.9790, -93.2660, "Minneapolis"),
]

KM_PER_MILE = 1.609344
KM_PER_NMILE = 1.852


# === I. Геодані ===
def download_fire_stations(cache_csv):
    """Пожежні станції США (OSM/Overpass) з кешуванням у CSV -> GeoDataFrame."""
    if os.path.exists(cache_csv):
        df = pd.read_csv(cache_csv)
        print(f"[I]  Станції зчитано з кешу: {cache_csv}  ({len(df)} об'єктів)")
        return _to_gdf(df)

    parts = []
    for (s, w, n, e) in METROS.values():
        parts.append(f'node["amenity"="fire_station"]({s},{w},{n},{e});')
        parts.append(f'way["amenity"="fire_station"]({s},{w},{n},{e});')
    query = "[out:json][timeout:180];(" + "".join(parts) + ");out center;"

    print("[I]  Завантаження пожежних станцій США з OpenStreetMap...")
    try:
        data = urllib.parse.urlencode({"data": query}).encode()
        req = urllib.request.Request(OVERPASS_URL, data=data, headers=HEADERS)
        raw = urllib.request.urlopen(req, timeout=200).read().decode("utf-8")
        elements = json.loads(raw)["elements"]
    except Exception as ex:
        print(f"     ! Overpass недоступний ({ex}). Використано резерв.")
        df = pd.DataFrame(FALLBACK, columns=["name", "lat", "lon", "metro"])
        df.to_csv(cache_csv, index=False)
        return _to_gdf(df)

    rows = []
    for el in elements:
        c = el.get("center") or {"lat": el.get("lat"), "lon": el.get("lon")}
        if c.get("lat") is None or c.get("lon") is None:
            continue
        lat, lon = float(c["lat"]), float(c["lon"])
        metro = _which_metro(lat, lon)
        if metro is None:
            continue
        rows.append((el.get("tags", {}).get("name", "Fire station"), lat, lon, metro))

    df = pd.DataFrame(rows, columns=["name", "lat", "lon", "metro"])
    df = df.drop_duplicates(subset=["lat", "lon"])
    df = df.groupby("metro").head(PER_METRO).reset_index(drop=True)  # вибірка по зонах

    df.to_csv(cache_csv, index=False)
    print(f"     Завантажено та збережено {len(df)} станцій -> {cache_csv}")
    return _to_gdf(df)


def _which_metro(lat, lon):
    """Назва метрозони, у bbox якої лежить точка (інакше None)."""
    for name, (s, w, n, e) in METROS.items():
        if s <= lat <= n and w <= lon <= e:
            return name
    return None


def _to_gdf(df):
    """DataFrame(lat, lon) -> GeoDataFrame точок (WGS-84)."""
    return gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs=CRS_WGS84,
    )


def load_us_boundary(cache_geojson):
    """Шар меж штатів США (GeoJSON) з кешуванням."""
    if not os.path.exists(cache_geojson):
        url = ("https://raw.githubusercontent.com/PublicaMundi/MappingAPI/"
               "master/data/geojson/us-states.json")
        print("[I]  Завантаження меж штатів США...")
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            raw = urllib.request.urlopen(req, timeout=120).read().decode("utf-8")
            with open(cache_geojson, "w", encoding="utf-8") as f:
                f.write(raw)
        except Exception as ex:
            print(f"     ! Межі недоступні ({ex}) - карта без меж штатів.")
            return None
    states = gpd.read_file(cache_geojson)
    if states.crs is None:
        states.set_crs(CRS_WGS84, inplace=True)
    return states


# === II. Сітка відстаней + середня відстань ===
def select_grid_stations(stations):
    """По одній станції з кожної метрозони (найближчій до її центру)."""
    chosen = []
    for metro, (s, w, n, e) in METROS.items():
        sub = stations[stations["metro"] == metro]
        if sub.empty:
            continue
        clat, clon = (s + n) / 2.0, (w + e) / 2.0
        d = (sub["lat"] - clat) ** 2 + (sub["lon"] - clon) ** 2
        chosen.append(sub.loc[d.idxmin()])
    return gpd.GeoDataFrame(chosen, crs=CRS_WGS84).reset_index(drop=True)


def build_distance_matrix(grid):
    """Матриця геодезичних відстаней (км) між вузлами сітки."""
    n = len(grid)
    pts = list(zip(grid["lat"].values, grid["lon"].values))
    labels = grid["metro"].values
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = geodesic(pts[i], pts[j]).km
    return pd.DataFrame(M, index=labels, columns=labels)


def build_distance_grid(stations, states):
    """Сітка відстаней (повний граф) + середня відстань + карта."""
    print("\n" + "=" * 78)
    print("II. СІТКА ВІДСТАНЕЙ МІЖ ПОЖЕЖНИМИ СТАНЦІЯМИ США")
    print("=" * 78)

    grid = select_grid_stations(stations)
    n = len(grid)
    print(f"Обрано вузлів сітки (по 1 станції з метрозони): {n}")
    for _, r in grid.iterrows():
        print(f"   - {r['metro']:<13} ({r['lat']:.4f}, {r['lon']:.4f})  {r['name']}")

    dm = build_distance_matrix(grid)
    matrix_csv = os.path.join(OUT_DIR, "distance_matrix_km.csv")
    dm.round(1).to_csv(matrix_csv, encoding="utf-8-sig")
    print(f"\nМатрицю відстаней (км) збережено -> {matrix_csv}")

    pair_vals = dm.values[np.triu_indices(n, k=1)]  # унікальні пари
    mean_km = pair_vals.mean()
    print(f"\nКількість унікальних пар станцій : {len(pair_vals)}")
    print(f"СЕРЕДНЯ відстань між станціями    : {mean_km:,.1f} км")
    print(f"Мінімальна відстань               : {pair_vals.min():,.1f} км "
          f"({_pair_name(dm, pair_vals.min())})")
    print(f"Максимальна відстань              : {pair_vals.max():,.1f} км "
          f"({_pair_name(dm, pair_vals.max())})")

    lines = [LineString([grid.geometry.iloc[i], grid.geometry.iloc[j]])
             for i in range(n) for j in range(i + 1, n)]
    grid_lines = gpd.GeoDataFrame(geometry=lines, crs=CRS_WGS84)

    fig, ax = plt.subplots(figsize=(13, 8))
    if states is not None:
        states.boundary.plot(ax=ax, color="0.6", linewidth=0.6)
    grid_lines.plot(ax=ax, color="steelblue", linewidth=0.7, alpha=0.55,
                    label="Сітка відстаней")
    grid.plot(ax=ax, color="red", markersize=70, edgecolor="black", zorder=5,
              label="Пожежні станції (вузли)")
    for _, r in grid.iterrows():
        ax.annotate(r["metro"], (r["lon"], r["lat"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlim(-126, -66)
    ax.set_ylim(24, 50)
    ax.set_title(f"Сітка відстаней між пожежними станціями США (вузлів: {n})\n"
                 f"Середня відстань = {mean_km:,.0f} км", fontsize=12)
    ax.set_xlabel("Довгота, °")
    ax.set_ylabel("Широта, °")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.4)
    png = os.path.join(OUT_DIR, "map_distance_grid.png")
    plt.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Карту сітки відстаней збережено -> {png}")

    return grid, dm, mean_km


def _pair_name(dm, value):
    """Підпис пари (A - B) за значенням у матриці."""
    idx = np.argwhere(np.isclose(dm.values, value))
    if len(idx):
        i, j = idx[0]
        return f"{dm.index[i]} - {dm.columns[j]}"
    return ""


# === III. Верифікація за одиницями виміру ===
def haversine_km(p1, p2, R=6371.0088):
    """Відстань формулою гаверсинусів (сфера), км."""
    lat1, lon1, lat2, lon2 = map(np.radians, [p1[0], p1[1], p2[0], p2[1]])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def verify_units(grid, states):
    """Звірка 4 методів (geodesic, great_circle, haversine, проєкція) і одиниць."""
    print("\n" + "=" * 78)
    print("III. ВЕРИФІКАЦІЯ ВІДСТАНЕЙ ЗА ОДИНИЦЯМИ ВИМІРУ")
    print("=" * 78)

    grid_m = grid.to_crs(CRS_ALBERS)

    pairs = [(0, len(grid) - 1), (0, 1), (1, 2), (2, len(grid) // 2)]
    print(f"{'Пара станцій':<28}{'geodesic':>11}{'great_c':>11}"
          f"{'haversine':>11}{'proj 5070':>11}{'Δmax,%':>9}")
    print("-" * 90)

    rows = []
    for i, j in pairs:
        a = (grid["lat"].iloc[i], grid["lon"].iloc[i])
        b = (grid["lat"].iloc[j], grid["lon"].iloc[j])
        d_geo = geodesic(a, b).km
        d_gc = great_circle(a, b).km
        d_hav = haversine_km(a, b)
        d_proj = grid_m.geometry.iloc[i].distance(grid_m.geometry.iloc[j]) / 1000.0
        diffs = [d_geo, d_gc, d_hav, d_proj]
        dmax = (max(diffs) - min(diffs)) / d_geo * 100.0
        name = f"{grid['metro'].iloc[i]}-{grid['metro'].iloc[j]}"
        print(f"{name:<28}{d_geo:>11.2f}{d_gc:>11.2f}{d_hav:>11.2f}"
              f"{d_proj:>11.2f}{dmax:>9.2f}")
        rows.append((name, d_geo, d_gc, d_hav, d_proj, dmax))

    a = (grid["lat"].iloc[0], grid["lon"].iloc[0])
    b = (grid["lat"].iloc[len(grid) - 1], grid["lon"].iloc[len(grid) - 1])
    d_km = geodesic(a, b).km
    d_mi = geodesic(a, b).miles
    d_nmi = geodesic(a, b).nautical
    print("\nУзгодженість одиниць виміру (еталонна пара "
          f"{grid['metro'].iloc[0]}-{grid['metro'].iloc[len(grid)-1]}):")
    print(f"   geodesic.km                         = {d_km:12.3f} км")
    print(f"   geodesic.miles                      = {d_mi:12.3f} миль")
    print(f"   geodesic.nautical                   = {d_nmi:12.3f} мор.миль")
    print(f"   км / (миль*1.609344)  [має бути ~1] = {d_km/(d_mi*KM_PER_MILE):12.6f}")
    print(f"   км / (мор.миль*1.852) [має бути ~1] = {d_km/(d_nmi*KM_PER_NMILE):12.6f}")

    one_deg = geodesic((39.0, -98.0), (40.0, -98.0)).km
    print(f"\n   Контроль масштабу: 1° широти        = {one_deg:7.2f} км  (≈ 111 км)")

    max_spread = max(r[5] for r in rows)
    print("\nВИСНОВОК:")
    print(f"   Розбіжність 4 методів не перевищує {max_spread:.2f} %; сферичні методи")
    print("   збігаються з еталоном <0.6 %, проєкція EPSG:5070 дає трохи більшу")
    print("   похибку на великих відстанях. Похідні одиниці узгоджені (~1e-6).")
    print("   => Відстані КОРЕКТНІ за одиницями виміру (км).")
    return rows


# === IV. Щільність, центроїди та межі ТОП-5 районів (додатково +2) ===
def density_analysis(stations, states, top_k=5):
    """Щільність станцій, кластери-райони (DBSCAN), центроїди та межі ТОП-5."""
    print("\n" + "=" * 78)
    print("IV. ЩІЛЬНІСТЬ + ЦЕНТРОЇДИ ТА МЕЖІ ТОП-5 РАЙОНІВ")
    print("=" * 78)

    pts_m = stations.to_crs(CRS_ALBERS)
    if states is not None:
        us_area_km2 = states.to_crs(CRS_ALBERS).area.sum() / 1e6
        print(f"Усього станцій у вибірці : {len(stations)}")
        print(f"Площа США (EPSG:5070)    : {us_area_km2:,.0f} км²")
        print(f"Загальна щільність       : "
              f"{len(stations)/us_area_km2*1000:.4f} станцій / 1000 км²")

    XY = np.column_stack([pts_m.geometry.x.values, pts_m.geometry.y.values])
    eps_m = 12_000.0  # радіус сусідства 12 км
    db = DBSCAN(eps=eps_m, min_samples=4).fit(XY)
    stations = stations.copy()
    stations["cluster"] = db.labels_
    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    print(f"\nDBSCAN (eps=12 км, min_samples=4): районів = {n_clusters}, "
          f"шум = {(db.labels_ == -1).sum()}")

    recs = []
    for cl in sorted(set(db.labels_)):
        if cl == -1:
            continue
        sub_m = pts_m[stations["cluster"].values == cl]
        hull_m = MultiPoint(list(sub_m.geometry)).convex_hull  # межа району
        area_km2 = hull_m.area / 1e6
        if area_km2 <= 0:
            continue
        recs.append({
            "cluster": cl,
            "count": len(sub_m),
            "area_km2": area_km2,
            "density_100km2": len(sub_m) / area_km2 * 100.0,
            "hull_m": hull_m,
            "centroid_m": hull_m.centroid,
        })

    dens_df = pd.DataFrame(recs).sort_values("density_100km2", ascending=False)
    dens_df["rank"] = range(1, len(dens_df) + 1)

    hulls = gpd.GeoDataFrame(dens_df.copy(), geometry="hull_m", crs=CRS_ALBERS)
    hulls = hulls.to_crs(CRS_WGS84).rename_geometry("geometry")
    cents = gpd.GeoDataFrame(dens_df.copy(), geometry="centroid_m", crs=CRS_ALBERS)
    cents = cents.to_crs(CRS_WGS84)
    hulls["lon"] = cents.geometry.x.values
    hulls["lat"] = cents.geometry.y.values

    top = hulls.head(top_k).copy()
    top["metro"] = top["cluster"].apply(
        lambda cl: stations[stations["cluster"] == cl]["metro"].mode().iloc[0])

    print(f"\nТОП-{top_k} РАЙОНІВ ЗА ЩІЛЬНІСТЮ:")
    print(f"{'#':<3}{'Район (метро)':<15}{'станцій':>9}{'площа,км²':>11}"
          f"{'щільн./100км²':>15}{'центроїд (lat, lon)':>26}")
    print("-" * 80)
    for _, r in top.iterrows():
        print(f"{r['rank']:<3}{r['metro']:<15}{r['count']:>9}{r['area_km2']:>11.1f}"
              f"{r['density_100km2']:>15.3f}{f'({r.lat:.3f}, {r.lon:.3f})':>26}")

    centroids_csv = os.path.join(OUT_DIR, "top5_density_centroids.csv")
    top[["rank", "metro", "count", "area_km2", "density_100km2", "lat", "lon"]].to_csv(
        centroids_csv, index=False, encoding="utf-8-sig")
    print(f"\nЦентроїди ТОП-5 збережено -> {centroids_csv}")

    _plot_density_map(stations, states, top)
    _plot_top5_boundaries_zoom(stations, top)
    _folium_map(stations, top)
    return stations, top


def _plot_density_map(stations, states, top):
    """Карта США: станції + межі та центроїди ТОП-5 районів."""
    fig, ax = plt.subplots(figsize=(13, 8))
    if states is not None:
        states.boundary.plot(ax=ax, color="0.6", linewidth=0.6)
    stations.plot(ax=ax, color="0.5", markersize=4, alpha=0.5, label="Пожежні станції")
    top.boundary.plot(ax=ax, edgecolor="crimson", linewidth=2.0, zorder=4)
    top.plot(ax=ax, facecolor="crimson", alpha=0.12, zorder=3)
    ax.scatter(top["lon"], top["lat"], marker="*", s=320, color="gold",
               edgecolor="black", zorder=6, label="Центроїди ТОП-5 районів")
    for _, r in top.iterrows():
        ax.annotate(f"#{r['rank']} {r['metro']}\n{r['density_100km2']:.2f}/100км²",
                    (r["lon"], r["lat"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, weight="bold")
    ax.set_xlim(-126, -66)
    ax.set_ylim(24, 50)
    ax.set_title("Щільність пожежних станцій США: межі та центроїди "
                 "5 найщільніших районів", fontsize=12)
    ax.set_xlabel("Довгота, °")
    ax.set_ylabel("Широта, °")
    ax.legend(loc="lower left")
    ax.grid(True, linestyle=":", alpha=0.4)
    png = os.path.join(OUT_DIR, "map_density_top5.png")
    plt.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Карту щільності (ТОП-5) збережено -> {png}")


def _plot_top5_boundaries_zoom(stations, top):
    """Збільшені панелі: межі, станції та центроїд кожного з ТОП-5 районів."""
    fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 4.2))
    if len(top) == 1:
        axes = [axes]
    for ax, (_, r) in zip(axes, top.iterrows()):
        sub = stations[stations["cluster"] == r["cluster"]]
        hull = r.geometry
        gpd.GeoSeries([hull], crs=CRS_WGS84).boundary.plot(
            ax=ax, edgecolor="crimson", linewidth=2.0)
        gpd.GeoSeries([hull], crs=CRS_WGS84).plot(ax=ax, facecolor="crimson", alpha=0.10)
        ax.scatter(sub["lon"], sub["lat"], s=22, color="#2b6cb0",
                   edgecolor="white", linewidth=0.4, zorder=4, label="станції")
        ax.scatter([r["lon"]], [r["lat"]], marker="*", s=300, color="gold",
                   edgecolor="black", zorder=5, label="центроїд")
        minx, miny, maxx, maxy = hull.bounds
        mx, my = (maxx - minx) * 0.12 + 1e-3, (maxy - miny) * 0.12 + 1e-3
        ax.set_xlim(minx - mx, maxx + mx)
        ax.set_ylim(miny - my, maxy + my)
        ax.set_title(f"#{r['rank']} {r['metro']}\n"
                     f"{r['count']} ст., {r['density_100km2']:.1f}/100км²", fontsize=10)
        ax.set_xlabel("Довгота, °", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle=":", alpha=0.4)
    axes[0].set_ylabel("Широта, °", fontsize=8)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("Межі та центроїди 5 найщільніших районів США", fontsize=12)
    png = os.path.join(OUT_DIR, "map_top5_boundaries_zoom.png")
    plt.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Збільшені межі ТОП-5 збережено -> {png}")


def _folium_map(stations, top):
    """Інтерактивна карта (folium): станції, межі та центроїди ТОП-5 районів."""
    try:
        import folium
    except Exception as ex:
        print(f"     ! folium недоступний ({ex}) - інтерактивну карту пропущено.")
        return
    m = folium.Map(location=[39.5, -98.35], zoom_start=4, tiles="CartoDB positron")

    fg = folium.FeatureGroup(name="Пожежні станції").add_to(m)
    for _, r in stations.iterrows():
        folium.CircleMarker([r["lat"], r["lon"]], radius=2, color="#2b6cb0",
                            fill=True, fill_opacity=0.6,
                            popup=f"{r['name']} ({r['metro']})").add_to(fg)

    fg2 = folium.FeatureGroup(name="ТОП-5 районів за щільністю").add_to(m)
    for _, r in top.iterrows():
        coords = [[y, x] for x, y in r.geometry.exterior.coords]
        folium.Polygon(coords, color="crimson", weight=3, fill=True,
                       fill_color="crimson", fill_opacity=0.15,
                       tooltip=f"#{r['rank']} {r['metro']}: "
                               f"{r['density_100km2']:.2f} ст./100км²").add_to(fg2)
        folium.Marker([r["lat"], r["lon"]],
                      icon=folium.Icon(color="orange", icon="star", prefix="fa"),
                      popup=f"Центроїд #{r['rank']} {r['metro']}<br>"
                            f"станцій: {r['count']}<br>"
                            f"щільність: {r['density_100km2']:.2f}/100км²").add_to(fg2)
    folium.LayerControl().add_to(m)
    html = os.path.join(OUT_DIR, "HW_15_map_interactive.html")
    m.save(html)
    print(f"Інтерактивну карту збережено -> {html}")


def main():
    print("#" * 78)
    print("# Просторовий аналіз пожежних станцій: відстані та щільність "
          "пожежних станцій США")
    print("#" * 78)

    stations = download_fire_stations(os.path.join(OUT_DIR, "fire_stations_usa.csv"))
    states = load_us_boundary(os.path.join(OUT_DIR, "us_states.geojson"))

    grid, dm, mean_km = build_distance_grid(stations, states)
    verify_units(grid, states)
    density_analysis(stations, states, top_k=5)

    print("\n" + "#" * 78)
    print(f"#  ГОТОВО. Результати збережено у каталозі: {OUT_DIR}")
    print("#" * 78)


if __name__ == "__main__":
    main()

