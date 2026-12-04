import streamlit as st
import osmnx as ox
import folium
import requests
import html
import geopandas as gpd
import pandas as pd
import sqlite3
import os
import zipfile
import numpy as np

from zoneinfo import ZoneInfo
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from shapely.geometry import LineString, Point
from streamlit_folium import st_folium
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh


IST = ZoneInfo("Asia/Kolkata")


def chennai_now():
    return datetime.now(IST)


st.set_page_config(
    page_title="Chennai Smart Traffic Control",
    page_icon="🚦",
    layout="wide"
)

st_autorefresh(interval=300000, key="traffic_auto_refresh")


st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: white;
}
[data-testid="stSidebar"] {
    background: #111c30;
}
h1, h2, h3 {
    color: #60a5fa;
}
div[data-testid="stMetric"] {
    background: #17243a;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


st.title("🚦 Chennai Smart Traffic Control")
st.caption(
    "Chennai road monitoring with TomTom live traffic, "
    "OpenStreetMap road identification, historical analysis, "
    "machine learning prediction and smart alternative routes"
)


DATABASE_PATH = "data/traffic_history.db"


# --------------------------------------------------
# DATABASE FUNCTIONS
# --------------------------------------------------

def init_database():
    os.makedirs("data", exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS traffic_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                segment_key TEXT NOT NULL,
                road_name TEXT,
                road_type TEXT,
                current_speed REAL,
                free_flow_speed REAL,
                speed_ratio REAL,
                congestion TEXT,
                confidence REAL,
                road_closure TEXT,
                latitude REAL,
                longitude REAL,
                observed_at TEXT,
                collection_slot TEXT,
                location_name TEXT,
                UNIQUE(segment_key, collection_slot)
            )
        """)

        columns = [
            row[1] for row in connection.execute(
                "PRAGMA table_info(traffic_history)"
            ).fetchall()
        ]

        if "location_name" not in columns:
            connection.execute(
                "ALTER TABLE traffic_history ADD COLUMN location_name TEXT"
            )


def save_traffic_history(results, collection_slot, location_name):
    saved_count = 0
    observed_at = chennai_now().isoformat(timespec="seconds")

    with sqlite3.connect(DATABASE_PATH) as connection:
        for item in results:
            coordinates = item["coordinates"]
            key = str(segment_key(coordinates))
            road_info = item.get("road_information")

            if road_info:
                road_name = road_info["name"]
                road_type = road_info["highway"]
            else:
                road_name = "Road name unavailable"
                road_type = "N/A"

            midpoint = coordinates[len(coordinates) // 2]

            cursor = connection.execute("""
                INSERT OR IGNORE INTO traffic_history (
                    segment_key, road_name, road_type,
                    current_speed, free_flow_speed, speed_ratio,
                    congestion, confidence, road_closure,
                    latitude, longitude, observed_at,
                    collection_slot, location_name
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                key,
                road_name,
                road_type,
                item["current_speed"],
                item["free_flow_speed"],
                item["ratio"],
                item["congestion"],
                item["confidence"],
                str(item["road_closure"]),
                midpoint[0],
                midpoint[1],
                observed_at,
                collection_slot,
                location_name
            ))

            saved_count += cursor.rowcount

    return saved_count


def get_history_count():
    with sqlite3.connect(DATABASE_PATH) as connection:
        result = connection.execute(
            "SELECT COUNT(*) FROM traffic_history"
        ).fetchone()

    return result[0]


def get_recent_history(limit=20):
    with sqlite3.connect(DATABASE_PATH) as connection:
        return connection.execute("""
            SELECT road_name, road_type, current_speed,
                   free_flow_speed, congestion, observed_at
            FROM traffic_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()


def get_history_dataframe():
    with sqlite3.connect(DATABASE_PATH) as connection:
        dataframe = pd.read_sql_query("""
            SELECT id, segment_key, road_name, road_type,
                   current_speed, free_flow_speed, speed_ratio,
                   congestion, confidence, latitude, longitude,
                   observed_at, location_name
            FROM traffic_history
            ORDER BY observed_at
        """, connection)

    if not dataframe.empty:
        dataframe["observed_at"] = pd.to_datetime(
            dataframe["observed_at"],
            errors="coerce",
            utc=True
        ).dt.tz_convert("Asia/Kolkata")

        dataframe = dataframe.dropna(
            subset=["observed_at"]
        ).copy()

        dataframe["recorded_date"] = dataframe["observed_at"].dt.date
        dataframe["recorded_hour"] = dataframe["observed_at"].dt.hour

    return dataframe


init_database()


# --------------------------------------------------
# LOAD CHENNAI ROAD NETWORK
# --------------------------------------------------

@st.cache_resource
def load_roads():
    os.makedirs("data", exist_ok=True)

    graph_path = "data/chennai_roads.graphml"
    zip_path = "chennai_roads.zip"

    if not os.path.exists(graph_path):
        if not os.path.exists(zip_path):
            raise FileNotFoundError(
                "chennai_roads.zip is missing from the repository."
            )

        with zipfile.ZipFile(zip_path, "r") as zip_file:
            graph_member = next(
                (
                    name for name in zip_file.namelist()
                    if os.path.basename(name) == "chennai_roads.graphml"
                ),
                None
            )

            if graph_member is None:
                raise FileNotFoundError(
                    "chennai_roads.graphml was not found inside the ZIP file."
                )

            with zip_file.open(graph_member) as source:
                with open(graph_path, "wb") as target:
                    target.write(source.read())

    return ox.load_graphml(graph_path)


@st.cache_data
def convert_roads():
    return ox.graph_to_gdfs(load_roads())


try:
    G = load_roads()
    nodes, edges = convert_roads()

    if edges.crs is None:
        edges = edges.set_crs("EPSG:4326")

except Exception as error:
    st.error(f"Unable to load Chennai road network: {error}")
    st.stop()


# --------------------------------------------------
# OSM ROAD NAME HELPERS
# --------------------------------------------------

def osm_tag_text(value):
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        values = [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
        return ", ".join(values)

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def get_road_name(road):
    for field in [
        "name",
        "name:en",
        "name:ta",
        "official_name",
        "alt_name",
        "loc_name",
        "short_name",
        "old_name",
        "ref"
    ]:
        value = osm_tag_text(road.get(field))

        if value:
            return value

    highway = osm_tag_text(road.get("highway"))

    if highway:
        if "," in highway:
            highway = highway.split(",")[0].strip()
        return f"Unnamed {highway} road"

    return "Unnamed road"


def get_road_type(road):
    highway = osm_tag_text(road.get("highway"))
    return highway if highway else "Unknown"


# --------------------------------------------------
# LOCATION SEARCH
# --------------------------------------------------

@st.cache_data(ttl=86400)
def search_location(place):
    name = place.strip()

    queries = [
        f"{name}, Chennai, Tamil Nadu, India",
        f"{name}, Chennai, India",
        f"{name}, Tamil Nadu, India",
        f"{name}, India"
    ]

    headers = {
        "User-Agent": "ChennaiSmartTrafficControl/1.0"
    }

    for query in queries:
        try:
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": query,
                    "format": "jsonv2",
                    "limit": 5,
                    "countrycodes": "in"
                },
                headers=headers,
                timeout=15
            )

            response.raise_for_status()

            for result in response.json():
                result_lat = float(result["lat"])
                result_lon = float(result["lon"])

                if (
                    12.7 <= result_lat <= 13.5
                    and 79.8 <= result_lon <= 80.5
                ):
                    return result_lat, result_lon

        except requests.RequestException:
            continue

    raise ValueError(
        "Location not found. Try another Chennai locality or road name."
    )


# --------------------------------------------------
# TOMTOM LIVE TRAFFIC
# --------------------------------------------------

@st.cache_data(ttl=60)
def get_live_traffic(lat, lon):
    try:
        api_key = st.secrets["TOMTOM_API_KEY"]

        url = (
            "https://api.tomtom.com/traffic/services/4/"
            "flowSegmentData/absolute/14/json"
        )

        response = requests.get(
            url,
            params={
                "key": api_key,
                "point": f"{lat},{lon}",
                "unit": "kmph"
            },
            timeout=20
        )

        if response.status_code != 200:
            return {
                "success": False,
                "error": (
                    f"TomTom HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )
            }

        data = response.json().get("flowSegmentData", {})

        coordinate_list = (
            data.get("coordinates", {}).get("coordinate", [])
        )

        segment_coordinates = []

        for point in coordinate_list:
            if (
                point.get("latitude") is not None
                and point.get("longitude") is not None
            ):
                segment_coordinates.append([
                    float(point["latitude"]),
                    float(point["longitude"])
                ])

        return {
            "success": True,
            "current_speed": data.get("currentSpeed"),
            "free_flow_speed": data.get("freeFlowSpeed"),
            "confidence": data.get("confidence"),
            "road_closure": data.get("roadClosure"),
            "road_class": data.get("frc"),
            "segment_coordinates": segment_coordinates
        }

    except KeyError:
        return {
            "success": False,
            "error": "TOMTOM_API_KEY is missing from secrets.toml"
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }


# --------------------------------------------------
# OPENSTREETMAP ROAD INFORMATION
# --------------------------------------------------

def get_named_roads(lat, lon, distance=5000):
    try:
        if edges is None or edges.empty:
            return None

        road_edges = edges[
            edges.geometry.notna()
            & ~edges.geometry.is_empty
        ].copy()

        road_edges = road_edges[
            road_edges.geometry.geom_type.isin([
                "LineString",
                "MultiLineString"
            ])
        ].copy()

        if road_edges.empty:
            return None

        metric_crs = road_edges.estimate_utm_crs()

        if metric_crs is None:
            return None

        roads_metric = road_edges.to_crs(metric_crs)

        center = gpd.GeoSeries(
            [Point(lon, lat)],
            crs="EPSG:4326"
        ).to_crs(metric_crs).iloc[0]

        distances = roads_metric.geometry.distance(center)

        nearby_roads = roads_metric[
            distances <= distance
        ].copy()

        if nearby_roads.empty:
            return None

        return nearby_roads.to_crs("EPSG:4326")

    except Exception as error:
        print("OSM road lookup error:", error)
        return None


def match_osm_road(segment_coordinates, named_roads):
    if not segment_coordinates or len(segment_coordinates) < 2:
        return None

    if named_roads is None or named_roads.empty:
        return None

    try:
        segment_line = LineString([
            (point[1], point[0])
            for point in segment_coordinates
        ])

        if segment_line.is_empty or segment_line.length == 0:
            return None

        metric_crs = named_roads.estimate_utm_crs()

        if metric_crs is None:
            return None

        roads_metric = named_roads.to_crs(metric_crs)

        segment_metric = gpd.GeoSeries(
            [segment_line],
            crs="EPSG:4326"
        ).to_crs(metric_crs).iloc[0]

        if segment_metric.length <= 0:
            return None

        valid_geometry = (
            roads_metric.geometry.notna()
            & ~roads_metric.geometry.is_empty
        )

        roads_metric = roads_metric[valid_geometry].copy()

        if roads_metric.empty:
            return None

        roads_metric["match_distance"] = (
            roads_metric.geometry.distance(segment_metric)
        )

        segment_buffer = segment_metric.buffer(10)

        roads_metric["coverage"] = (
            roads_metric.geometry.intersection(segment_buffer).length
            / segment_metric.length
        ).clip(0, 1)

        roads_metric = roads_metric.sort_values(
            by=["coverage", "match_distance"],
            ascending=[False, True]
        )

        best_road = roads_metric.iloc[0]

        distance = float(best_road["match_distance"])
        coverage = float(best_road["coverage"])
        segment_length = float(segment_metric.length)

        if distance <= 10 and coverage >= 0.65:
            match_status = "Strong geometric match"

        elif distance <= 20 and coverage >= 0.35:
            match_status = "Likely geometric match"

        elif distance <= 40 and coverage >= 0.15:
            match_status = "Approximate geometric match"

        elif distance <= 25 and coverage >= 0.05:
            match_status = "Nearby approximate OSM match"

        elif distance <= 60 and coverage >= 0.02:
            match_status = "Possible nearby OSM match"

        else:
            return None

        first_point = segment_coordinates[0]
        last_point = segment_coordinates[-1]

        return {
            "name": get_road_name(best_road),
            "from": (
                f"{first_point[0]:.5f}, "
                f"{first_point[1]:.5f}"
            ),
            "to": (
                f"{last_point[0]:.5f}, "
                f"{last_point[1]:.5f}"
            ),
            "highway": get_road_type(best_road),
            "length": segment_length,
            "match_distance": round(distance, 1),
            "coverage_percent": round(coverage * 100, 1),
            "match_status": match_status
        }

    except Exception as error:
        print("Road matching error:", error)
        return None


# --------------------------------------------------
# REPAIR OLD HISTORICAL ROAD NAMES
# --------------------------------------------------

def repair_history_road_names():
    try:
        if edges is None or edges.empty:
            return 0

        with sqlite3.connect(DATABASE_PATH) as connection:
            records = connection.execute("""
                SELECT id, latitude, longitude
                FROM traffic_history
                WHERE road_name IS NULL
                   OR TRIM(road_name) = ''
                   OR LOWER(TRIM(road_name)) IN (
                       'road name unavailable',
                       'unnamed road'
                   )
            """).fetchall()

        if not records:
            return 0

        road_edges = edges[
            edges.geometry.notna()
            & ~edges.geometry.is_empty
        ].copy()

        road_edges = road_edges[
            road_edges.geometry.geom_type.isin([
                "LineString",
                "MultiLineString"
            ])
        ].copy()

        if road_edges.empty:
            return 0

        metric_crs = road_edges.estimate_utm_crs()

        if metric_crs is None:
            return 0

        roads_metric = road_edges.to_crs(metric_crs)
        spatial_index = roads_metric.sindex

        repaired_count = 0

        with sqlite3.connect(DATABASE_PATH) as connection:
            for record_id, latitude, longitude in records:
                if latitude is None or longitude is None:
                    continue

                try:
                    latitude = float(latitude)
                    longitude = float(longitude)

                    if not (
                        12.7 <= latitude <= 13.5
                        and 79.8 <= longitude <= 80.5
                    ):
                        continue

                    point = gpd.GeoSeries(
                        [Point(longitude, latitude)],
                        crs="EPSG:4326"
                    ).to_crs(metric_crs).iloc[0]

                    search_area = point.buffer(40)

                    candidate_positions = spatial_index.query(
                        search_area,
                        predicate="intersects"
                    )

                    if len(candidate_positions) == 0:
                        continue

                    candidates = roads_metric.iloc[
                        candidate_positions
                    ].copy()

                    candidates["distance"] = (
                        candidates.geometry.distance(point)
                    )

                    candidates = candidates[
                        candidates["distance"] <= 40
                    ].copy()

                    if candidates.empty:
                        continue

                    candidates["matched_name"] = candidates.apply(
                        get_road_name,
                        axis=1
                    )

                    candidates = candidates[
                        ~candidates["matched_name"].str.startswith(
                            "Unnamed",
                            na=False
                        )
                    ].copy()

                    if candidates.empty:
                        continue

                    candidates = candidates.sort_values(
                        "distance",
                        ascending=True
                    )

                    best_road = candidates.iloc[0]

                    road_name = str(
                        best_road["matched_name"]
                    ).strip()

                    road_type = get_road_type(best_road)

                    if not road_name:
                        continue

                    possible_name = f"Possible match: {road_name}"

                    connection.execute("""
                        UPDATE traffic_history
                        SET road_name = ?,
                            road_type = ?
                        WHERE id = ?
                    """, (
                        possible_name,
                        road_type,
                        record_id
                    ))

                    repaired_count += 1

                except Exception as record_error:
                    print(
                        f"Historical road repair error for "
                        f"record {record_id}: {record_error}"
                    )
                    continue

        return repaired_count

    except Exception as error:
        print("Historical road repair error:", error)
        return 0


repaired_history_count = repair_history_road_names()

if repaired_history_count > 0:
    print(
        f"Repaired {repaired_history_count} historical road names."
    )


# --------------------------------------------------
# TRAFFIC CLASSIFICATION
# --------------------------------------------------

def classify_traffic(current_speed, free_flow_speed):
    if current_speed is None or free_flow_speed is None:
        return "Unavailable", "#94a3b8", "gray", None

    if free_flow_speed <= 0:
        return "Unavailable", "#94a3b8", "gray", None

    ratio = current_speed / free_flow_speed

    if ratio <= 0.5:
        return "Heavy", "#ef4444", "red", ratio

    elif ratio <= 0.8:
        return "Moderate", "#f59e0b", "orange", ratio

    return "Low", "#22c55e", "green", ratio


def segment_key(coordinates):
    if not coordinates:
        return None

    rounded = sorted(
        (round(point[0], 4), round(point[1], 4))
        for point in coordinates
    )

    return tuple(rounded)


# --------------------------------------------------
# NEARBY TRAFFIC COLLECTION
# --------------------------------------------------

def get_nearby_road_points(
    center_lat,
    center_lon,
    road_edges,
    radius=5000,
    max_points=24
):
    try:
        valid_edges = road_edges[
            road_edges.geometry.notna()
            & ~road_edges.geometry.is_empty
        ].copy()

        valid_edges = valid_edges[
            valid_edges.geometry.geom_type.isin([
                "LineString",
                "MultiLineString"
            ])
        ].copy()

        if valid_edges.empty:
            return []

        metric_crs = valid_edges.estimate_utm_crs()

        if metric_crs is None:
            return []

        projected_edges = valid_edges.to_crs(metric_crs)

        center_point = gpd.GeoSeries(
            [Point(center_lon, center_lat)],
            crs="EPSG:4326"
        ).to_crs(metric_crs).iloc[0]

        road_points = projected_edges.geometry.representative_point()

        point_frame = gpd.GeoDataFrame(
            geometry=road_points,
            crs=metric_crs
        )

        point_frame["distance"] = (
            point_frame.geometry.distance(center_point)
        )

        point_frame = point_frame[
            point_frame["distance"] <= radius
        ].copy()

        if point_frame.empty:
            return []

        if "highway" in valid_edges.columns:
            highway_values = valid_edges["highway"].reindex(
                point_frame.index
            )
        else:
            highway_values = pd.Series(
                "other",
                index=point_frame.index
            )

        def classify_road_type(value):
            if isinstance(value, (list, tuple, set)):
                types = {str(item).lower() for item in value}
            else:
                types = {str(value).lower()}

            major = {
                "motorway", "motorway_link", "trunk", "trunk_link",
                "primary", "primary_link"
            }

            connecting = {
                "secondary", "secondary_link",
                "tertiary", "tertiary_link"
            }

            local = {
                "residential", "living_street", "service",
                "unclassified", "road", "track"
            }

            if types.intersection(local):
                return "local"

            if types.intersection(connecting):
                return "connecting"

            if types.intersection(major):
                return "major"

            return "other"

        point_frame["road_category"] = highway_values.apply(
            classify_road_type
        )

        point_frame["coordinate_key"] = (
            (point_frame.geometry.x / 10).round().astype(int).astype(str)
            + "_"
            + (point_frame.geometry.y / 10).round().astype(int).astype(str)
        )

        point_frame = point_frame.drop_duplicates(
            subset=["coordinate_key"]
        )

        cell_size = max(float(radius) / 5.0, 500.0)

        point_frame["grid_cell"] = (
            np.floor(
                (point_frame.geometry.x - (center_point.x - radius))
                / cell_size
            ).astype(int).astype(str)
            + "_"
            + np.floor(
                (point_frame.geometry.y - (center_point.y - radius))
                / cell_size
            ).astype(int).astype(str)
        )

        def spread_select(frame, limit, group_column="grid_cell"):
            if frame.empty or limit <= 0:
                return []

            groups = [
                group.sort_values("distance")
                for _, group in frame.groupby(group_column, sort=False)
            ]

            groups.sort(
                key=lambda group: float(group["distance"].min())
            )

            chosen = []

            while groups and len(chosen) < limit:
                next_groups = []

                for group in groups:
                    if len(chosen) >= limit:
                        next_groups.append(group)
                        continue

                    if group.empty:
                        continue

                    chosen.append(group.index[0])
                    remainder = group.iloc[1:]

                    if not remainder.empty:
                        next_groups.append(remainder)

                groups = next_groups

            return chosen

        quotas = {
            "local": int(max_points * 0.50),
            "connecting": int(max_points * 0.30),
            "major": int(max_points * 0.15)
        }

        quotas["other"] = max_points - sum(quotas.values())

        selected_indices = []

        for category in ["local", "connecting", "major", "other"]:
            category_points = point_frame[
                point_frame["road_category"] == category
            ].copy()

            selected_indices.extend(
                spread_select(category_points, quotas[category])
            )

        selected_indices = list(dict.fromkeys(selected_indices))

        if len(selected_indices) < max_points:
            remaining = point_frame.drop(
                index=selected_indices,
                errors="ignore"
            ).copy()

            if not remaining.empty:
                remaining["selection_group"] = (
                    remaining["road_category"].astype(str)
                    + "_"
                    + remaining["grid_cell"].astype(str)
                )

                selected_indices.extend(
                    spread_select(
                        remaining,
                        max_points - len(selected_indices),
                        "selection_group"
                    )
                )

        selected_indices = selected_indices[:max_points]

        selected_points = point_frame.loc[
            selected_indices
        ].sort_values("distance")

        selected_points = selected_points.to_crs("EPSG:4326")

        return [
            (float(geometry.y), float(geometry.x))
            for geometry in selected_points.geometry
        ]

    except Exception as error:
        print("Nearby road selection error:", error)
        return []


def load_nearby_traffic(center_lat, center_lon, road_edges):
    candidate_points = get_nearby_road_points(
        center_lat,
        center_lon,
        road_edges
    )

    results = []
    seen_segments = set()

    named_roads = get_named_roads(
        center_lat,
        center_lon,
        5000
    )

    checked_count = 0
    failed_count = 0

    for point_lat, point_lon in candidate_points:
        checked_count += 1

        traffic_data = get_live_traffic(
            point_lat,
            point_lon
        )

        if not traffic_data["success"]:
            failed_count += 1
            continue

        coordinates = traffic_data["segment_coordinates"]

        if len(coordinates) < 2:
            failed_count += 1
            continue

        key = segment_key(coordinates)

        if key in seen_segments:
            continue

        seen_segments.add(key)

        current = traffic_data["current_speed"]
        free_flow = traffic_data["free_flow_speed"]

        congestion, color, marker, ratio = classify_traffic(
            current,
            free_flow
        )

        road_info = match_osm_road(
            coordinates,
            named_roads
        )

        results.append({
            "coordinates": coordinates,
            "current_speed": current,
            "free_flow_speed": free_flow,
            "confidence": traffic_data["confidence"],
            "road_closure": traffic_data["road_closure"],
            "road_class": traffic_data["road_class"],
            "congestion": congestion,
            "color": color,
            "marker": marker,
            "ratio": ratio,
            "road_information": road_info
        })

    return results, checked_count, failed_count


# --------------------------------------------------
# MACHINE LEARNING FUNCTIONS
# --------------------------------------------------

ML_FEATURES = [
    "current_speed",
    "free_flow_speed",
    "speed_ratio",
    "recorded_hour",
    "weekday",
    "month",
    "congestion",
    "road_type",
    "location_name"
]


def prepare_ml_dataset(dataframe):
    if dataframe.empty:
        return pd.DataFrame(), pd.DataFrame()

    data = dataframe.copy()

    data = data.sort_values(
        ["segment_key", "observed_at"]
    )

    data["next_congestion"] = (
        data.groupby("segment_key")["congestion"].shift(-1)
    )

    data["next_observed_at"] = (
        data.groupby("segment_key")["observed_at"].shift(-1)
    )

    data["time_gap_minutes"] = (
        data["next_observed_at"] - data["observed_at"]
    ).dt.total_seconds() / 60

    data = data[
        data["time_gap_minutes"].between(1, 15)
    ].copy()

    data["weekday"] = data["observed_at"].dt.dayofweek
    data["month"] = data["observed_at"].dt.month

    data = data[
        data["next_congestion"].isin(
            ["Heavy", "Moderate", "Low"]
        )
    ].copy()

    data = data.dropna(
        subset=[
            "current_speed",
            "free_flow_speed",
            "speed_ratio",
            "next_congestion"
        ]
    )

    return data, dataframe.copy()


def prepare_ml_features(data):
    features = data[ML_FEATURES].copy()

    for column in [
        "current_speed",
        "free_flow_speed",
        "speed_ratio",
        "recorded_hour",
        "weekday",
        "month"
    ]:
        features[column] = pd.to_numeric(
            features[column],
            errors="coerce"
        )

    features["road_type"] = (
        features["road_type"].fillna("Unknown").astype(str)
    )

    features["location_name"] = (
        features["location_name"].fillna("Unknown").astype(str)
    )

    features["congestion"] = (
        features["congestion"].fillna("Unknown").astype(str)
    )

    return features


def build_live_ml_inputs(
    main_traffic,
    main_coordinates,
    main_road_information,
    nearby_traffic,
    location_name
):
    live_rows = []
    current_time = chennai_now()

    def add_live_row(
        current_speed,
        free_flow_speed,
        coordinates,
        road_information,
        road_label
    ):
        if current_speed is None or free_flow_speed is None:
            return

        if free_flow_speed <= 0:
            return

        congestion, _, _, ratio = classify_traffic(
            current_speed,
            free_flow_speed
        )

        if congestion not in ["Heavy", "Moderate", "Low"]:
            return

        key = (
            str(segment_key(coordinates))
            if coordinates else road_label
        )

        if road_information:
            road_name = road_information["name"]
            road_type = road_information["highway"]
        else:
            road_name = road_label
            road_type = "Unknown"

        live_rows.append({
            "segment_key": key,
            "road_name": road_name,
            "road_type": road_type,
            "current_speed": float(current_speed),
            "free_flow_speed": float(free_flow_speed),
            "speed_ratio": float(ratio),
            "congestion": congestion,
            "recorded_hour": current_time.hour,
            "weekday": current_time.weekday(),
            "month": current_time.month,
            "location_name": location_name,
            "observed_at": current_time
        })

    if main_traffic and main_traffic.get("success"):
        add_live_row(
            main_traffic.get("current_speed"),
            main_traffic.get("free_flow_speed"),
            main_coordinates,
            main_road_information,
            "Selected Location Live Traffic"
        )

    for index, item in enumerate(nearby_traffic, start=1):
        add_live_row(
            item.get("current_speed"),
            item.get("free_flow_speed"),
            item.get("coordinates"),
            item.get("road_information"),
            f"Nearby Live Road {index}"
        )

    if not live_rows:
        return pd.DataFrame()

    live_data = pd.DataFrame(live_rows)

    live_data = live_data.drop_duplicates(
        subset=["segment_key"]
    )

    return live_data


# --------------------------------------------------
# ROUTE FUNCTIONS
# --------------------------------------------------

def get_route_coordinates(graph, route, weight):
    if route is None or len(route) < 2:
        raise ValueError("A valid route could not be generated.")

    route_edges = ox.routing.route_to_gdf(
        graph,
        route,
        weight=weight
    )

    coordinates = []

    for geometry in route_edges.geometry:
        if geometry is None:
            continue

        if geometry.geom_type == "LineString":
            coordinates.extend([
                [lat, lon]
                for lon, lat in geometry.coords
            ])

        elif geometry.geom_type == "MultiLineString":
            for line in geometry.geoms:
                coordinates.extend([
                    [lat, lon]
                    for lon, lat in line.coords
                ])

    if not coordinates:
        raise ValueError("Route geometry is unavailable.")

    return coordinates, float(route_edges["length"].sum())


def calculate_smart_routes(
    start_lat,
    start_lon,
    end_lat,
    end_lon
):
    graph = G.copy()

    for u, v, key, data in graph.edges(keys=True, data=True):
        data["traffic_weight"] = float(
            data.get("length", 1)
        )

    history = get_history_dataframe()
    matched_segments = 0

    if not history.empty:
        current_time = chennai_now()

        recent = history[
            (
                history["observed_at"]
                >= current_time - timedelta(minutes=30)
            )
            & (
                history["congestion"].isin(
                    ["Heavy", "Moderate", "Low"]
                )
            )
        ].copy()

        recent = (
            recent.sort_values("observed_at")
            .groupby("segment_key", as_index=False)
            .tail(1)
        )

        for _, record in recent.iterrows():
            try:
                if (
                    pd.isna(record["latitude"])
                    or pd.isna(record["longitude"])
                ):
                    continue

                edge = ox.distance.nearest_edges(
                    graph,
                    X=float(record["longitude"]),
                    Y=float(record["latitude"])
                )

                u, v, key = edge
                edge_data = graph[u][v][key]

                multiplier = {
                    "Heavy": 4.0,
                    "Moderate": 2.0,
                    "Low": 1.0
                }.get(record["congestion"], 1.0)

                edge_data["traffic_weight"] = (
                    float(edge_data.get("length", 1))
                    * multiplier
                )

                if graph.has_edge(v, u):
                    for reverse_key in graph[v][u]:
                        reverse_data = graph[v][u][reverse_key]

                        reverse_data["traffic_weight"] = (
                            float(reverse_data.get("length", 1))
                            * multiplier
                        )

                matched_segments += 1

            except Exception:
                continue

    origin_node = ox.distance.nearest_nodes(
        graph,
        X=start_lon,
        Y=start_lat
    )

    destination_node = ox.distance.nearest_nodes(
        graph,
        X=end_lon,
        Y=end_lat
    )

    shortest_route = ox.shortest_path(
        graph,
        origin_node,
        destination_node,
        weight="length"
    )

    smart_route = ox.shortest_path(
        graph,
        origin_node,
        destination_node,
        weight="traffic_weight"
    )

    if shortest_route is None or smart_route is None:
        raise ValueError(
            "No connected road route was found between these locations."
        )

    shortest_coordinates, shortest_distance = get_route_coordinates(
        graph,
        shortest_route,
        "length"
    )

    smart_coordinates, smart_distance = get_route_coordinates(
        graph,
        smart_route,
        "traffic_weight"
    )

    return {
        "shortest_coordinates": shortest_coordinates,
        "smart_coordinates": smart_coordinates,
        "shortest_distance": shortest_distance / 1000,
        "smart_distance": smart_distance / 1000,
        "matched_segments": matched_segments
    }


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "map_location": (13.0827, 80.2707),
    "location_name": "Chennai",
    "nearby_traffic_results": [],
    "nearby_checked_count": 0,
    "nearby_failed_count": 0,
    "nearby_loaded_location": None,
    "last_auto_collection": None,
    "last_saved_count": 0,
    "route_plan": None,
    "map_view_center": None,
    "map_view_zoom": None,
    "route_fit_pending": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR LOCATION SEARCH
# --------------------------------------------------

st.sidebar.title("📍 Location Search")

location = st.sidebar.text_input(
    "Search Chennai location",
    placeholder="Red Hills, Anna Salai, T Nagar..."
)

if st.sidebar.button(
    "🔍 Search Location",
    use_container_width=True
):
    if location.strip():
        try:
            with st.spinner("Searching Chennai location..."):
                new_lat, new_lon = search_location(location)

            st.session_state.map_location = (new_lat, new_lon)
            st.session_state.location_name = location.strip()

            st.session_state.nearby_traffic_results = []
            st.session_state.nearby_checked_count = 0
            st.session_state.nearby_failed_count = 0
            st.session_state.nearby_loaded_location = None

            st.session_state.route_plan = None
            st.session_state.map_view_center = [new_lat, new_lon]
            st.session_state.map_view_zoom = 14
            st.session_state.route_fit_pending = False

            st.sidebar.success(
                f"Location found: {location}"
            )

        except Exception as error:
            st.sidebar.error(str(error))


st.sidebar.divider()
st.sidebar.title("⏱️ Traffic Analysis")

ist_now = chennai_now()
today = ist_now.date()

selected_date = st.sidebar.date_input(
    "Select Date",
    value=today
)

selected_time = st.sidebar.selectbox(
    "Select Time (Chennai IST)",
    [f"{hour:02d}:00" for hour in range(24)],
    index=ist_now.hour
)

selected_day = st.sidebar.selectbox(
    "Select Day",
    [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ],
    index=selected_date.weekday()
)

selected_month = st.sidebar.selectbox(
    "Select Month",
    [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December"
    ],
    index=selected_date.month - 1
)

selected_year = st.sidebar.selectbox(
    "Select Year",
    list(range(2024, 2031)),
    index=2026 - 2024
)


st.sidebar.divider()
st.sidebar.title("🚦 TomTom Live Traffic")

if st.sidebar.button(
    "🔄 Refresh Live Traffic",
    use_container_width=True
):
    get_live_traffic.clear()

    st.session_state.nearby_traffic_results = []
    st.session_state.nearby_loaded_location = None


# --------------------------------------------------
# MAIN LOCATION LIVE TRAFFIC
# --------------------------------------------------

lat, lon = st.session_state.map_location

traffic = get_live_traffic(lat, lon)

congestion = "Unavailable"
traffic_color = "#94a3b8"
marker_color = "gray"
speed_ratio = None

current_speed = None
free_flow_speed = None
segment_coordinates = []
road_information = None

if traffic["success"]:
    current_speed = traffic["current_speed"]
    free_flow_speed = traffic["free_flow_speed"]
    segment_coordinates = traffic["segment_coordinates"]

    congestion, traffic_color, marker_color, speed_ratio = (
        classify_traffic(current_speed, free_flow_speed)
    )

    if len(segment_coordinates) >= 2:
        named_roads = get_named_roads(lat, lon, 5000)

        road_information = match_osm_road(
            segment_coordinates,
            named_roads
        )


# --------------------------------------------------
# AUTOMATIC TRAFFIC COLLECTION
# --------------------------------------------------

now = chennai_now()
last_collection = st.session_state.last_auto_collection

should_collect = (
    last_collection is None
    or now - last_collection >= timedelta(minutes=5)
)

if should_collect:
    with st.spinner("Automatically collecting live traffic..."):
        auto_results, auto_checked, auto_failed = load_nearby_traffic(
            lat,
            lon,
            edges
        )

        collection_slot = now.replace(
            minute=(now.minute // 5) * 5,
            second=0,
            microsecond=0
        ).isoformat(timespec="minutes")

        saved_count = save_traffic_history(
            auto_results,
            collection_slot,
            st.session_state.location_name
        )

        st.session_state.last_auto_collection = now
        st.session_state.last_saved_count = saved_count

        st.session_state.nearby_traffic_results = auto_results
        st.session_state.nearby_checked_count = auto_checked
        st.session_state.nearby_failed_count = auto_failed

        st.session_state.nearby_loaded_location = (
            round(lat, 5),
            round(lon, 5)
        )


# --------------------------------------------------
# MULTIPLE NEARBY LIVE ROADS
# --------------------------------------------------

st.markdown("### 🚦 Multiple Nearby Live Roads")

st.write(
    "Check up to 24 geographically distributed road points within "
    "approximately 5 km of the selected location. Residential, service "
    "and internal streets receive priority, alongside connecting and "
    "major roads. Live traffic is shown only where TomTom returns data."
)

if st.button(
    "🛣️ Load Nearby Live Roads",
    type="primary",
    use_container_width=True
):
    with st.spinner("Checking nearby roads with TomTom..."):
        results, checked, failed = load_nearby_traffic(
            lat,
            lon,
            edges
        )

        st.session_state.nearby_traffic_results = results
        st.session_state.nearby_checked_count = checked
        st.session_state.nearby_failed_count = failed

        st.session_state.nearby_loaded_location = (
            round(lat, 5),
            round(lon, 5)
        )

        manual_now = chennai_now()

        manual_slot = manual_now.replace(
            minute=(manual_now.minute // 5) * 5,
            second=0,
            microsecond=0
        ).isoformat(timespec="minutes")

        st.session_state.last_manual_saved_count = (
            save_traffic_history(
                results,
                manual_slot,
                st.session_state.location_name
            )
        )


nearby_results = st.session_state.nearby_traffic_results

if st.session_state.nearby_loaded_location == (
    round(lat, 5),
    round(lon, 5)
):
    st.success(
        f"Nearby checks completed. "
        f"Checked: {st.session_state.nearby_checked_count} | "
        f"Unique traffic segments: {len(nearby_results)} | "
        f"Unavailable checks: {st.session_state.nearby_failed_count}"
    )

    if not nearby_results:
        st.warning(
            "No additional TomTom traffic segments were returned."
        )

else:
    st.info(
        "Click 'Load Nearby Live Roads' to check multiple nearby roads."
    )


# --------------------------------------------------
# TRAFFIC HISTORY COLLECTION STATUS
# --------------------------------------------------

st.markdown("### 🗄️ Automatic Traffic History Collection")

history_count = get_history_count()

history_col1, history_col2, history_col3 = st.columns(3)

history_col1.metric("Historical Records", f"{history_count:,}")
history_col2.metric(
    "Last Collection Saved",
    st.session_state.last_saved_count
)
history_col3.metric("Collection Interval", "5 Minutes")

if st.session_state.last_auto_collection:
    st.success("Automatic traffic collection is active.")

    st.caption(
        "Last automatic collection: "
        + st.session_state.last_auto_collection.strftime(
            "%d-%m-%Y %I:%M:%S %p"
        )
        + " IST"
    )

else:
    st.info("Waiting for the first automatic collection.")


# --------------------------------------------------
# TRAFFIC OVERVIEW
# --------------------------------------------------

st.markdown("### 📊 Traffic Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Road Points", f"{len(G.nodes):,}")
col2.metric("Road Connections", f"{len(G.edges):,}")

if traffic["success"]:
    col3.metric(
        "Current Speed",
        f"{current_speed} km/h"
        if current_speed is not None else "N/A"
    )

    col4.metric(
        "Free-flow Speed",
        f"{free_flow_speed} km/h"
        if free_flow_speed is not None else "N/A"
    )

else:
    col3.metric("Current Speed", "Unavailable")
    col4.metric("Free-flow Speed", "Unavailable")


st.info(
    f"Location: {st.session_state.location_name} | "
    f"Day: {selected_day} | "
    f"Date: {selected_date.strftime('%d %B %Y')} | "
    f"Time: {selected_time} IST | "
    f"Month: {selected_month} | "
    f"Year: {selected_year}"
)


# --------------------------------------------------
# MAIN LOCATION TRAFFIC DETAILS
# --------------------------------------------------

st.markdown("### 🚦 Main Location Traffic")

if traffic["success"]:
    if speed_ratio is not None:
        st.markdown(
            f"<h3 style='color:{traffic_color}'>"
            f"{congestion} Traffic</h3>",
            unsafe_allow_html=True
        )

        st.write(
            f"Speed ratio: {speed_ratio * 100:.1f}% "
            "of free-flow speed"
        )

    else:
        st.warning("Insufficient speed data for classification.")

    detail1, detail2, detail3 = st.columns(3)

    detail1.metric(
        "Confidence",
        str(traffic["confidence"])
        if traffic["confidence"] is not None else "N/A"
    )

    detail2.metric(
        "Road Closure",
        str(traffic["road_closure"])
        if traffic["road_closure"] is not None else "N/A"
    )

    detail3.metric(
        "Road Class",
        str(traffic["road_class"])
        if traffic["road_class"] is not None else "N/A"
    )

    if road_information:
        st.markdown("#### 🛣️ Matched Road Information")

        road_col1, road_col2 = st.columns(2)

        if road_information["match_status"] == "Strong geometric match":
            displayed_main_road_name = road_information["name"]
        else:
            displayed_main_road_name = (
                f"Possible: {road_information['name']}"
            )

        road_col1.metric("Road Name", displayed_main_road_name)
        road_col2.metric("Road Type", road_information["highway"])

        st.write(f"**From:** {road_information['from']}")
        st.write(f"**To:** {road_information['to']}")

        st.caption(
            f"Matching status: {road_information['match_status']} | "
            f"Distance: {road_information['match_distance']} metres"
        )

        st.caption(
            f"TomTom segment coverage by matched OSM road: "
            f"{road_information['coverage_percent']}%"
        )

        if road_information["match_status"] != "Strong geometric match":
            st.warning(
                "Possible road name from OpenStreetMap. This is an "
                "approximate geographic match and is not confirmed by TomTom."
            )
        else:
            st.caption(
                "Road name candidate comes from OpenStreetMap; "
                "TomTom does not independently confirm the name."
            )

    else:
        st.warning(
            "No OSM road was found close enough to the TomTom segment. "
            "Check whether the selected road exists in the loaded "
            "Chennai road network."
        )

else:
    st.warning(f"Live traffic unavailable: {traffic['error']}")


# --------------------------------------------------
# NEARBY LIVE ROAD DETAILS
# --------------------------------------------------

st.markdown("### 🛣️ Nearby Live Road Details")

if nearby_results:
    for index, item in enumerate(nearby_results, start=1):
        road_info = item["road_information"]

        if road_info:
            if road_info["match_status"] == "Strong geometric match":
                display_road_name = road_info["name"]
            else:
                display_road_name = f"Possible: {road_info['name']}"

            road_type = road_info["highway"]
            match_status = road_info["match_status"]

        else:
            display_road_name = "Road name unavailable"
            road_type = "N/A"
            match_status = "Not matched"

        with st.expander(
            f"{index}. {display_road_name} — {item['congestion']} Traffic"
        ):
            a, b, c = st.columns(3)

            a.metric(
                "Current Speed",
                f"{item['current_speed']} km/h"
                if item["current_speed"] is not None else "N/A"
            )

            b.metric(
                "Free-flow Speed",
                f"{item['free_flow_speed']} km/h"
                if item["free_flow_speed"] is not None else "N/A"
            )

            c.metric("Traffic Level", item["congestion"])

            st.write(f"**Road Type:** {road_type}")
            st.write(f"**Matching Status:** {match_status}")

            if road_info:
                st.write(f"**From:** {road_info['from']}")
                st.write(f"**To:** {road_info['to']}")
                st.write(
                    f"**Distance from matched road:** "
                    f"{road_info['match_distance']} metres"
                )
                st.write(
                    f"**TomTom segment coverage:** "
                    f"{road_info['coverage_percent']}%"
                )

            st.write(f"**Confidence:** {item['confidence']}")
            st.write(f"**Road Closure:** {item['road_closure']}")

else:
    st.caption(
        "Nearby road details appear after loading nearby live roads."
    )


# --------------------------------------------------
# RECENT HISTORICAL RECORDS
# --------------------------------------------------

st.markdown("### 📈 Recent Historical Traffic Records")

recent_records = get_recent_history(20)

if recent_records:
    history_data = []

    for record in recent_records:
        history_data.append({
            "Road Name": record[0],
            "Road Type": record[1],
            "Current Speed": record[2],
            "Free-flow Speed": record[3],
            "Traffic": record[4],
            "Recorded At": record[5]
        })

    st.dataframe(
        history_data,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Historical records will appear after traffic collection.")


# --------------------------------------------------
# HISTORICAL TRAFFIC ANALYSIS
# --------------------------------------------------

st.divider()
st.title("📊 Historical Traffic Analysis")

st.write(
    "Analyze previously collected TomTom traffic observations "
    "using the local SQLite database."
)

history_df = get_history_dataframe()

if history_df.empty:
    st.warning(
        "There are no historical records available yet. "
        "Keep the application running to collect more traffic data."
    )

else:
    st.markdown("### 🔎 Historical Data Filters")

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    available_locations = sorted(
        history_df["location_name"].dropna().unique().tolist()
    )

    selected_history_location = filter_col1.selectbox(
        "Select Location",
        ["All"] + available_locations
    )

    available_roads = sorted(
        history_df["road_name"].dropna().unique().tolist()
    )

    selected_road = filter_col2.selectbox(
        "Select Road",
        ["All Roads"] + available_roads
    )

    available_congestion = [
        "All Traffic Levels", "Heavy", "Moderate", "Low"
    ]

    selected_congestion = filter_col3.selectbox(
        "Select Traffic Level",
        available_congestion
    )

    min_date = history_df["recorded_date"].min()
    max_date = history_df["recorded_date"].max()

    date_col1, date_col2 = st.columns(2)

    start_date = date_col1.date_input(
        "Historical Start Date",
        value=min_date,
        min_value=min_date,
        max_value=max_date
    )

    end_date = date_col2.date_input(
        "Historical End Date",
        value=max_date,
        min_value=min_date,
        max_value=max_date
    )

    if start_date > end_date:
        st.error("Start date cannot be after end date.")
        filtered_history = history_df.iloc[0:0].copy()

    else:
        filtered_history = history_df[
            (history_df["recorded_date"] >= start_date)
            & (history_df["recorded_date"] <= end_date)
        ].copy()

        if selected_history_location != "All":
            filtered_history = filtered_history[
                filtered_history["location_name"]
                == selected_history_location
            ]

        if selected_road != "All Roads":
            filtered_history = filtered_history[
                filtered_history["road_name"] == selected_road
            ]

        if selected_congestion != "All Traffic Levels":
            filtered_history = filtered_history[
                filtered_history["congestion"] == selected_congestion
            ]

    st.divider()

    if filtered_history.empty:
        st.warning(
            "No historical records match the selected filters. "
            "Try a different date, road or traffic level."
        )

    else:
        st.markdown("### 📌 Historical Summary")

        avg_speed = filtered_history["current_speed"].mean()

        heavy_count = (
            filtered_history["congestion"] == "Heavy"
        ).sum()

        moderate_count = (
            filtered_history["congestion"] == "Moderate"
        ).sum()

        low_count = (
            filtered_history["congestion"] == "Low"
        ).sum()

        summary1, summary2, summary3, summary4 = st.columns(4)

        summary1.metric(
            "Filtered Records",
            f"{len(filtered_history):,}"
        )

        summary2.metric(
            "Average Speed",
            f"{avg_speed:.1f} km/h"
            if pd.notna(avg_speed) else "N/A"
        )

        summary3.metric("Heavy Observations", int(heavy_count))
        summary4.metric("Low Observations", int(low_count))

        st.write(
            f"**Moderate traffic observations:** {moderate_count}"
        )

        st.markdown("### 1️⃣ Road-wise Historical Speed Analysis")

        road_speed_data = filtered_history[
            ["observed_at", "road_name", "current_speed"]
        ].dropna()

        if not road_speed_data.empty:
            if selected_road == "All Roads":
                road_speed_chart = road_speed_data.pivot_table(
                    index="observed_at",
                    columns="road_name",
                    values="current_speed",
                    aggfunc="mean"
                )

                if not road_speed_chart.empty:
                    st.line_chart(
                        road_speed_chart,
                        x_label="Recorded Time",
                        y_label="Speed (km/h)"
                    )

            else:
                road_speed_chart = (
                    road_speed_data
                    .groupby("observed_at")["current_speed"]
                    .mean()
                    .to_frame()
                )

                st.line_chart(
                    road_speed_chart,
                    x_label="Recorded Time",
                    y_label="Speed (km/h)"
                )

        else:
            st.info("No speed data available for this selection.")

        st.markdown("### 2️⃣ Congestion Trends")

        congestion_counts = (
            filtered_history["congestion"]
            .value_counts()
            .reindex(["Heavy", "Moderate", "Low"], fill_value=0)
        )

        st.bar_chart(
            congestion_counts,
            x_label="Traffic Level",
            y_label="Number of Observations"
        )

        st.markdown("### 3️⃣ Hour-wise Traffic Analysis")

        hourly_data = (
            filtered_history
            .dropna(subset=["current_speed"])
            .groupby("recorded_hour")
            .agg(
                Average_Speed=("current_speed", "mean"),
                Observations=("current_speed", "count")
            )
        )

        if not hourly_data.empty:
            hourly_data.index = [
                f"{int(hour):02d}:00"
                for hour in hourly_data.index
            ]

            st.line_chart(
                hourly_data[["Average_Speed"]],
                x_label="Hour",
                y_label="Average Speed (km/h)"
            )

            st.dataframe(
                hourly_data,
                use_container_width=True
            )

        else:
            st.info("Hourly speed information is not available.")

        st.markdown("### 4️⃣ Date-wise Traffic Comparison")

        daily_data = (
            filtered_history
            .groupby("recorded_date")
            .agg(
                Average_Speed=("current_speed", "mean"),
                Average_Free_Flow=("free_flow_speed", "mean"),
                Total_Observations=("id", "count")
            )
        )

        if not daily_data.empty:
            st.line_chart(
                daily_data[
                    ["Average_Speed", "Average_Free_Flow"]
                ],
                x_label="Date",
                y_label="Speed (km/h)"
            )

            st.dataframe(
                daily_data,
                use_container_width=True
            )

        else:
            st.info("Date-wise comparison is not available.")

        st.markdown("### 5️⃣ Daily Congestion Comparison")

        daily_congestion = (
            filtered_history
            .groupby(["recorded_date", "congestion"])
            .size()
            .unstack(fill_value=0)
            .reindex(
                columns=["Heavy", "Moderate", "Low"],
                fill_value=0
            )
        )

        if not daily_congestion.empty:
            st.bar_chart(
                daily_congestion,
                x_label="Date",
                y_label="Observations"
            )

        st.markdown("### 📋 Filtered Historical Records")

        display_columns = [
            "road_name",
            "road_type",
            "current_speed",
            "free_flow_speed",
            "congestion",
            "location_name",
            "observed_at"
        ]

        st.dataframe(
            filtered_history[display_columns].sort_values(
                "observed_at",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# MACHINE LEARNING TRAFFIC PREDICTION
# --------------------------------------------------

st.divider()
st.title("🤖 Machine Learning Traffic Prediction")

st.write(
    "The Random Forest model learns from historical consecutive "
    "observations of the same road segment. It then uses current live "
    "TomTom traffic data as input to predict the next traffic level."
)

ml_history = get_history_dataframe()

if ml_history.empty:
    st.warning(
        "Historical records are required before the ML model can train."
    )

else:
    ml_dataset, all_history = prepare_ml_dataset(ml_history)

    ml_col1, ml_col2, ml_col3 = st.columns(3)

    ml_col1.metric(
        "Total Historical Records",
        f"{len(ml_history):,}"
    )

    ml_col2.metric(
        "Usable Next-Observation Samples",
        f"{len(ml_dataset):,}"
    )

    ml_col3.metric("Model", "Random Forest")

    st.caption(
        "Historical training samples are created by matching consecutive "
        "records for the same road segment, with a time gap of 1–15 minutes. "
        "Live TomTom data is used separately for current prediction inputs."
    )

    if len(ml_dataset) < 30:
        st.warning(
            f"The model currently has {len(ml_dataset)} usable training "
            "samples. At least 30 are required to begin training. "
            "Live traffic is available, but a trained Random Forest model "
            "cannot make a valid ML prediction until enough historical "
            "labelled samples have been collected."
        )

    else:
        ml_dataset = ml_dataset.sort_values(
            "observed_at"
        ).reset_index(drop=True)

        X = prepare_ml_features(ml_dataset)
        y = ml_dataset["next_congestion"]

        X = pd.get_dummies(X)

        split_index = int(len(X) * 0.80)

        X_train = X.iloc[:split_index]
        X_test = X.iloc[split_index:]

        y_train = y.iloc[:split_index]
        y_test = y.iloc[split_index:]

        if (
            len(X_train) == 0
            or len(X_test) == 0
            or y_train.nunique() < 2
        ):
            st.warning(
                "The available historical data does not yet contain "
                "enough traffic-level variation for reliable training. "
                "Collect more records and try again."
            )

        else:
            with st.spinner("Training Random Forest model..."):
                evaluation_model = RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=2
                )

                evaluation_model.fit(
                    X_train,
                    y_train
                )

                test_predictions = evaluation_model.predict(X_test)

                model_accuracy = accuracy_score(
                    y_test,
                    test_predictions
                )

                final_model = RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=2
                )

                final_model.fit(X, y)

            st.success("Machine Learning model trained successfully.")

            accuracy_col1, accuracy_col2, accuracy_col3 = st.columns(3)

            accuracy_col1.metric(
                "Test Accuracy",
                f"{model_accuracy * 100:.1f}%"
            )

            accuracy_col2.metric(
                "Training Samples",
                f"{len(X_train):,}"
            )

            accuracy_col3.metric(
                "Testing Samples",
                f"{len(X_test):,}"
            )

            st.caption(
                "Accuracy is measured on the latest 20% of the "
                "time-ordered historical samples. It is experimental "
                "and may change as more observations are collected."
            )

            st.markdown("### 🔴 Live TomTom Traffic Inputs")

            live_ml_data = build_live_ml_inputs(
                traffic,
                segment_coordinates,
                road_information,
                nearby_results,
                st.session_state.location_name
            )

            if live_ml_data.empty:
                st.warning(
                    "No usable live TomTom traffic observations are "
                    "currently available for ML prediction. Refresh "
                    "live traffic or load nearby live roads."
                )

            else:
                st.success(
                    f"Live traffic inputs available: "
                    f"{len(live_ml_data)} road segments."
                )

                st.markdown("### 🔮 Live Traffic Predictions")

                live_features = prepare_ml_features(
                    live_ml_data
                )

                live_features = pd.get_dummies(
                    live_features
                )

                live_features = live_features.reindex(
                    columns=X.columns,
                    fill_value=0
                )

                predictions = final_model.predict(
                    live_features
                )

                probabilities = final_model.predict_proba(
                    live_features
                )

                prediction_output = live_ml_data[
                    [
                        "road_name",
                        "road_type",
                        "current_speed",
                        "free_flow_speed",
                        "congestion",
                        "observed_at"
                    ]
                ].copy()

                prediction_output["Predicted Next Traffic"] = (
                    predictions
                )

                prediction_output["Model Confidence"] = [
                    f"{max(probability) * 100:.1f}%"
                    for probability in probabilities
                ]

                prediction_output = prediction_output.rename(
                    columns={
                        "road_name": "Road Name",
                        "road_type": "Road Type",
                        "current_speed": "Live Speed (km/h)",
                        "free_flow_speed": "Free-flow Speed (km/h)",
                        "congestion": "Current Live Traffic",
                        "observed_at": "Prediction Input Time (IST)"
                    }
                )

                prediction_output = prediction_output.sort_values(
                    "Prediction Input Time (IST)",
                    ascending=False
                )

                st.dataframe(
                    prediction_output,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("### 📊 Predicted Traffic Distribution")

                predicted_counts = (
                    pd.Series(predictions)
                    .value_counts()
                    .reindex(
                        ["Heavy", "Moderate", "Low"],
                        fill_value=0
                    )
                )

                st.bar_chart(
                    predicted_counts,
                    x_label="Predicted Traffic Level",
                    y_label="Number of Road Segments"
                )

                st.info(
                    "These predictions use current live TomTom speed, "
                    "free-flow speed, speed ratio, current traffic level, "
                    "time and road information as model inputs. The model "
                    "predicts the next traffic category based on patterns "
                    "learned from historical observations. It is not a "
                    "guaranteed forecast for a specific future clock time."
                )


# --------------------------------------------------
# SMART ALTERNATIVE ROUTE PLANNER
# --------------------------------------------------

st.divider()
st.title("🧭 Smart Alternative Route Planner")

st.write(
    "Enter your starting point and destination to compare "
    "the shortest route with a traffic-penalized alternative."
)

with st.form("route_planner_form"):
    route_col1, route_col2 = st.columns(2)

    with route_col1:
        start_location = st.text_input(
            "Starting Location",
            placeholder="Example: Ambattur"
        )

    with route_col2:
        end_location = st.text_input(
            "Destination",
            placeholder="Example: Anna Salai"
        )

    find_route = st.form_submit_button(
        "🧭 Find Alternative Routes",
        type="primary",
        use_container_width=True
    )


if find_route:
    if not start_location.strip() or not end_location.strip():
        st.error(
            "Please enter both starting location and destination."
        )

    else:
        try:
            with st.spinner("Finding routes across Chennai..."):
                start_lat, start_lon = search_location(
                    start_location
                )

                end_lat, end_lon = search_location(
                    end_location
                )

                route_result = calculate_smart_routes(
                    start_lat,
                    start_lon,
                    end_lat,
                    end_lon
                )

                route_result["start"] = start_location
                route_result["destination"] = end_location

                route_result["start_coordinates"] = (
                    start_lat,
                    start_lon
                )

                route_result["end_coordinates"] = (
                    end_lat,
                    end_lon
                )

                st.session_state.route_plan = route_result

                st.session_state.map_view_center = [
                    start_lat,
                    start_lon
                ]

                st.session_state.map_view_zoom = 13
                st.session_state.route_fit_pending = True

        except Exception as error:
            st.session_state.route_plan = None
            st.session_state.route_fit_pending = False

            st.error(
                f"Unable to calculate routes: {error}"
            )


route_plan = st.session_state.route_plan

if route_plan:
    st.success(
        f"Routes calculated: {route_plan['start']} → "
        f"{route_plan['destination']}"
    )

    route_col1, route_col2 = st.columns(2)

    route_col1.metric(
        "Shortest Route",
        f"{route_plan['shortest_distance']:.2f} km"
    )

    route_col2.metric(
        "Traffic-aware Route",
        f"{route_plan['smart_distance']:.2f} km"
    )

    st.write(
        f"Recent traffic observations matched to road edges: "
        f"{route_plan['matched_segments']}"
    )

    if route_plan["matched_segments"] == 0:
        st.warning(
            "No recent traffic observations could be matched to the "
            "road network. The traffic-aware route may be the same "
            "as the shortest route."
        )

    elif (
        route_plan["shortest_coordinates"]
        == route_plan["smart_coordinates"]
    ):
        st.info(
            "Both methods selected the same route based on the "
            "available road and traffic information."
        )

    else:
        st.info(
            "The traffic-aware route uses penalties for recently "
            "observed Heavy and Moderate traffic segments."
        )

    st.caption(
        "The traffic-aware route is an experimental distance-weighted "
        "estimate. It does not provide a verified travel time or guarantee "
        "that the alternative route is faster."
    )


# --------------------------------------------------
# INTERACTIVE CHENNAI TRAFFIC MAP
# --------------------------------------------------

st.markdown("### 🗺️ Chennai Interactive Traffic Map")

if st.session_state.map_view_center is not None:
    map_center = st.session_state.map_view_center
else:
    map_center = [lat, lon]

if st.session_state.map_view_zoom is not None:
    map_zoom = st.session_state.map_view_zoom
else:
    map_zoom = (
        14 if st.session_state.location_name != "Chennai"
        else 11
    )


road_map = folium.Map(
    location=map_center,
    zoom_start=map_zoom,
    tiles="OpenStreetMap",
    zoom_control=True,
    dragging=True,
    doubleClickZoom=True,
    scrollWheelZoom=True,
    touchZoom=True,
    keyboard=True,
    min_zoom=5,
    max_zoom=19
)


# --------------------------------------------------
# DISPLAY THE LOADED OSM ROAD NETWORK
# --------------------------------------------------

map_roads = get_named_roads(
    map_center[0],
    map_center[1],
    5000
)

if map_roads is not None and not map_roads.empty:
    map_roads = map_roads.copy()

    map_roads["road_display_name"] = map_roads.apply(
        get_road_name,
        axis=1
    )

    map_roads["road_display_type"] = map_roads.apply(
        get_road_type,
        axis=1
    )

    map_roads = map_roads[
        [
            "geometry",
            "road_display_name",
            "road_display_type"
        ]
    ].copy()

    osm_road_layer = folium.FeatureGroup(
        name="OpenStreetMap Roads (including local streets)",
        show=True
    )

    def osm_road_style(feature):
        road_type = str(
            feature["properties"].get("road_display_type", "")
        ).lower()

        if any(
            road in road_type
            for road in [
                "residential", "living_street", "service",
                "unclassified", "road", "track"
            ]
        ):
            return {
                "color": "#64748b",
                "weight": 2,
                "opacity": 0.65
            }

        if any(
            road in road_type
            for road in [
                "tertiary", "secondary"
            ]
        ):
            return {
                "color": "#475569",
                "weight": 2.8,
                "opacity": 0.75
            }

        return {
            "color": "#334155",
            "weight": 3.2,
            "opacity": 0.8
        }

    folium.GeoJson(
        data=map_roads.to_json(),
        name="Loaded OSM road segments",
        style_function=osm_road_style,
        tooltip=folium.GeoJsonTooltip(
            fields=[
                "road_display_name",
                "road_display_type"
            ],
            aliases=["Road:", "Road type:"],
            sticky=True
        )
    ).add_to(osm_road_layer)

    osm_road_layer.add_to(road_map)


# --------------------------------------------------
# DISPLAY SMART ALTERNATIVE ROUTES
# --------------------------------------------------

if route_plan:
    shortest_coords = route_plan["shortest_coordinates"]
    smart_coords = route_plan["smart_coordinates"]

    all_route_coordinates = []

    if shortest_coords:
        folium.PolyLine(
            locations=shortest_coords,
            color="#2563eb",
            weight=7,
            opacity=0.95,
            tooltip="Shortest Route",
            popup=folium.Popup(
                f"Shortest Route: "
                f"{route_plan['shortest_distance']:.2f} km",
                max_width=250
            )
        ).add_to(road_map)

        all_route_coordinates.extend(shortest_coords)

    if smart_coords:
        folium.PolyLine(
            locations=smart_coords,
            color="#16a34a",
            weight=7,
            opacity=0.95,
            tooltip="Traffic-aware Alternative Route",
            popup=folium.Popup(
                f"Traffic-aware Route: "
                f"{route_plan['smart_distance']:.2f} km",
                max_width=250
            )
        ).add_to(road_map)

        all_route_coordinates.extend(smart_coords)

    start_point = route_plan["start_coordinates"]

    folium.Marker(
        location=start_point,
        tooltip="Starting Point",
        popup=route_plan["start"],
        icon=folium.Icon(
            color="green",
            icon="play"
        )
    ).add_to(road_map)

    end_point = route_plan["end_coordinates"]

    folium.Marker(
        location=end_point,
        tooltip="Destination",
        popup=route_plan["destination"],
        icon=folium.Icon(
            color="red",
            icon="flag"
        )
    ).add_to(road_map)

    if all_route_coordinates and st.session_state.route_fit_pending:
        road_map.fit_bounds(
            all_route_coordinates,
            padding=(40, 40)
        )


# --------------------------------------------------
# MAIN TOMTOM TRAFFIC SEGMENT
# --------------------------------------------------

if (
    traffic["success"]
    and speed_ratio is not None
    and len(segment_coordinates) >= 2
):
    if road_information:
        if road_information["match_status"] == "Strong geometric match":
            main_map_road_name = road_information["name"]
        else:
            main_map_road_name = f"Possible: {road_information['name']}"

        road_name = html.escape(main_map_road_name)
        from_location = html.escape(road_information["from"])
        to_location = html.escape(road_information["to"])
        road_type = html.escape(road_information["highway"])
        match_status = html.escape(road_information["match_status"])
        match_distance = road_information["match_distance"]
        coverage_percent = road_information["coverage_percent"]

    else:
        road_name = "Road name unavailable"
        from_location = "Unavailable"
        to_location = "Unavailable"
        road_type = "Unavailable"
        match_status = "Not matched"
        match_distance = "N/A"
        coverage_percent = "N/A"

    popup_text = f"""
    <div style="width:260px;font-family:Arial;">
        <h4 style="color:#2563eb;">Main Traffic Road</h4>
        <b>Road:</b> {road_name}<br>
        <b>From:</b> {from_location}<br>
        <b>To:</b> {to_location}<br>
        <b>Road Type:</b> {road_type}<br>
        <b>Match:</b> {match_status}<br>
        <b>Distance:</b> {match_distance} metres<br>
        <b>Segment Coverage:</b> {coverage_percent}%<br>
        <hr>
        <b>Current Speed:</b> {current_speed} km/h<br>
        <b>Free-flow Speed:</b> {free_flow_speed} km/h<br>
        <b>Traffic:</b> {congestion}<br>
        <b>Source:</b> TomTom
    </div>
    """

    folium.PolyLine(
        locations=segment_coordinates,
        color=traffic_color,
        weight=9,
        opacity=1,
        tooltip=f"Main road: {congestion} Traffic",
        popup=folium.Popup(popup_text, max_width=320)
    ).add_to(road_map)


# --------------------------------------------------
# NEARBY TOMTOM TRAFFIC SEGMENTS
# --------------------------------------------------

if nearby_results:
    for index, item in enumerate(nearby_results, start=1):
        road_info = item["road_information"]

        if road_info:
            if road_info["match_status"] == "Strong geometric match":
                nearby_map_road_name = road_info["name"]
            else:
                nearby_map_road_name = f"Possible: {road_info['name']}"

            road_name = html.escape(nearby_map_road_name)
            from_location = html.escape(road_info["from"])
            to_location = html.escape(road_info["to"])
            road_type = html.escape(road_info["highway"])
            match_status = html.escape(road_info["match_status"])
            coverage_percent = road_info["coverage_percent"]

        else:
            road_name = "Road name unavailable"
            from_location = "Unavailable"
            to_location = "Unavailable"
            road_type = "Unavailable"
            match_status = "Not matched"
            coverage_percent = "N/A"

        popup_text = f"""
        <div style="width:260px;font-family:Arial;">
            <h4 style="color:#2563eb;">Nearby Live Traffic Road {index}</h4>
            <b>Road:</b> {road_name}<br>
            <b>From:</b> {from_location}<br>
            <b>To:</b> {to_location}<br>
            <b>Road Type:</b> {road_type}<br>
            <b>Match:</b> {match_status}<br>
            <b>Segment Coverage:</b> {coverage_percent}%<br>
            <hr>
            <b>Current Speed:</b> {item['current_speed']} km/h<br>
            <b>Free-flow Speed:</b> {item['free_flow_speed']} km/h<br>
            <b>Traffic:</b> {item['congestion']}<br>
            <b>Confidence:</b> {item['confidence']}<br>
            <b>Source:</b> TomTom
        </div>
        """

        folium.PolyLine(
            locations=item["coordinates"],
            color=item["color"],
            weight=8,
            opacity=1,
            tooltip=(
                f"{index}. {road_name} - "
                f"{item['congestion']} Traffic"
            ),
            popup=folium.Popup(popup_text, max_width=320)
        ).add_to(road_map)


# --------------------------------------------------
# SELECTED LOCATION MARKER
# --------------------------------------------------

folium.Marker(
    [lat, lon],
    tooltip=st.session_state.location_name,
    popup=f"Selected Location: {st.session_state.location_name}",
    icon=folium.Icon(
        color="blue",
        icon="map-marker"
    )
).add_to(road_map)


# --------------------------------------------------
# MAP LAYER CONTROL
# --------------------------------------------------

folium.LayerControl(
    position="topright",
    collapsed=False
).add_to(road_map)


# --------------------------------------------------
# MAP KEY
# --------------------------------------------------

if route_plan:
    map_key = (
        "traffic_map_"
        f"{round(route_plan['start_coordinates'][0], 5)}_"
        f"{round(route_plan['start_coordinates'][1], 5)}_"
        f"{round(route_plan['end_coordinates'][0], 5)}_"
        f"{round(route_plan['end_coordinates'][1], 5)}"
    )

else:
    map_key = (
        "traffic_map_location_"
        f"{round(lat, 5)}_{round(lon, 5)}"
    )


# --------------------------------------------------
# STREAMLIT MAP COMPONENT
# --------------------------------------------------

st_folium(
    road_map,
    width=None,
    height=650,
    use_container_width=True,
    key=map_key,
    returned_objects=[]
)

if map_roads is not None and not map_roads.empty:
    def is_local_osm_road(value):
        road_type = str(value).lower()

        return any(
            road in road_type
            for road in [
                "residential",
                "living_street",
                "service",
                "unclassified",
                "road",
                "track"
            ]
        )

    local_osm_count = int(
        map_roads["road_display_type"].apply(
            is_local_osm_road
        ).sum()
    )

    st.caption(
        f"OpenStreetMap roads loaded within 5 km of the map centre: "
        f"{len(map_roads):,} | Local/residential/service road segments: "
        f"{local_osm_count:,}"
    )

    if local_osm_count == 0:
        st.warning(
            "The loaded Chennai road graph contains no residential, "
            "service or other local-road segments around this map area. "
            "The app can display only roads included in "
            "chennai_roads.graphml / chennai_roads.zip. Replace that "
            "road-network file with a full driveable OpenStreetMap graph "
            "to add missing internal streets."
        )

else:
    st.warning(
        "No OpenStreetMap road segments were found around the current "
        "map centre in the loaded road graph."
    )


if st.session_state.route_fit_pending:
    st.session_state.route_fit_pending = False


# --------------------------------------------------
# TRAFFIC LEGEND
# --------------------------------------------------

st.markdown("### Traffic Legend")

c1, c2, c3 = st.columns(3)

c1.success("🟢 Low Traffic")
c2.warning("🟠 Moderate Traffic")
c3.error("🔴 Heavy Traffic")


st.markdown("### Route Legend")

r1, r2 = st.columns(2)

r1.info("🔵 Blue — Shortest Route")
r2.success("🟢 Green — Traffic-aware Route")


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

st.caption(
    "The map uses OpenStreetMap as its default background. "
    "Road and building detail depends on the available OpenStreetMap data "
    "and the selected zoom level."
)

st.caption(
    "The map includes a separate OpenStreetMap road layer for the loaded "
    "network around the selected map area, including local streets when "
    "they exist in the graph. Coloured overlays show only available TomTom "
    "traffic segments and calculated routes."
)

st.caption(
    "Nearby traffic checks use up to 24 geographically distributed "
    "sample points within approximately 5 km of the selected location. "
    "Residential, service and internal streets are prioritized, while "
    "connecting and major roads are also sampled. Multiple sample points "
    "can sometimes return the same TomTom traffic segment."
)

st.caption(
    "Road names are matched against the loaded OpenStreetMap road network. "
    "The matching status identifies strong, likely or approximate matches. "
    "Coverage indicates the proportion of the TomTom segment length "
    "covered by the matched OSM road within the matching buffer. "
    "Roads without a name tag are labelled using their road type."
)

st.caption(
    "TomTom results are cached for 60 seconds. "
    "Automatic nearby traffic collection runs every 5 minutes "
    "while the app session is active."
)

st.caption(
    "Historical observations are stored locally in "
    "data/traffic_history.db. Collection covers the selected location "
    "and sampled nearby roads within its search radius, not every Chennai "
    "road simultaneously."
)

st.caption(
    "Historical analysis uses recorded observations. "
    "It does not reconstruct traffic conditions from before "
    "the database began collecting data."
)

st.caption(
    "Machine learning uses historical consecutive observations "
    "for training and current live TomTom observations for prediction "
    "inputs. Model accuracy is experimental and depends on the amount "
    "and quality of collected data."
)

st.caption(
    "All application timestamps and time selections use "
    "Chennai local time (Asia/Kolkata, IST)."
)

st.caption(
    "Smart alternative routes use the OpenStreetMap road network "
    "and recent stored congestion observations. They are experimental "
    "route estimates, not verified live travel-time recommendations."
)
