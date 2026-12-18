"""
South India Geographical Environment, WGS84 Geodesy, Real DEM Terrain Elevation,
State Boundaries (GeoJSON), and Major Cities.

Covers the 5 South Indian states:
- Andhra Pradesh
- Telangana
- Karnataka
- Tamil Nadu
- Kerala

Datasets stored in aircraft_sim/data/:
- south_india_states.geojson: Real state boundary and coastline polygons
- south_india_dem.npz: Real SRTM/GMTED2010 terrain elevation grid (m AMSL)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from config import DEG_TO_RAD, RAD_TO_DEG

_DATA_DIR = Path(__file__).resolve().parent / "data"
_GEOJSON_PATH = _DATA_DIR / "south_india_states.geojson"
_DEM_PATH = _DATA_DIR / "south_india_dem.npz"

# WGS84 Reference Ellipsoid Constants
WGS84_A_M = 6378137.0
WGS84_E2 = 6.69437999014e-3
EARTH_MEAN_RADIUS_M = 6371000.0

SOUTH_INDIA_STATES = (
    "Andhra Pradesh",
    "Telangana",
    "Karnataka",
    "Tamil Nadu",
    "Kerala",
)


@dataclass(frozen=True)
class SouthIndiaCity:
    name: str
    state: str
    lat_deg: float
    lon_deg: float
    icao: str


SOUTH_INDIA_CITIES: dict[str, SouthIndiaCity] = {
    "Bengaluru": SouthIndiaCity("Bengaluru", "Karnataka", 12.9716, 77.5946, "VOBL"),
    "Hyderabad": SouthIndiaCity("Hyderabad", "Telangana", 17.3850, 78.4867, "VOHS"),
    "Chennai": SouthIndiaCity("Chennai", "Tamil Nadu", 13.0827, 80.2707, "VOMM"),
    "Kochi": SouthIndiaCity("Kochi", "Kerala", 9.9312, 76.2673, "VOCI"),
    "Thiruvananthapuram": SouthIndiaCity("Thiruvananthapuram", "Kerala", 8.5241, 76.9366, "VOTV"),
    "Visakhapatnam": SouthIndiaCity("Visakhapatnam", "Andhra Pradesh", 17.6868, 83.2185, "VOVZ"),
    "Vijayawada": SouthIndiaCity("Vijayawada", "Andhra Pradesh", 16.5062, 80.6480, "VOBZ"),
    "Amaravati": SouthIndiaCity("Amaravati", "Andhra Pradesh", 16.5131, 80.5165, "AP-CAP"),
    "Tirupati": SouthIndiaCity("Tirupati", "Andhra Pradesh", 13.6288, 79.4192, "VOTP"),
    "Kurnool": SouthIndiaCity("Kurnool", "Andhra Pradesh", 15.8281, 78.0373, "VOKU"),
    "Warangal": SouthIndiaCity("Warangal", "Telangana", 17.9689, 79.5941, "VOWA"),
    "Nizamabad": SouthIndiaCity("Nizamabad", "Telangana", 18.6725, 78.0941, "TS-NZB"),
    "Mysuru": SouthIndiaCity("Mysuru", "Karnataka", 12.2958, 76.6394, "VOMY"),
    "Mangaluru": SouthIndiaCity("Mangaluru", "Karnataka", 12.9141, 74.8560, "VOML"),
    "Hubballi": SouthIndiaCity("Hubballi", "Karnataka", 15.3647, 75.1240, "VOHB"),
    "Coimbatore": SouthIndiaCity("Coimbatore", "Tamil Nadu", 11.0168, 76.9558, "VOCB"),
    "Madurai": SouthIndiaCity("Madurai", "Tamil Nadu", 9.9252, 78.1198, "VOMD"),
    "Tiruchirappalli": SouthIndiaCity("Tiruchirappalli", "Tamil Nadu", 10.7905, 78.7047, "VOTR"),
    "Kozhikode": SouthIndiaCity("Kozhikode", "Kerala", 11.2588, 75.7804, "VOCL"),
    "Kannur": SouthIndiaCity("Kannur", "Kerala", 11.8745, 75.3704, "VOKN"),
}


def wgs84_radii(lat_deg: float) -> tuple[float, float]:
    """
    Compute WGS84 meridian (R_M) and prime vertical (R_N) radii of curvature [m]
    at geodetic latitude lat_deg.
    """
    lat_r = float(lat_deg) * DEG_TO_RAD
    s = math.sin(lat_r)
    denom = 1.0 - WGS84_E2 * s * s
    r_n = WGS84_A_M / math.sqrt(denom)
    r_m = WGS84_A_M * (1.0 - WGS84_E2) / (denom ** 1.5)
    return r_m, r_n


def ned_to_latlon(
    origin_lat_deg: float,
    origin_lon_deg: float,
    north_m: float,
    east_m: float,
    alt_amsl_m: float = 0.0,
) -> tuple[float, float]:
    """
    Convert local tangent NED displacement (north_m, east_m) relative to
    (origin_lat_deg, origin_lon_deg) into geodetic (lat_deg, lon_deg) using WGS84 radii.
    """
    r_m, r_n = wgs84_radii(origin_lat_deg)
    dlat_rad = float(north_m) / (r_m + max(float(alt_amsl_m), 0.0))
    lat_mid_deg = origin_lat_deg + 0.5 * dlat_rad * RAD_TO_DEG
    cos_lat = max(math.cos(lat_mid_deg * DEG_TO_RAD), 1e-6)
    dlon_rad = float(east_m) / ((r_n + max(float(alt_amsl_m), 0.0)) * cos_lat)
    return origin_lat_deg + dlat_rad * RAD_TO_DEG, origin_lon_deg + dlon_rad * RAD_TO_DEG


def latlon_to_ned(
    origin_lat_deg: float,
    origin_lon_deg: float,
    lat_deg: float,
    lon_deg: float,
    alt_amsl_m: float = 0.0,
) -> tuple[float, float]:
    """
    Convert geodetic (lat_deg, lon_deg) into local NED (north_m, east_m) relative to origin.
    """
    lat_mid_deg = 0.5 * (float(origin_lat_deg) + float(lat_deg))
    r_m, r_n = wgs84_radii(lat_mid_deg)
    dlat_rad = (float(lat_deg) - float(origin_lat_deg)) * DEG_TO_RAD
    dlon_rad = (float(lon_deg) - float(origin_lon_deg)) * DEG_TO_RAD
    cos_lat = max(math.cos(lat_mid_deg * DEG_TO_RAD), 1e-6)
    north_m = dlat_rad * (r_m + max(float(alt_amsl_m), 0.0))
    east_m = dlon_rad * (r_n + max(float(alt_amsl_m), 0.0)) * cos_lat
    return north_m, east_m


def haversine_distance_and_bearing(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
) -> tuple[float, float]:
    """
    Compute great-circle geodesic distance [m] and initial true bearing [deg, 0=N, 90=E]
    between two geographic coordinates.
    """
    phi1 = float(lat1_deg) * DEG_TO_RAD
    phi2 = float(lat2_deg) * DEG_TO_RAD
    dphi = (float(lat2_deg) - float(lat1_deg)) * DEG_TO_RAD
    dlam = (float(lon2_deg) - float(lon1_deg)) * DEG_TO_RAD

    a = math.sin(0.5 * dphi) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(0.5 * dlam) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(1.0 - a, 0.0)))
    dist_m = EARTH_MEAN_RADIUS_M * c

    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    bearing_deg = (math.atan2(y, x) * RAD_TO_DEG + 360.0) % 360.0
    return dist_m, bearing_deg


@lru_cache(maxsize=1)
def _load_dem_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not _DEM_PATH.is_file():
        raise FileNotFoundError(f"South India DEM dataset not found at {_DEM_PATH}")
    with np.load(_DEM_PATH) as data:
        return (
            data["lats"].astype(np.float64),
            data["lons"].astype(np.float64),
            data["elev_m"].astype(np.float64),
        )


def get_terrain_elevation_m(lat_deg: float, lon_deg: float) -> float:
    """
    Bilinearly interpolate real SRTM/GMTED2010 terrain elevation [m AMSL] at (lat_deg, lon_deg).
    Returns 0.0 m outside dataset ocean bounds or if DEM fails to load.
    """
    if not (math.isfinite(lat_deg) and math.isfinite(lon_deg)):
        return 0.0
    try:
        lats, lons, elev_m = _load_dem_arrays()
    except Exception:
        return 0.0
    lat = float(lat_deg)
    lon = float(lon_deg)
    if lat < lats[0] or lat > lats[-1] or lon < lons[0] or lon > lons[-1]:
        return 0.0

    i_lat = int(np.searchsorted(lats, lat) - 1)
    i_lon = int(np.searchsorted(lons, lon) - 1)
    i_lat = max(0, min(i_lat, len(lats) - 2))
    i_lon = max(0, min(i_lon, len(lons) - 2))

    t_lat = (lat - lats[i_lat]) / max(lats[i_lat + 1] - lats[i_lat], 1e-9)
    t_lon = (lon - lons[i_lon]) / max(lons[i_lon + 1] - lons[i_lon], 1e-9)

    e00 = elev_m[i_lat, i_lon]
    e01 = elev_m[i_lat, i_lon + 1]
    e10 = elev_m[i_lat + 1, i_lon]
    e11 = elev_m[i_lat + 1, i_lon + 1]

    e0 = e00 * (1.0 - t_lon) + e01 * t_lon
    e1 = e10 * (1.0 - t_lon) + e11 * t_lon
    return float(max(0.0, e0 * (1.0 - t_lat) + e1 * t_lat))


def get_dem_grid_dict(stride: int = 2) -> dict[str, Any]:
    """Return downsampled real South India DEM grid + city list for WebGL 3D terrain rendering."""
    lats, lons, elev_m = _load_dem_arrays()
    s = max(1, int(stride))
    return {
        "lats": lats[::s].round(4).tolist(),
        "lons": lons[::s].round(4).tolist(),
        "elev_m": elev_m[::s, ::s].round(1).tolist(),
        "cities": [
            {
                "name": c.name,
                "state": c.state,
                "lat": c.lat_deg,
                "lon": c.lon_deg,
                "icao": c.icao,
                "elev_m": round(get_terrain_elevation_m(c.lat_deg, c.lon_deg), 1),
            }
            for c in SOUTH_INDIA_CITIES.values()
        ],
    }


@lru_cache(maxsize=1)
def load_south_india_geojson() -> dict[str, Any]:
    """Load filtered real GeoJSON boundaries for the 5 South Indian states."""
    if not _GEOJSON_PATH.is_file():
        return {"type": "FeatureCollection", "features": []}
    with open(_GEOJSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        intersect = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


@lru_cache(maxsize=4096)
def _identify_region_grid(lat_q: int, lon_q: int) -> str:
    lat_deg = lat_q * 0.002
    lon_deg = lon_q * 0.002
    geo = load_south_india_geojson()
    for feat in geo.get("features", []):
        state_name = feat.get("properties", {}).get("ST_NM", "Unknown")
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            if coords and _point_in_ring(lon_deg, lat_deg, coords[0]):
                return str(state_name)
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly and _point_in_ring(lon_deg, lat_deg, poly[0]):
                    return str(state_name)

    elev = get_terrain_elevation_m(lat_deg, lon_deg)
    if elev <= 1.0:
        if lon_deg < 77.2:
            return "Arabian Sea"
        if lat_deg < 8.1:
            return "Indian Ocean"
        return "Bay of Bengal"
    return "Adjacent Indian Region"


def identify_region_name(lat_deg: float, lon_deg: float) -> str:
    """
    Identify which South Indian state (or surrounding sea) contains (lat_deg, lon_deg)
    using the real GeoJSON state polygons (quantized & cached for O(1) flight telemetry).
    """
    if not (math.isfinite(lat_deg) and math.isfinite(lon_deg)):
        return "Adjacent Indian Region"
    return _identify_region_grid(int(round(lat_deg / 0.002)), int(round(lon_deg / 0.002)))
