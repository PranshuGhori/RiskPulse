"""Static world data: cities and merchant categories.

City coordinates are approximate public figures. Category amount distributions are
log-normal and parameterised in dollars (``median_usd`` and log-space ``sigma``). They are
plausible orders of magnitude for card spending, not calibrated to any proprietary source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class City:
    name: str
    country: str
    lat: float
    lon: float
    weight: float  # relative share of the customer base and merchants


@dataclass(frozen=True, slots=True)
class Category:
    name: str
    mcc: int
    median_usd: float
    sigma: float
    ecom_share: float  # 0 = card-present only, 1 = online only
    popularity: float


CITIES: tuple[City, ...] = (
    City("New York", "US", 40.71, -74.01, 8.0),
    City("Los Angeles", "US", 34.05, -118.24, 6.0),
    City("Chicago", "US", 41.88, -87.63, 4.5),
    City("Houston", "US", 29.76, -95.37, 4.0),
    City("Phoenix", "US", 33.45, -112.07, 3.0),
    City("Philadelphia", "US", 39.95, -75.17, 3.0),
    City("San Antonio", "US", 29.42, -98.49, 2.5),
    City("San Diego", "US", 32.72, -117.16, 2.5),
    City("Dallas", "US", 32.78, -96.80, 3.0),
    City("Austin", "US", 30.27, -97.74, 2.0),
    City("Jacksonville", "US", 30.33, -81.66, 1.5),
    City("San Francisco", "US", 37.77, -122.42, 2.5),
    City("Columbus", "US", 39.96, -83.00, 1.5),
    City("Charlotte", "US", 35.23, -80.84, 1.5),
    City("Indianapolis", "US", 39.77, -86.16, 1.5),
    City("Seattle", "US", 47.61, -122.33, 2.0),
    City("Denver", "US", 39.74, -104.99, 2.0),
    City("Washington", "US", 38.91, -77.04, 2.0),
    City("Boston", "US", 42.36, -71.06, 2.0),
    City("Nashville", "US", 36.16, -86.78, 1.5),
    City("Detroit", "US", 42.33, -83.05, 1.5),
    City("Portland", "US", 45.52, -122.68, 1.2),
    City("Las Vegas", "US", 36.17, -115.14, 1.5),
    City("Atlanta", "US", 33.75, -84.39, 2.0),
    City("Miami", "US", 25.76, -80.19, 2.0),
    City("Minneapolis", "US", 44.98, -93.27, 1.2),
    City("New Orleans", "US", 29.95, -90.07, 1.0),
    City("Salt Lake City", "US", 40.76, -111.89, 1.0),
    City("Kansas City", "US", 39.10, -94.58, 1.0),
    City("Pittsburgh", "US", 40.44, -79.99, 1.0),
    City("Toronto", "CA", 43.65, -79.38, 0.8),
    City("Mexico City", "MX", 19.43, -99.13, 0.6),
    City("London", "GB", 51.51, -0.13, 0.6),
    City("Paris", "FR", 48.86, 2.35, 0.4),
    City("Berlin", "DE", 52.52, 13.40, 0.3),
    City("Madrid", "ES", 40.42, -3.70, 0.3),
    City("Lagos", "NG", 6.52, 3.38, 0.1),
    City("Sao Paulo", "BR", -23.55, -46.63, 0.2),
    City("Bucharest", "RO", 44.43, 26.10, 0.1),
    City("Manila", "PH", 14.60, 120.98, 0.1),
)

CATEGORIES: tuple[Category, ...] = (
    Category("grocery", 5411, 45.0, 0.60, 0.05, 0.20),
    Category("restaurants", 5812, 35.0, 0.55, 0.02, 0.13),
    Category("fast_food", 5814, 12.0, 0.45, 0.10, 0.12),
    Category("fuel", 5541, 42.0, 0.35, 0.00, 0.09),
    Category("pharmacy", 5912, 25.0, 0.70, 0.10, 0.05),
    Category("department", 5311, 70.0, 0.80, 0.35, 0.05),
    Category("clothing", 5651, 60.0, 0.70, 0.45, 0.05),
    Category("electronics", 5732, 150.0, 0.90, 0.55, 0.03),
    Category("digital_goods", 5815, 10.0, 0.80, 1.00, 0.06),
    Category("rideshare", 4121, 18.0, 0.50, 1.00, 0.05),
    Category("airlines", 4511, 350.0, 0.60, 0.90, 0.01),
    Category("hotels", 7011, 180.0, 0.60, 0.60, 0.01),
    Category("utilities", 4900, 110.0, 0.50, 1.00, 0.03),
    Category("jewelry", 5944, 250.0, 1.00, 0.30, 0.005),
    Category("gift_cards", 5947, 50.0, 0.70, 0.50, 0.01),
    Category("general_retail", 5999, 40.0, 0.90, 0.70, 0.075),
)

CAT_INDEX: dict[str, int] = {c.name: i for i, c in enumerate(CATEGORIES)}
COUNTRIES: tuple[str, ...] = tuple(sorted({c.country for c in CITIES}))
COUNTRY_INDEX: dict[str, int] = {c: i for i, c in enumerate(COUNTRIES)}

CITY_LAT: NDArray[np.float64] = np.array([c.lat for c in CITIES])
CITY_LON: NDArray[np.float64] = np.array([c.lon for c in CITIES])
CITY_COUNTRY: NDArray[np.int16] = np.array(
    [COUNTRY_INDEX[c.country] for c in CITIES], dtype=np.int16
)
CITY_WEIGHT: NDArray[np.float64] = np.array([c.weight for c in CITIES])
DOMESTIC_CITIES: NDArray[np.int64] = np.array(
    [i for i, c in enumerate(CITIES) if c.country == "US"]
)
FOREIGN_CITIES: NDArray[np.int64] = np.array([i for i, c in enumerate(CITIES) if c.country != "US"])

CAT_MCC: NDArray[np.int16] = np.array([c.mcc for c in CATEGORIES], dtype=np.int16)
CAT_LOG_MEDIAN: NDArray[np.float64] = np.log([c.median_usd for c in CATEGORIES])
CAT_SIGMA: NDArray[np.float64] = np.array([c.sigma for c in CATEGORIES])
CAT_ECOM_SHARE: NDArray[np.float64] = np.array([c.ecom_share for c in CATEGORIES])
CAT_POPULARITY: NDArray[np.float64] = np.array([c.popularity for c in CATEGORIES])
CAT_POPULARITY /= CAT_POPULARITY.sum()

POS_CATEGORIES: NDArray[np.int64] = np.flatnonzero(CAT_ECOM_SHARE < 1.0)
ECOM_CATEGORIES: NDArray[np.int64] = np.flatnonzero(CAT_ECOM_SHARE > 0.0)


def cats(*names: str) -> NDArray[np.int64]:
    return np.array([CAT_INDEX[n] for n in names])
