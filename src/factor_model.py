"""Daily Weddell Sea drift regression using previous-day forcing and drift."""

from dataclasses import dataclass

import numpy as np

STAGES = ('history', 'wind', 'current', 'ice')
GROUPS = ('history', 'wind', 'current', 'ice')
FEATURES = (
    ('u_lag1', 'v_lag1', 'u_lag2', 'v_lag2', 'speed_lag1',
     'sin_year', 'cos_year', 'sin_halfyear', 'cos_halfyear', 'latitude', 'longitude',
     'latitude_squared', 'longitude_squared', 'lat_lon',
     'u_lag1_sin', 'v_lag1_sin', 'u_lag1_cos', 'v_lag1_cos'),
    ('wind_u', 'wind_v', 'wind_speed', 'wind_u_sin', 'wind_v_sin',
     'wind_u_cos', 'wind_v_cos'),
    ('current_u', 'current_v', 'current_speed', 'current_u_sin', 'current_v_sin',
     'current_u_cos', 'current_v_cos'),
    ('ice_fraction', 'ice_fraction_squared', 'ice_trend', 'wind_u_ice',
     'wind_v_ice', 'current_u_ice', 'current_v_ice', 'u_lag1_ice', 'v_lag1_ice'),
)
STOPS = np.cumsum([len(names) for names in FEATURES]).tolist()
FEATURE_NAMES = tuple(name for group in FEATURES for name in group)


def to_ease_south(east_north, longitude):
    """Convert m/s east/north vectors to cm/s on the NSIDC Southern EASE grid."""
    angle = np.deg2rad(longitude)
    east, north = np.moveaxis(east_north, -1, 0)
    return 100 * np.stack((east * np.cos(angle) + north * np.sin(angle),
                           -east * np.sin(angle) + north * np.cos(angle)), axis=-1)


def design_matrix(target_dates, latitude, longitude, drift1, drift2, wind, current, ice1, ice2):
    """Build rows using D−1 forcing, D−1/D−2 ice and drift, and known calendar/location."""
    year = target_dates.astype('datetime64[Y]')
    day = (target_dates - year).astype(int)
    year_days = ((year + 1).astype('datetime64[D]') - year).astype(int)
    phase = 2 * np.pi * day / year_days
    sin, cos = np.sin(phase), np.cos(phase)
    lat = (latitude + 70) / 10
    lon = (longitude + 20) / 40
    u1, v1 = drift1.T
    u2, v2 = drift2.T
    wu, wv = to_ease_south(wind, longitude).T
    cu, cv = to_ease_south(current, longitude).T
    return np.column_stack([
        u1, v1, u2, v2, np.hypot(u1, v1), sin, cos, np.sin(2 * phase), np.cos(2 * phase),
        lat, lon, lat**2, lon**2, lat * lon, u1 * sin, v1 * sin, u1 * cos, v1 * cos,
        wu, wv, np.hypot(wu, wv), wu * sin, wv * sin, wu * cos, wv * cos,
        cu, cv, np.hypot(cu, cv), cu * sin, cv * sin, cu * cos, cv * cos,
        ice1, ice1**2, ice1 - ice2, wu * ice1, wv * ice1, cu * ice1, cv * ice1,
        u1 * ice1, v1 * ice1,
    ])


@dataclass
class DriftFit:
    mean: np.ndarray
    scale: np.ndarray
    intercept: np.ndarray
    coefficients: np.ndarray

    def predict(self, features):
        return (features - self.mean) / self.scale @ self.coefficients + self.intercept

    def as_dict(self):
        return {name: value.tolist() for name, value in vars(self).items()}

    @classmethod
    def from_dict(cls, fields):
        return cls(**{name: np.asarray(fields[name]) for name in cls.__dataclass_fields__})


class TrainingMoments:
    """Accumulate completed years and fit centered ridge with training-only scales."""

    def __init__(self):
        width = len(FEATURE_NAMES)
        self.samples = 0
        self.x = np.zeros(width)
        self.y = np.zeros(2)
        self.xx = np.zeros((width, width))
        self.xy = np.zeros((width, 2))

    def add(self, features, observed):
        self.samples += len(observed)
        self.x += features.sum(axis=0)
        self.y += observed.sum(axis=0, dtype='float64')
        self.xx += features.T @ features
        self.xy += features.T @ observed

    def fit(self, stop, penalty):
        x = self.x[:stop] / self.samples
        y = self.y / self.samples
        cov = self.xx[:stop, :stop] / self.samples - np.outer(x, x)
        var = np.diag(cov)
        scale = np.sqrt(np.where(var > 1e-12, var, 1))
        cross = self.xy[:stop] / self.samples - np.outer(x, y)
        lhs = cov / np.outer(scale, scale) + penalty * np.eye(stop)
        return DriftFit(x, scale, y, np.linalg.solve(lhs, cross / scale[:, None]))
