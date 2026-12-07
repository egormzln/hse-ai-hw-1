import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]


def parse_mileage(values):
    values = values.astype("string").str.strip()
    values = values.mask(values.str.endswith("km/kg", na=False))
    return pd.to_numeric(values.str.replace(r"\s+kmpl$", "", regex=True), errors="coerce").astype(float)


def parse_engine(values):
    values = values.astype("string").str.strip().str.replace(r"\s+CC$", "", regex=True)
    return pd.to_numeric(values, errors="coerce").astype(float)


def parse_max_power(values):
    values = values.astype("string").str.strip().str.replace(r"\s*bhp$", "", regex=True)
    return pd.to_numeric(values, errors="coerce").astype(float).replace(0, np.nan)


def parse_torque(values):
    values = values.astype("string")
    amount = values.str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    torque_nm = pd.to_numeric(amount, errors="coerce").astype(float)
    torque_nm.loc[values.str.contains("kgm", case=False, na=False)] *= 9.80665

    rpm_range = (
        values.str.lower()
        .str.split(r"@|\bat\b", n=1).str[1]
        .str.replace(",", "", regex=False)
        .str.extract(r"(\d+)(?:\s*-\s*(\d+))?")
    )
    torque_rpm = rpm_range.astype(float).mean(axis=1)
    return pd.DataFrame({"torque_nm": torque_nm, "torque_rpm": torque_rpm})


ENGINEERED_FEATURES = {
    "year_squared": lambda cars: (cars["year"] - 2010) ** 2,
    "log_km_driven": lambda cars: np.log1p(cars["km_driven"]),
    "bhp_per_liter": lambda cars: cars["max_power_numeric"].div(
        cars["engine_numeric"].where(cars["engine_numeric"] > 0) / 1000
    ),
    "brand": lambda cars: cars["name"].str.lower().str.split().str[0].fillna("unknown"),
    "model_family": lambda cars: (
        cars["name"].str.lower().str.split().str[:2].str.join(" ").fillna("unknown")
    ),
}


def prepare_car_features(cars, *, engineered_features):
    """Convert raw listing rows to the columns expected by the fitted pipeline."""
    cars = cars.loc[:, RAW_COLUMNS].copy()
    cars["name"] = cars["name"].astype(object)
    for column in ("year", "km_driven", "seats"):
        cars[column] = pd.to_numeric(cars[column], errors="raise").astype(float)

    cars["mileage_numeric"] = parse_mileage(cars.pop("mileage"))
    cars["engine_numeric"] = parse_engine(cars.pop("engine"))
    cars["max_power_numeric"] = parse_max_power(cars.pop("max_power"))
    cars[["torque_nm", "torque_rpm"]] = parse_torque(cars.pop("torque"))

    transforms = {name: ENGINEERED_FEATURES[name] for name in engineered_features}
    return cars.assign(**transforms).drop(columns="name")
