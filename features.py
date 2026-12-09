"""Nazwy kolumn i cechy pochodne, wspólne dla notebooka i aplikacji.

Potok modelu wywołuje add_physics_features, a pickle zapisuje tylko odwołanie do tej funkcji
(nazwę modułu i funkcji). Dlatego funkcja musi leżeć w module, który aplikacja może
zaimportować, a nie w notebooku.
"""

import numpy as np
import pandas as pd

# Nazwy kolumn z pliku CSV i krótkie nazwy używane w kodzie.
COLUMN_NAMES = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}
TARGET = "machine_failure"
PRODUCT_TYPES = ["L", "M", "H"]
NUMERIC_FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
# Wejścia modelu to tylko parametry przebiegu. Flagi trybów awarii (twf ... rnf) opisują
# samą awarię, więc w chwili predykcji nie są znane.
INPUT_FEATURES = ["type"] + NUMERIC_FEATURES
DERIVED_FEATURES = ["temp_diff_k", "power_w", "strain_min_nm"]


def compute_derived(X):
    """Wielkości fizyczne liczone z wejść, więc znane także w chwili predykcji.

    temp_diff_k   = temperatura procesu - temperatura powietrza (odprowadzanie ciepła)
    power_w       = moment [Nm] * prędkość kątowa [rad/s] = moment * rpm * 2 * pi / 60
    strain_min_nm = zużycie narzędzia [min] * moment [Nm] (przeciążenie narzędzia)
    """
    return pd.DataFrame(
        {
            "temp_diff_k": X["process_temp_k"] - X["air_temp_k"],
            "power_w": X["torque_nm"] * X["rotational_speed_rpm"] * 2 * np.pi / 60,
            "strain_min_nm": X["tool_wear_min"] * X["torque_nm"],
        },
        index=X.index,
    )


def add_physics_features(X):
    """Pierwszy krok potoku modelu: sześć wejść i trzy cechy pochodne.

    Inne kolumny (identyfikatory, flagi awarii) są odrzucane, więc nie trafią do modelu.
    """
    inputs = X[INPUT_FEATURES]
    return pd.concat([inputs, compute_derived(inputs)], axis=1)
