import sys
from pathlib import Path
import pytest

project_root = Path.cwd().parent

sys.path.append(
    str(project_root / "src")
)

from atramart_shipping.predict import (
    prepare_order_features,
    predict_real_cost,
    validate_order,
)


def test_prepare_order_features():
    order = {
        "weight": 2500,
        "items_count": 2,
        "base_city": "Tehran",
        "destination_city": "Shiraz",
        "destination_region": None,
        "product_category": "Laptop",
        "shipping_date": "2026-11-30",
        "package_count": 1,
        "carrier_name": "Tipax",
        "service_type": "Normal"
    }

    result = prepare_order_features(order)

    assert "shipping_date" not in result.columns
    assert "shipping_month" in result.columns
    assert "shipping_dayofweek" in result.columns
    assert "shipping_is_weekend" in result.columns

    assert result.loc[0, "shipping_month"] == 11
    assert result.loc[0, "shipping_dayofweek"] == 0
    assert result.loc[0, "shipping_is_weekend"] == 0
    

class FakeModel:
    def predict(self, X):
        return [12345.0]


def test_predict_real_cost_returns_float():
    order = {
        "weight": 2500,
        "items_count": 2,
        "base_city": "Tehran",
        "destination_city": "Shiraz",
        "destination_region": None,
        "product_category": "Laptop",
        "shipping_date": "2026-11-30",
        "package_count": 1,
        "carrier_name": "Tipax",
        "service_type": "Normal"
    }

    model = FakeModel()

    result = predict_real_cost(order, model)

    assert isinstance(result, float)
    assert result == 12345.0
    
def test_validate_order_rejects_negative_weight():
    order = {
        "weight": -100,
        "items_count": 1,
        "base_city": "Tehran",
        "destination_city": "Shiraz",
        "product_category": "Laptop",
        "shipping_date": "2026-11-30",
        "package_count": 1,
        "carrier_name": "Tipax",
        "service_type": "Normal",
    }

    with pytest.raises(ValueError):
        validate_order(order)

