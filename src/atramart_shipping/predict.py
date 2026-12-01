import pandas as pd


def validate_order(order_data):
    required_fields = [
        "weight",
        "items_count",
        "base_city",
        "destination_city",
        "destination_region",
        "destination_zone",
        "product_category",
        "shipping_date",
        "package_count",
        "carrier_name",
        "service_type",
    ]

    for field in required_fields:
        if field not in order_data:
            raise ValueError(f"Missing required field: {field}")

    if order_data["weight"] is None or order_data["weight"] <= 0:
        raise ValueError("weight must be greater than zero")

    if order_data["items_count"] is None or order_data["items_count"] <= 0:
        raise ValueError("items_count must be greater than zero")

    if order_data["package_count"] is None or order_data["package_count"] <= 0:
        raise ValueError("package_count must be greater than zero")

    # Zone is required for Tehran delivery, but may be empty for other cities.
    if order_data["destination_city"] == "Tehran":
        zone = order_data["destination_zone"]
        if zone is None or pd.isna(zone) or not str(zone).strip():
            raise ValueError("destination_zone is required for Tehran deliveries")
        try:
            zone_number = int(zone)
        except (TypeError, ValueError):
            raise ValueError("destination_zone must be an integer from 1 to 22")
        if not 1 <= zone_number <= 22:
            raise ValueError("destination_zone must be between 1 and 22")


def prepare_order_features(order_data):
    validate_order(order_data)

    order_df = pd.DataFrame([order_data])
    order_df["shipping_date"] = pd.to_datetime(order_df["shipping_date"])
    order_df["shipping_month"] = order_df["shipping_date"].dt.month
    order_df["shipping_dayofweek"] = order_df["shipping_date"].dt.dayofweek
    order_df["shipping_is_weekend"] = (
        order_df["shipping_dayofweek"].isin([4, 5]).astype(int)
    )
    order_df = order_df.drop(columns=["shipping_date"])

    # Treat district number as categorical, not as a continuous quantity.
    order_df["destination_zone"] = order_df["destination_zone"].map(
        lambda value: "ثبت نشده"
        if pd.isna(value)
        else str(int(value))
    )

    return order_df


def predict_real_cost(order_data, model):
    order_df = prepare_order_features(order_data)
    prediction = model.predict(order_df)
    return float(prediction[0])
