'''CLI for test model localy on terminal'''

import sys
from pathlib import Path

import joblib

# مسیر اصلی پروژه
PROJECT_ROOT = Path(__file__).resolve().parent

# اضافه کردن پوشه src برای پیدا کردن پکیج پروژه
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from atramart_shipping.predict import predict_real_cost

# بارگذاری مدل ذخیره‌شده
model_path = PROJECT_ROOT / "models" / "trained" / "real_cost_pipeline.joblib"

def get_positive_int(prompt):
    while True:
        try:
            value = int(input(prompt))

            if value <= 0:
                print("عدد باید بزرگ‌تر از صفر باشد.")
                continue

            return value

        except ValueError:
            print("لطفاً یک عدد صحیح وارد کن.")
            
def get_choice(prompt, choices):
    while True:
        value = input(prompt).strip()

        if value in choices:
            return value

        print(f"گزینه نامعتبر است. گزینه‌های مجاز: {choices}")
        
def get_destination_zone(destination_city):
    if destination_city != "Tehran":
        return None

    while True:
        value = input(
            "شماره منطقه تهران (1 تا 22): "
        ).strip()

        try:
            zone = int(value)

            if 1 <= zone <= 22:
                return zone

            print("شماره منطقه باید بین 1 تا 22 باشد.")

        except ValueError:
            print("لطفاً شماره منطقه را به‌صورت عدد وارد کن.")

def get_order_input():
    print("\n--- ثبت سفارش جدید ---")

    weight = get_positive_int("وزن بسته به گرم: ")
    items_count = get_positive_int("تعداد کالاها: ")
    base_city = input("شهر مبدا: ").strip()
    destination_city = input("شهر مقصد: ").strip()

    destination_region = input(
        "منطقه مقصد (در صورت وجود): "
    ).strip()

    if destination_region == "":
        destination_region = None

    destination_zone = get_destination_zone(
        destination_city
    )

    product_category = input("دسته‌بندی کالا: ").strip()
    shipping_date = input(
        "تاریخ ارسال (مثلاً 2026-11-30): "
    ).strip()

    package_count = get_positive_int("تعداد بسته‌ها: ")

    carrier_name = get_choice(
        "شرکت حمل (Post/Tipax/Cargo/Courier): ",
        ["Post", "Tipax", "Cargo", "Courier"]
    )

    service_type = get_choice(
        "نوع سرویس (Normal/Express/Special): ",
        ["Normal", "Express", "Special"]
    )

    order_data = {
        "weight": weight,
        "items_count": items_count,
        "base_city": base_city,
        "destination_city": destination_city,
        "destination_region": destination_region,
        "destination_zone": destination_zone,
        "product_category": product_category,
        "shipping_date": shipping_date,
        "package_count": package_count,
        "carrier_name": carrier_name,
        "service_type": service_type,
    }

    return order_data

order_data = get_order_input()
model = joblib.load(model_path)

predicted_real_cost = predict_real_cost(
    order_data,
    model
)

print("\n--- نتیجه پیش‌بینی ---")
print(f"هزینه واقعی تخمینی ارسال: {predicted_real_cost:,.0f}")