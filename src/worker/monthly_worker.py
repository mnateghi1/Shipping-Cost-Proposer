"""
Monthly CSV-based training worker for Practical-AI-Delivery-Cost.

این فایل وظیفه‌ی آموزش ماهانه‌ی مدل را دارد.

مراحل اصلی:
1. خواندن دیتاست اصلی و سفارش‌های جدید
2. اعتبارسنجی و پاک‌سازی داده‌ها
3. ساخت ویژگی‌های مدل
4. آموزش مدل کاندید
5. ارزیابی مدل کاندید
6. مقایسه با مدل فعلی
7. ذخیره‌ی نسخه‌ی جدید مدل
8. ارتقای مدل فعال در صورت بهتر بودن

مسیر فایل در پروژه:
src/worker/monthly_worker.py

اجرای دستی:
python src/worker/monthly_worker.py
"""

from __future__ import annotations

import os
import re
import json
import logging

from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv, set_key

# joblib برای ذخیره و بارگذاری مدل آموزش‌دیده
import joblib

# numpy برای محاسبات عددی
import numpy as np

# pandas برای خواندن و پردازش CSV
import pandas as pd

# ابزارهای ساخت پیش‌پردازش و Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# مدل رگرسیون خطی
from sklearn.linear_model import LinearRegression

# معیارهای ارزیابی مدل
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# تبدیل ویژگی‌های دسته‌ای به عددی
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 2. تعیین مسیر اصلی پروژه
# ============================================================

# اگر متغیر محیطی PROJECT_ROOT تعریف شده باشد،
# از مسیر موجود در آن استفاده می‌کنیم.
#
# در غیر این صورت، مسیر پروژه از محل همین فایل محاسبه می‌شود.
#
# فایل Worker در src/worker قرار دارد؛ بنابراین parents[2]
# مسیر ریشه‌ی پروژه را مشخص می‌کند.

PROJECT_ROOT = Path(
    os.getenv(
        "PROJECT_ROOT",
        Path(__file__).resolve().parents[2]
    )
).resolve()

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


# ============================================================
# 3. تعریف مسیر فایل‌ها و پوشه‌های پروژه
# ============================================================

# پوشه‌ی دیتاست‌های خام
DATA_DIR = PROJECT_ROOT / "data" / "raw"

# دیتاست اصلی که تمام سفارش‌های معتبر در آن نگهداری می‌شوند
MASTER_CSV = DATA_DIR / "atramart_random_shipping_dataset.csv"

# فایل سفارش‌های جدید که به‌صورت ماهانه وارد Worker می‌شود
INCOMING_CSV = DATA_DIR / "incoming_orders.csv"

# پوشه‌ی نگهداری نسخه‌های مختلف مدل
MODEL_DIR = PROJECT_ROOT / "models" / "trained"

# فایل مشخص‌کننده‌ی نسخه‌ی فعال مدل
#
# مثال محتوای فایل:
# v1.0.2
#
# API از این فایل برای پیدا کردن مدل فعال استفاده می‌کند.
VERSION_FILE = PROJECT_ROOT / ".env"

# پوشه‌ی ذخیره‌ی گزارش‌ها و فایل‌های Metrics
LOG_DIR = PROJECT_ROOT / "logs" / "worker"


# ============================================================
# 4. تعریف ستون‌های دیتاست
# ============================================================

# ستون شناسه‌ی سفارش
ID_COL = "order_id"

# ستون هدف مدل؛ مدلی که آموزش می‌دهیم باید این مقدار را پیش‌بینی کند
TARGET = "real_cost"

# این ستون‌ها نباید به‌عنوان ویژگی ورودی مدل استفاده شوند
#
# order_id:
# شناسه‌ی سفارش است و معمولاً اطلاعات مفیدی برای پیش‌بینی ندارد.
#
# shipping_cost:
# هزینه‌ی اعلام‌شده‌ی ارسال است و در طراحی فعلی به مدل داده نمی‌شود.
#
# real_cost:
# همان مقدار هدف است و نباید وارد X شود.
DROP_COLS = [
    ID_COL,
    "shipping_cost",
    TARGET,
]


# تمام ستون‌هایی که وجودشان در CSV ضروری است
REQUIRED = [
    ID_COL,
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
    "shipping_cost",
    TARGET,
]


# ویژگی‌هایی که باید عددی باشند
NUMERIC = [
    "weight",
    "items_count",
    "package_count",
    "shipping_month",
    "shipping_dayofweek",
    "shipping_is_weekend",
]


# ویژگی‌هایی که ماهیت دسته‌ای یا متنی دارند
CATEGORICAL = [
    "base_city",
    "destination_city",
    "destination_region",
    "destination_zone",
    "product_category",
    "carrier_name",
    "service_type",
]


# ============================================================
# 5. تنظیم سیستم Logging
# ============================================================

def configure_logging() -> Path:
    """
    تنظیم گزارش‌گیری Worker.

    گزارش‌ها هم در فایل ذخیره می‌شوند
    و هم در ترمینال نمایش داده می‌شوند.

    خروجی:
        مسیر فایل Log ساخته‌شده
    """

    # اگر پوشه‌ی Log وجود نداشته باشد، آن را ایجاد می‌کنیم
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # برای هر اجرا یک فایل Log جداگانه می‌سازیم
    log_path = LOG_DIR / (
        f"monthly_worker_{datetime.now():%Y%m%d_%H%M%S}.log"
    )

    # تنظیم نحوه‌ی ثبت گزارش‌ها
    logging.basicConfig(
        # سطح INFO به معنی ثبت پیام‌های اطلاعاتی و خطاهاست
        level=logging.INFO,

        # قالب نمایش هر پیام
        format="%(asctime)s | %(levelname)s | %(message)s",

        # گزارش‌ها در فایل و ترمینال ثبت می‌شوند
        handlers=[
            logging.FileHandler(
                log_path,
                encoding="utf-8"
            ),
            logging.StreamHandler(),
        ],
    )

    return log_path


# ============================================================
# 6. اعتبارسنجی و پاک‌سازی دیتاست
# ============================================================

def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    بررسی صحت دیتاست و حذف رکوردهای نامعتبر.

    ورودی:
        df: دیتافریم خام

    خروجی:
        دیتافریم پاک‌سازی‌شده
    """

    # بررسی وجود ستون‌های ضروری
    missing = [
        c for c in REQUIRED
        if c not in df.columns
    ]

    # اگر ستونی وجود نداشته باشد، آموزش را متوقف می‌کنیم
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}"
        )

    # برای جلوگیری از تغییر دیتافریم اصلی، یک کپی می‌گیریم
    df = df.copy()

    # تبدیل ستون تاریخ به نوع datetime
    # مقادیر نامعتبر به NaT تبدیل می‌شوند
    df["shipping_date"] = pd.to_datetime(
        df["shipping_date"],
        errors="coerce"
    )

    # تبدیل ستون هزینه‌ی واقعی به عدد
    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    # تبدیل ویژگی‌های عددی به عدد
    df["weight"] = pd.to_numeric(
        df["weight"],
        errors="coerce"
    )

    df["items_count"] = pd.to_numeric(
        df["items_count"],
        errors="coerce"
    )

    df["package_count"] = pd.to_numeric(
        df["package_count"],
        errors="coerce"
    )

    # حذف رکوردهایی که اطلاعات ضروری آن‌ها خالی است
    df = df.dropna(
        subset=[
            ID_COL,
            TARGET,
            "shipping_date",
            "weight",
            "items_count",
            "package_count",
        ]
    )

    # حذف داده‌های غیرمنطقی:
    # هزینه‌ی واقعی نباید منفی باشد
    # وزن، تعداد کالا و تعداد بسته باید مثبت باشند
    df = df[
        (df[TARGET] >= 0)
        & (df["weight"] > 0)
        & (df["items_count"] > 0)
        & (df["package_count"] > 0)
    ]

    # حذف سفارش‌های تکراری
    # اگر order_id تکراری باشد، آخرین رکورد نگه داشته می‌شود
    df = df.drop_duplicates(
        subset=[ID_COL],
        keep="last"
    )

    return df


# ============================================================
# 7. خواندن دیتاست و اضافه کردن سفارش‌های جدید
# ============================================================

def load_and_update_master() -> tuple[pd.DataFrame, int]:
    """
    دیتاست اصلی را می‌خواند و در صورت وجود،
    سفارش‌های جدید را به آن اضافه می‌کند.

    خروجی:
        دیتافریم نهایی
        تعداد سفارش‌های جدید اضافه‌شده
    """

    # دیتاست اصلی باید از قبل وجود داشته باشد
    if not MASTER_CSV.exists():
        raise FileNotFoundError(
            f"Master dataset not found: {MASTER_CSV}"
        )

    # خواندن دیتاست اصلی
    master = pd.read_csv(MASTER_CSV)

    # اگر فایل سفارش‌های جدید وجود داشته باشد،
    # آن را وارد دیتاست اصلی می‌کنیم
    if INCOMING_CSV.exists():

        # خواندن سفارش‌های جدید
        incoming = pd.read_csv(INCOMING_CSV)

        # ترکیب دیتاست قبلی و داده‌های جدید
        combined = pd.concat(
            [master, incoming],
            ignore_index=True
        )

        # اعتبارسنجی کل دیتاست ترکیبی
        combined = validate_dataset(combined)

        # محاسبه‌ی تعداد رکوردهای جدید معتبر
        # این مقدار با تعداد رکوردهای معتبر دیتاست قبلی مقایسه می‌شود
        added = max(
            0,
            len(combined) - len(validate_dataset(master))
        )

        # ----------------------------------------------------
        # ذخیره‌ی امن دیتاست اصلی
        # ----------------------------------------------------

        # ابتدا داده‌ها را در فایل موقت ذخیره می‌کنیم
        temp_path = MASTER_CSV.with_suffix(".tmp.csv")

        combined.to_csv(
            temp_path,
            index=False,
            encoding="utf-8-sig"
        )

        # سپس فایل موقت را جایگزین فایل اصلی می‌کنیم
        temp_path.replace(MASTER_CSV)

        # ----------------------------------------------------
        # آرشیو کردن فایل سفارش‌های جدید
        # ----------------------------------------------------

        # فایل ورودی را تغییر نام می‌دهیم تا دوباره وارد نشود
        consumed = INCOMING_CSV.with_name(
            f"incoming_orders_consumed_{datetime.now():%Y%m%d_%H%M%S}.csv"
        )

        INCOMING_CSV.replace(consumed)

        # ثبت تعداد رکوردهای واردشده در Log
        logging.info(
            "Imported %s new valid rows; archived incoming file to %s",
            added,
            consumed.name,
        )

        return combined, added

    # اگر فایل ورودی جدید وجود نداشته باشد،
    # فقط دیتاست اصلی را اعتبارسنجی می‌کنیم
    return validate_dataset(master), 0


# ============================================================
# 8. ساخت ویژگی‌های ورودی مدل
# ============================================================

def make_features(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """
    تبدیل دیتاست خام به ویژگی‌های مدل.

    خروجی:
        X: ویژگی‌های ورودی مدل
        y: مقدار هدف یعنی real_cost
    """

    # یک کپی از دیتاست می‌گیریم
    data = df.copy()

    # استخراج ماه از تاریخ ارسال
    data["shipping_month"] = (
        data["shipping_date"].dt.month
    )

    # استخراج روز هفته از تاریخ ارسال
    data["shipping_dayofweek"] = (
        data["shipping_date"].dt.dayofweek
    )

    # تعیین آخر هفته
    # در منطق فعلی پروژه، روزهای 4 و 5 آخر هفته هستند
    data["shipping_is_weekend"] = (
        data["shipping_dayofweek"]
        .isin([4, 5])
        .astype(int)
    )

    # آماده‌سازی destination_zone
    #
    # اگر مقدار خالی باشد، "ثبت نشده" قرار می‌گیرد.
    # اگر مقدار عددی باشد، به رشته تبدیل می‌شود.
    data["destination_zone"] = data[
        "destination_zone"
    ].map(
        lambda v: "ثبت نشده"
        if pd.isna(v) or str(v).strip() == ""
        else str(int(float(v)))
    )

    # حذف ستون‌هایی که نباید وارد مدل شوند
    # shipping_date نیز حذف می‌شود، چون ویژگی‌های تاریخ را استخراج کردیم
    X = data.drop(
        columns=[
            c for c in DROP_COLS + ["shipping_date"]
            if c in data.columns
        ]
    )

    # مرتب‌سازی ویژگی‌ها با ترتیب ثابت
    # این ترتیب باید با منطق predict.py هماهنگ باشد
    X = X[NUMERIC + CATEGORICAL]

    # مقدار هدف مدل
    y = data[TARGET].astype(float)

    return X, y


# ============================================================
# 9. ساخت Pipeline مدل یادگیری ماشین
# ============================================================

def build_pipeline() -> Pipeline:
    """
    ساخت Pipeline شامل:
    1. جایگزینی مقادیر خالی
    2. تبدیل ویژگی‌های دسته‌ای
    3. آموزش Linear Regression
    """

    # --------------------------------------------------------
    # پیش‌پردازش ویژگی‌های عددی
    # --------------------------------------------------------

    # مقادیر خالی عددی با میانه‌ی همان ستون جایگزین می‌شوند
    numeric_pipe = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    # --------------------------------------------------------
    # پیش‌پردازش ویژگی‌های دسته‌ای
    # --------------------------------------------------------

    categorical_pipe = Pipeline([
        # جایگزینی مقدارهای خالی با پرتکرارترین مقدار
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        # تبدیل مقادیر متنی به ستون‌های عددی
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    # --------------------------------------------------------
    # اتصال پیش‌پردازش عددی و دسته‌ای
    # --------------------------------------------------------

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipe,
            NUMERIC
        ),
        (
            "categorical",
            categorical_pipe,
            CATEGORICAL
        ),
    ])

    # --------------------------------------------------------
    # Pipeline نهایی
    # --------------------------------------------------------

    # ابتدا داده‌ها پیش‌پردازش می‌شوند
    # سپس مدل LinearRegression آموزش داده می‌شود
    return Pipeline([
        (
            "preprocessing",
            preprocessor
        ),
        (
            "model",
            LinearRegression()
        ),
    ])


# ============================================================
# 10. ساخت شماره‌ی نسخه‌ی بعدی مدل
# ============================================================

def get_next_model_version() -> str:
    """
    پیدا کردن آخرین نسخه‌ی ذخیره‌شده و ساخت نسخه‌ی بعدی.

    مثال:
        v1.0.0 -> v1.0.1
        v1.0.1 -> v1.0.2

    اگر هیچ نسخه‌ای وجود نداشته باشد:
        v1.0.0
    """

    # اطمینان از وجود پوشه‌ی مدل‌ها
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # فهرست نسخه‌های پیدا‌شده
    versions = []

    # بررسی تمام پوشه‌های داخل MODEL_DIR
    for path in MODEL_DIR.iterdir():

        # فقط پوشه‌ها بررسی می‌شوند
        if not path.is_dir():
            continue

        # شناسایی نسخه‌هایی با فرمت vMAJOR.MINOR.PATCH
        match = re.fullmatch(
            r"v(\d+)\.(\d+)\.(\d+)",
            path.name,
        )

        # اگر نام پوشه فرمت نسخه داشته باشد،
        # سه بخش نسخه را استخراج می‌کنیم
        if match:
            major, minor, patch = map(
                int,
                match.groups()
            )

            versions.append(
                (major, minor, patch)
            )

    # اگر هنوز نسخه‌ای ذخیره نشده باشد،
    # اولین نسخه را v1.0.0 قرار می‌دهیم
    if not versions:
        return "v1.0.0"

    # پیدا کردن بزرگ‌ترین نسخه
    latest = max(versions)

    major, minor, patch = latest

    # افزایش شماره‌ی Patch برای نسخه‌ی بعدی
    return f"v{major}.{minor}.{patch + 1}"


# ============================================================
# 11. تابع اصلی Worker
# ============================================================

def main() -> int:
    """
    اجرای کامل فرآیند ماهانه‌ی آموزش مدل.

    خروجی:
        0 = اجرای موفق
        1 = اجرای ناموفق
    """

    # فعال کردن سیستم Logging
    log_path = configure_logging()

    # ثبت زمان شروع اجرا با timezone UTC
    started = datetime.now(timezone.utc)

    logging.info(
        "Monthly CSV worker started. Project root: %s",
        PROJECT_ROOT,
    )

    try:

        # ----------------------------------------------------
        # مرحله‌ی اول: بارگذاری و به‌روزرسانی دیتاست
        # ----------------------------------------------------

        df, added_rows = load_and_update_master()

        # حداقل تعداد رکورد لازم برای آموزش
        if len(df) < 10:
            raise ValueError(
                f"Not enough valid rows to train: {len(df)}"
            )

        # مرتب کردن داده‌ها براساس تاریخ ارسال
        df = df.sort_values(
            "shipping_date"
        ).reset_index(drop=True)

        # ساخت X و y
        X, y = make_features(df)

        # ----------------------------------------------------
        # مرحله‌ی دوم: تقسیم داده به Train و Validation
        # ----------------------------------------------------

        # 80 درصد داده‌ها برای آموزش
        # 20 درصد جدیدتر برای ارزیابی
        split = max(
            int(len(df) * 0.8),
            1
        )

        # بررسی اینکه هر دو بخش تعداد کافی رکورد داشته باشند
        if len(df) - split < 2 or split < 5:
            raise ValueError(
                "Not enough rows for chronological train/validation split"
            )

        # داده‌های آموزش
        X_train = X.iloc[:split]
        y_train = y.iloc[:split]

        # داده‌های ارزیابی
        X_valid = X.iloc[split:]
        y_valid = y.iloc[split:]

        # ----------------------------------------------------
        # مرحله‌ی سوم: آموزش مدل کاندید
        # ----------------------------------------------------

        # ساخت Pipeline جدید
        candidate = build_pipeline()

        # آموزش مدل روی داده‌های Train
        candidate.fit(
            X_train,
            y_train
        )

        # پیش‌بینی روی داده‌های Validation
        pred = candidate.predict(X_valid)

        # ----------------------------------------------------
        # مرحله‌ی چهارم: محاسبه‌ی معیارهای ارزیابی
        # ----------------------------------------------------

        # میانگین قدر مطلق خطا
        # معیار اصلی مقایسه‌ی مدل‌ها
        mae = float(
            mean_absolute_error(
                y_valid,
                pred
            )
        )

        # ریشه‌ی میانگین مربعات خطا
        rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_valid,
                    pred
                )
            )
        )

        # ضریب تعیین
        r2 = float(
            r2_score(
                y_valid,
                pred
            )
        )

        # ----------------------------------------------------
        # مرحله‌ی پنجم: ارزیابی مدل فعلی
        # ----------------------------------------------------

        # نسخه و MAE مدل فعال
        current_version = None
        current_mae = None

        # اگر فایل .env وجود داشته باشد،
        # یعنی مدل production قبلاً انتخاب شده است
        if VERSION_FILE.exists():

            # خواندن نام نسخه‌ی فعال
            current_version = os.getenv("ACTIVE_MODEL_FOLDER")

            # اگر فایل خالی باشد، Worker متوقف می‌شود
            if not current_version:
                raise ValueError(
                    "ACTIVE_MODEL_FOLDER is not configured in .env"
                )

            # ساخت مسیر مدل فعال
            current_model_path = (
                MODEL_DIR
                / current_version
                / "real_cost_pipeline.joblib"
            )

            # بررسی وجود فایل مدل فعال
            if not current_model_path.exists():
                raise FileNotFoundError(
                    f"Current production model not found: {current_model_path}"
                )

            # بارگذاری مدل فعلی
            current_model = joblib.load(
                current_model_path
            )

            # پیش‌بینی مدل فعلی روی همان Validation
            current_pred = current_model.predict(
                X_valid
            )

            # محاسبه‌ی MAE مدل فعلی
            current_mae = float(
                mean_absolute_error(
                    y_valid,
                    current_pred
                )
            )

            # مدل جدید فقط زمانی بهتر است که MAE کمتری داشته باشد
            promote = mae < current_mae

            # ثبت نتیجه‌ی مقایسه در Log
            logging.info(
                "Current model version: %s | Current MAE: %.4f",
                current_version,
                current_mae,
            )

            logging.info(
                "Candidate MAE: %.4f | Promote: %s",
                mae,
                promote,
            )

        else:

            # ------------------------------------------------
            # اگر اولین مدل پروژه باشد
            # ------------------------------------------------

            # ساخت baseline:
            # این مدل ساده همیشه میانه‌ی y_train را پیش‌بینی می‌کند
            baseline_pred = np.full(
                len(y_valid),
                float(y_train.median())
            )

            # محاسبه‌ی خطای baseline
            baseline_mae = float(
                mean_absolute_error(
                    y_valid,
                    baseline_pred
                )
            )

            # مدل کاندید باید از baseline بهتر باشد
            promote = mae < baseline_mae

            logging.info(
                "No current model found. Baseline MAE: %.4f",
                baseline_mae,
            )

        # ----------------------------------------------------
        # مرحله‌ی ششم: جمع‌آوری Metrics
        # ----------------------------------------------------

        # تمام نتایج مهم این اجرا در یک دیکشنری قرار می‌گیرند
        metrics = {
            "run_started_utc": started.isoformat(),

            # تعداد کل رکوردهای دیتاست
            "rows": int(len(df)),

            # تعداد سفارش‌های جدید واردشده
            "new_rows_imported": int(added_rows),

            # تعداد رکوردهای Train
            "train_rows": int(len(X_train)),

            # تعداد رکوردهای Validation
            "validation_rows": int(len(X_valid)),

            # معیارهای مدل کاندید
            "candidate_validation_mae": mae,
            "candidate_validation_rmse": rmse,
            "candidate_validation_r2": r2,

            # اطلاعات مدل فعلی
            "current_model_version": current_version,
            "current_model_validation_mae": current_mae,

            # آیا مدل جدید ارتقا پیدا می‌کند؟
            "promoted": bool(promote),
        }

        # ----------------------------------------------------
        # مرحله‌ی هفتم: ساخت نسخه‌ی جدید مدل
        # ----------------------------------------------------

        # اطمینان از وجود پوشه‌ی مدل‌ها
        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # دریافت شماره‌ی نسخه‌ی بعدی
        version = get_next_model_version()

        # ساخت پوشه‌ی مخصوص این نسخه
        version_dir = MODEL_DIR / version

        version_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        # مسیر فایل مدل در پوشه‌ی نسخه
        version_model_path = (
            version_dir
            / "real_cost_pipeline.joblib"
        )

        # ----------------------------------------------------
        # مرحله‌ی هشتم: آموزش نهایی روی تمام داده‌ها
        # ----------------------------------------------------

        # مدل قبلی فقط روی 80 درصد داده آموزش دیده بود.
        # برای ذخیره‌ی مدل نهایی، از تمام داده‌های موجود استفاده می‌کنیم.
        final_model = build_pipeline()

        final_model.fit(
            X,
            y
        )

        # ذخیره‌ی مدل در پوشه‌ی نسخه‌ی خودش
        joblib.dump(
            final_model,
            version_model_path
        )

        logging.info(
            "Candidate model saved: %s",
            version_model_path,
        )

        # ----------------------------------------------------
        # مرحله‌ی نهم: ارتقای مدل فعال
        # ----------------------------------------------------

        # اگر مدل جدید بهتر باشد، .env را تغییر می‌دهیم
        if promote:
            set_key(
                str(ENV_FILE),
                "ACTIVE_MODEL_FOLDER",
                version,
            )

            logging.info(
                "Active model updated to %s",
                version,
            )

        else:

            # اگر مدل جدید بهتر نباشد،
            # مدل فعال قبلی حفظ می‌شود
            logging.warning(
                "Candidate was not promoted. Current production model remains: %s",
                current_version,
            )

        # ----------------------------------------------------
        # مرحله‌ی دهم: ذخیره‌ی Metrics در فایل JSON
        # ----------------------------------------------------

        # ساخت مسیر فایل Metrics
        metrics_path = LOG_DIR / (
            f"metrics_{datetime.now():%Y%m%d_%H%M%S}.json"
        )

        # ذخیره‌ی Metrics با پشتیبانی از متن فارسی
        metrics_path.write_text(
            json.dumps(
                metrics,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        # نمایش Metrics در Log
        logging.info(
            "Metrics: %s",
            metrics
        )

        logging.info(
            "Metrics saved: %s",
            metrics_path
        )

        # اعلام موفقیت اجرای Worker
        logging.info(
            "Worker completed successfully"
        )

        return 0

    # --------------------------------------------------------
    # مدیریت خطاهای Worker
    # --------------------------------------------------------

    except Exception:

        # ثبت خطا همراه با جزئیات Stack Trace
        logging.exception(
            "Monthly worker failed; production model was not intentionally replaced"
        )

        # کد خروج 1 یعنی اجرای Worker ناموفق بوده است
        return 1


# ============================================================
# 12. نقطه‌ی شروع اجرای فایل
# ============================================================

# این شرط باعث می‌شود main فقط زمانی اجرا شود
# که این فایل مستقیماً اجرا شده باشد.
#
# مثال:
# python src/worker/monthly_worker.py

if __name__ == "__main__":
    raise SystemExit(main())