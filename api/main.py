from pathlib import Path
import sys

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fastapi import Depends
# from fastapi.security import OAuth2PasswordBearer
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials


# مسیر پوشه src را به Python معرفی می‌کنیم
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from atramart_shipping.predict import predict_real_cost
from atramart_shipping.security import verify_access_token


# مسیر مدل ذخیره‌شده
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "trained"
    / "real_cost_pipeline.joblib"
)


# مدل فقط یک بار هنگام راه‌اندازی API بارگذاری می‌شود
loaded_model = joblib.load(MODEL_PATH)


# ساخت برنامه FastAPI
app = FastAPI(
    title="Atramart Shipping Cost API",
    description="API for predicting actual shipping cost",
    version="1.0.0",
)

# bearer token define
# oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")
bearer_scheme = HTTPBearer(auto_error=False)

# def get_current_user(token: str = Depends(oauth2_scheme)):
#     try:
#         payload = verify_access_token(token)

#     except ValueError:
#         raise HTTPException(
#             status_code=401,
#             detail="Invalid or expired token",
#             headers={"WWW-Authenticate": "Bearer"},
#         )

#     return payload

def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials

    try:
        payload = verify_access_token(token)

    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return payload

def require_customer_or_admin(
    current_user: dict = Depends(get_current_user),
):
    role = current_user.get("role")

    if role not in {"customer", "admin"}:
        raise HTTPException(
            status_code=403,
            detail="You do not have permission to access this resource",
        )

    return current_user

# ساختار اطلاعاتی که سایت باید ارسال کند
class OrderInput(BaseModel):
    weight: int = Field(gt=0)
    items_count: int = Field(gt=0)

    base_city: str
    destination_city: str
    destination_region: str | None = None
    destination_zone: int | None = Field(
        default=None,
        ge=1,
        le=22,
    )

    product_category: str
    shipping_date: str

    package_count: int = Field(gt=0)
    carrier_name: str
    service_type: str


@app.get("/")
def home():
    return {
        "message": "Atramart Shipping Cost API is running"
    }


# api for create predicted real cost
@app.post("/predict-real-cost")
def predict_cost(
    order: OrderInput,
    current_user: dict = Depends(require_customer_or_admin),
):

    order_data = order.model_dump()

    # برای مقصد تهران باید شماره منطقه مشخص باشد
    if order.destination_city.strip().lower() == "tehran":
        if order.destination_zone is None:
            raise HTTPException(
                status_code=422,
                detail="destination_zone is required for Tehran",
            )

    try:
        predicted_cost = predict_real_cost(
            order_data,
            loaded_model,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    return {
        "predicted_real_cost": round(predicted_cost, 2)
    }


# مشاهده کاربر فعلی
@app.get("/auth/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return {
        "user_id": current_user["sub"],
        "role": current_user.get("role"),
    }
