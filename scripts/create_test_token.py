'''this script is for local test'''

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from atramart_shipping.security import create_access_token


token = create_access_token(
    data={
        "sub": "test_user_001",
        "role": "customer", # example: customer
    }
)

print(token)