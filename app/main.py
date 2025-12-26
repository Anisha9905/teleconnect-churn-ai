from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import json
from datetime import datetime
from pathlib import Path

# -----------------------------------
# App initialization
# -----------------------------------
app = FastAPI(
    title="TeleConnect Churn Intelligence API",
    description="Real-time customer churn prediction with monitoring and AI agent",
    version="1.0"
)

# -----------------------------------
# Paths & directories
# -----------------------------------
MODEL_PATH = Path("model/model.pkl")
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

REQUEST_LOG_FILE = LOG_DIR / "api_requests.jsonl"
STATUS_FILE = LOG_DIR / "system_status.json"

# -----------------------------------
# Load trained ML pipeline
# -----------------------------------
model = joblib.load(MODEL_PATH)

# -----------------------------------
# Input schema (API-friendly)
# -----------------------------------
class ChurnRequest(BaseModel):
    Gender: str
    Senior_Citizen: str
    Partner: str
    Dependents: str
    Tenure_Months: int
    Phone_Service: str
    Multiple_Lines: str
    Internet_Service: str
    Online_Security: str
    Online_Backup: str
    Device_Protection: str
    Tech_Support: str
    Streaming_TV: str
    Streaming_Movies: str
    Contract: str
    Paperless_Billing: str
    Payment_Method: str
    Monthly_Charges: float
    Total_Charges: float

# -----------------------------------
# Feature alignment (CRITICAL FIX)
# -----------------------------------
def align_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Align API field names with training feature names.
    Prevents ColumnTransformer crashes.
    """
    rename_map = {
        "Senior_Citizen": "Senior Citizen",
        "Tenure_Months": "Tenure Months",
        "Phone_Service": "Phone Service",
        "Multiple_Lines": "Multiple Lines",
        "Internet_Service": "Internet Service",
        "Online_Security": "Online Security",
        "Online_Backup": "Online Backup",
        "Device_Protection": "Device Protection",
        "Tech_Support": "Tech Support",
        "Streaming_TV": "Streaming TV",
        "Streaming_Movies": "Streaming Movies",
        "Paperless_Billing": "Paperless Billing",
        "Payment_Method": "Payment Method",
        "Monthly_Charges": "Monthly Charges",
        "Total_Charges": "Total Charges"
    }

    return df.rename(columns=rename_map)

# -----------------------------------
# Prediction endpoint
# -----------------------------------
@app.post("/predict-churn")
def predict_churn(request: ChurnRequest):
    # Convert request to DataFrame
    df = pd.DataFrame([request.dict()])

    # Align features to training schema
    df = align_features(df)

    # Run inference
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    response = {
        "churn_prediction": prediction,
        "churn_probability": round(probability, 4),
        "risk_level": (
            "HIGH" if probability > 0.7 else
            "MEDIUM" if probability > 0.4 else
            "LOW"
        )
    }

    # Log API request
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "input": request.dict(),
        "output": response
    }

    with open(REQUEST_LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return response

# -----------------------------------
# System health endpoint
# -----------------------------------
@app.get("/health")
def system_health():
    # Load system status (written by agent)
    if STATUS_FILE.exists():
        with open(STATUS_FILE) as f:
            status = json.load(f)
    else:
        status = {
            "model_status": "ACTIVE",
            "last_drift_action": "UNKNOWN"
        }

    # Count processed requests
    status["requests_processed"] = (
        sum(1 for _ in open(REQUEST_LOG_FILE))
        if REQUEST_LOG_FILE.exists()
        else 0
    )

    return status
