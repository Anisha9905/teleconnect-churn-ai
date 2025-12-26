import pandas as pd
from pathlib import Path

# -------------------------------
# Load data
# -------------------------------
DATA_PATH = Path("data/Telco_customer_churn.xlsx")

def load_data(path: Path) -> pd.DataFrame:
    return pd.read_excel(path)

df = load_data(DATA_PATH)
print("Dataset shape:", df.shape)
print(df.head())

# -------------------------------
# Drop unwanted / leakage columns
# -------------------------------
DROP_COLUMNS = [
    "CustomerID",
    "Churn Score",
    "Churn Reason",
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Churn Label",
    "CLTV"
]

df = df.drop(columns=DROP_COLUMNS)

# -------------------------------
# Define numeric columns FIRST
# -------------------------------
NUMERIC_COLUMNS = [
    "Tenure Months",
    "Monthly Charges",
    "Total Charges"
]

# -------------------------------
# Clean numeric columns (CRITICAL)
# -------------------------------
for col in NUMERIC_COLUMNS:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(
    df[NUMERIC_COLUMNS].median()
)

# -------------------------------
# Separate features & target
# -------------------------------
TARGET_COLUMN = "Churn Value"

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# -------------------------------
# Feature typing (AFTER cleaning)
# -------------------------------
numerical_features = NUMERIC_COLUMNS
categorical_features = [
    col for col in X.columns if col not in numerical_features
]

# -------------------------------
# Preprocessing pipeline
# -------------------------------
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# -------------------------------
# Model pipeline
# -------------------------------
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]
)

# -------------------------------
# Train-test split
# -------------------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# Train model
# -------------------------------
model.fit(X_train, y_train)
print("Model training completed successfully.")

# -------------------------------
# Evaluation
# -------------------------------
from sklearn.metrics import classification_report

y_pred = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# Save artifacts
# -------------------------------
import joblib

Path("model").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

joblib.dump(model, "model/model.pkl")
X_train.to_csv("data/reference_data.csv", index=False)

print("Model and reference data saved.")
