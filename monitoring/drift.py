import pandas as pd
from pathlib import Path

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

# -----------------------------------
# Paths
# -----------------------------------
REFERENCE_DATA_PATH = Path("data/reference_data.csv")
REPORTS_DIR = Path("monitoring")

# -----------------------------------
# Load reference data
# -----------------------------------
def load_reference_data():
    return pd.read_csv(REFERENCE_DATA_PATH)

# -----------------------------------
# Load current data (simulated)
# -----------------------------------
def load_current_data(sample_size=500):
    df = pd.read_csv(REFERENCE_DATA_PATH)
    return df.sample(n=sample_size, random_state=42)

# -----------------------------------
# Run drift detection
# -----------------------------------
def run_drift_detection(reference_df, current_df):
    report = Report(
        metrics=[
            DataDriftPreset(),
            TargetDriftPreset()
        ]
    )

    report.run(
        reference_data=reference_df,
        current_data=current_df
    )

    return report

# -----------------------------------
# Save report
# -----------------------------------
def save_report(report):
    REPORTS_DIR.mkdir(exist_ok=True)
    report.save_html("monitoring/drift_report.html")

# -----------------------------------
# Main
# -----------------------------------
if __name__ == "__main__":
    reference_df = load_reference_data()
    current_df = load_current_data()

    report = run_drift_detection(reference_df, current_df)
    save_report(report)

    print("Drift report generated successfully.")
    print("Open monitoring/drift_report.html")
     