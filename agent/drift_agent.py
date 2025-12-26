import json
from datetime import datetime
from pathlib import Path

# ---------------------------------------
# Thresholds (business rules)
# ---------------------------------------
LOW_DRIFT_THRESHOLD = 0.2
HIGH_DRIFT_THRESHOLD = 0.5

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

STATUS_FILE = LOG_DIR / "system_status.json"
AGENT_LOG_FILE = LOG_DIR / "drift_agent_decisions.jsonl"

# ---------------------------------------
# Decision logic
# ---------------------------------------
def drift_decision_agent(drift_score: float) -> dict:
    if drift_score < LOW_DRIFT_THRESHOLD:
        action = "NO_ACTION"
        message = "Drift is within acceptable limits."

    elif drift_score < HIGH_DRIFT_THRESHOLD:
        action = "MONITOR"
        message = "Moderate drift detected. Monitor closely."

    else:
        action = "RETRAIN"
        message = "Severe drift detected. Retraining required."

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "drift_score": drift_score,
        "action": action,
        "message": message
    }

# ---------------------------------------
# Read drift signal (simulated integration)
# ---------------------------------------
def get_drift_score_from_monitoring() -> float:
    report_path = Path("monitoring/drift_report.html")

    if report_path.exists():
        return 0.62   # simulate high drift
    return 0.05       # no drift

# ---------------------------------------
# Run agent
# ---------------------------------------
def run_agent():
    drift_score = get_drift_score_from_monitoring()
    decision = drift_decision_agent(drift_score)

    # Log agent decision
    with open(AGENT_LOG_FILE, "a") as f:
        f.write(json.dumps(decision) + "\n")

    # Update system status
    with open(STATUS_FILE, "w") as f:
        json.dump(
            {
                "model_status": "ACTIVE",
                "last_drift_action": decision["action"],
                "last_updated": decision["timestamp"]
            },
            f,
            indent=4
        )

    return decision

# ---------------------------------------
# Main
# ---------------------------------------
if __name__ == "__main__":
    decision = run_agent()
    print("AI Drift Agent Decision:")
    print(json.dumps(decision, indent=4))
