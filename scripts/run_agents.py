from pathlib import Path
import sys
import gc
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import run_agent_graph
from src.store import LocalStore

store = LocalStore()
features = store.read("weather_features")
if features.empty:
    raise SystemExit("No features: run scripts/backfill.py or scripts/run_feature_pipeline.py first")

result = run_agent_graph(features, force_report="--force-report" in sys.argv)
print(f"agents ({result.get('engine', 'unknown')}): {len(result.get('forecast', []))} forecast rows; {len(result.get('alerts', []))} alerts")

if result.get("triggered_training"):
    print("Drift threshold crossed; requesting one training run.")
    del result, features
    gc.collect()
    from scripts.train import train

    try:
        train()
    except (Exception, SystemExit) as exc:
        store.append_jsonl("agent_decisions", {
            "timestamp": __import__("pandas").Timestamp.now(tz="UTC").isoformat(),
            "agent": "drift",
            "action": "training_run_failed",
            "details": {"error": f"{type(exc).__name__}: {exc}"},
        })
        raise SystemExit(f"Drift-triggered training failed: {type(exc).__name__}: {exc}") from exc
    store.append_jsonl("agent_decisions", {
        "timestamp": __import__("pandas").Timestamp.now(tz="UTC").isoformat(),
        "agent": "drift",
        "action": "training_run_finished",
        "details": {"success": True},
    })
    result = run_agent_graph(store.read("weather_features"), force_report=False)
    print(f"post-training forecast: {len(result.get('forecast', []))} rows")
