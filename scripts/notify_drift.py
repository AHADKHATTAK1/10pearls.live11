"""Create or update a GitHub issue when fresh, verified drift is detected."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


TITLE = "[AgentWeather] Drift detected"
MARKER_PREFIX = "<!-- agentweather-drift:"
MAX_SUMMARY_AGE = timedelta(hours=36)


def actionable_events(summary: dict[str, Any], now: datetime | None = None) -> list[dict[str, Any]]:
    checked_at = summary.get("checked_at")
    if summary.get("source_history_fresh") is not True or not checked_at:
        return []
    try:
        checked = datetime.fromisoformat(str(checked_at).replace("Z", "+00:00"))
    except ValueError:
        return []
    if checked.tzinfo is None:
        return []
    current = now or datetime.now(timezone.utc)
    if current - checked.astimezone(timezone.utc) > MAX_SUMMARY_AGE or checked > current:
        return []
    return [
        event for event in summary.get("events", [])
        if isinstance(event, dict) and event.get("metric") and event.get("drift_type")
    ]


def event_fingerprint(events: list[dict[str, Any]]) -> str:
    signature = sorted({
        (str(event["drift_type"]), str(event["metric"]))
        for event in events
    })
    return json.dumps(signature, separators=(",", ":"))


def _gh(*args: str) -> str:
    result = subprocess.run(
        ["gh", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def _event_details(events: list[dict[str, Any]]) -> str:
    rows = []
    for event in events:
        rows.append(
            "- {drift_type} drift for {metric}: score {score}, threshold {threshold}; action: {action}.".format(
                drift_type=event.get("drift_type", "unknown"),
                metric=event.get("metric", "unknown"),
                score=event.get("score", "n/a"),
                threshold=event.get("threshold", "n/a"),
                action=event.get("action", "review"),
            )
        )
    return "\n".join(rows)


def _append_summary(message: str) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as file:
            file.write(message + "\n")


def notify(summary_path: Path) -> str:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    events = actionable_events(summary)
    if not events:
        message = "No fresh, source-verified drift events; no team issue was created."
        _append_summary(f"### Drift notification\n\n{message}")
        return message

    repository = os.getenv("GITHUB_REPOSITORY")
    if not repository:
        raise RuntimeError("GITHUB_REPOSITORY is required to send drift notifications.")
    fingerprint = event_fingerprint(events)
    marker = f"{MARKER_PREFIX}{fingerprint} -->"
    body = (
        "The AgentWeather Drift Agent detected fresh, source-verified drift.\n\n"
        f"Checked at: {summary['checked_at']}\n\n"
        f"{_event_details(events)}\n\n"
        "Review the workflow run and dashboard before taking action.\n\n"
        f"{marker}"
    )
    open_issues = json.loads(_gh(
        "issue", "list", "--repo", repository, "--state", "open",
        "--search", f'in:title "{TITLE}"', "--json", "number,title", "--limit", "10",
    ))
    issue = next((item for item in open_issues if item.get("title") == TITLE), None)
    if issue is None:
        url = _gh("issue", "create", "--repo", repository, "--title", TITLE, "--body", body)
        message = f"Created drift notification issue: {url}"
    else:
        number = str(issue["number"])
        details = json.loads(_gh("issue", "view", number, "--repo", repository, "--json", "body,comments"))
        prior_content = [str(details.get("body", ""))]
        prior_content.extend(str(comment.get("body", "")) for comment in details.get("comments", []))
        if any(marker in content for content in prior_content):
            message = f"Drift notification issue #{number} is already tracking these event types."
        else:
            url = _gh("issue", "comment", number, "--repo", repository, "--body", body)
            message = f"Updated drift notification issue #{number}: {url}"
    _append_summary(f"### Drift notification\n\n{message}")
    return message


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/latest_drift_summary.json")
    print(notify(path))


if __name__ == "__main__":
    main()
