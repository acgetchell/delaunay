"""Repair legacy Codacy rule indices before the shared SARIF splitter runs."""

import json
import sys
from pathlib import Path
from typing import Never


def reject_constant(token: str) -> Never:
    """Reject invalid JSON even when a later key would overwrite the value."""
    raise ValueError(f"Invalid JSON constant: {token}")


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject repeated fields at any depth before one can replace a result."""
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def normalize(source: Path, destination: Path) -> None:
    """Correct only known legacy indices and preserve other findings for validation."""
    document = json.loads(source.read_text(encoding="utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_object)
    for run in document["runs"]:
        driver = run["tool"]["driver"]
        if driver["name"] != "Opengrep (reported by Codacy)":
            continue
        rules = driver.get("rules", [])
        indices = {rule["id"]: index for index, rule in enumerate(rules)}
        for result in run.get("results", []):
            old_index = result.get("ruleIndex")
            rule_id = result.get("ruleId")
            if type(old_index) is not int or not -1 <= old_index < len(rules):
                continue
            if not isinstance(rule_id, str) or not rule_id.strip():
                continue
            if rule_id in indices:
                result["ruleIndex"] = indices[rule_id]
            elif old_index == -1:
                del result["ruleIndex"]
    destination.write_text(json.dumps(document, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    normalize(Path(sys.argv[1]), Path(sys.argv[2]))
