"""Supabase persistence and analytics helpers for Scam SMS Shield."""

from collections import Counter
import json
import logging
import os

from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()

logger = logging.getLogger(__name__)

_SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
_SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()

_client: Client | None = None


def get_client() -> Client | None:
    """Return a cached Supabase client, or None if credentials are missing."""
    global _client
    if _client is not None:
        return _client
    if not _SUPABASE_URL or not _SUPABASE_KEY:
        logger.warning("SUPABASE_URL or SUPABASE_KEY is not set; database persistence disabled.")
        return None
    try:
        _client = create_client(_SUPABASE_URL, _SUPABASE_KEY)
    except Exception as exc:
        logger.error("Failed to initialize Supabase client: %s", exc)
        return None
    return _client


def save_check(message: str, verdict: str, probability: float, red_flags: list[str]) -> bool:
    """Persist a check result to the Supabase `checks` table."""
    client = get_client()
    if client is None:
        return False
    try:
        client.table("checks").insert(
            {
                "message": message,
                "verdict": verdict,
                "probability": probability,
                "red_flags": red_flags,
            }
        ).execute()
        return True
    except Exception as exc:
        logger.error("Supabase save_check failed: %s", exc)
        return False


def save_report(message: str, predicted: str, correct_label: str) -> bool:
    """Persist a user-reported misclassification to the Supabase `reports` table."""
    client = get_client()
    if client is None:
        return False
    try:
        client.table("reports").insert(
            {
                "message": message,
                "predicted": predicted,
                "correct_label": correct_label,
            }
        ).execute()
        return True
    except Exception as exc:
        logger.error("Supabase save_report failed: %s", exc)
        return False


def _parse_red_flags(raw_flags) -> list[str]:
    """Normalize red_flags from list or JSON string into a list of strings."""
    if isinstance(raw_flags, list):
        return [str(f) for f in raw_flags if f]
    if isinstance(raw_flags, str):
        try:
            parsed = json.loads(raw_flags)
            if isinstance(parsed, list):
                return [str(f) for f in parsed if f]
        except (ValueError, TypeError):
            pass
    return []


def _truncate_message(text: str, limit: int = 60) -> str:
    """Truncate message text to at most `limit` characters."""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def get_stats() -> dict:
    """Fetch aggregate counts, 14-day daily_stats, top 10 red flags, and 10 recent checks."""
    empty = {
        "total_checks": 0,
        "scams": 0,
        "suspicious": 0,
        "safe": 0,
        "reports_count": 0,
        "daily": [],
        "top_red_flags": [],
        "recent": [],
    }
    client = get_client()
    if client is None:
        return empty

    try:
        checks_res = client.table("checks").select("*").order("id", desc=True).execute()
        checks_rows = checks_res.data or []
    except Exception as exc:
        logger.error("Supabase checks query failed: %s", exc)
        checks_rows = []

    try:
        reports_res = client.table("reports").select("id", count="exact").execute()
        reports_count = (
            reports_res.count
            if reports_res.count is not None
            else len(reports_res.data or [])
        )
    except Exception as exc:
        logger.error("Supabase reports query failed: %s", exc)
        reports_count = 0

    try:
        daily_res = client.table("daily_stats").select("*").limit(14).execute()
        daily_rows = daily_res.data or []
    except Exception as exc:
        logger.error("Supabase daily_stats query failed: %s", exc)
        daily_rows = []

    scams = sum(1 for r in checks_rows if r.get("verdict") == "SCAM")
    suspicious = sum(1 for r in checks_rows if r.get("verdict") == "SUSPICIOUS")
    safe = sum(1 for r in checks_rows if r.get("verdict") == "SAFE")

    flag_counts: Counter[str] = Counter()
    for row in checks_rows:
        for flag in _parse_red_flags(row.get("red_flags")):
            flag_counts[flag] += 1

    top_red_flags = [
        {"flag": flag, "count": count}
        for flag, count in flag_counts.most_common(10)
    ]

    recent = []
    for row in checks_rows[:10]:
        prob_val = row.get("probability")
        if prob_val is None:
            prob_val = row.get("prob", 0.0)
        recent.append(
            {
                "message": _truncate_message(str(row.get("message") or ""), 60),
                "verdict": row.get("verdict") or "SAFE",
                "prob": round(float(prob_val or 0.0), 4),
                "time": row.get("created_at") or row.get("time") or "",
            }
        )

    return {
        "total_checks": len(checks_rows),
        "scams": scams,
        "suspicious": suspicious,
        "safe": safe,
        "reports_count": reports_count,
        "daily": daily_rows,
        "top_red_flags": top_red_flags,
        "recent": recent,
    }
