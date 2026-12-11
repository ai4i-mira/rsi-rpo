"""Opt-in quota waits in the current process/job; never submit or requeue jobs.

Only provider error fields are inspected, not prompts, tool output or agent messages
from successful runs. Defaults: retry after the reported clock time plus 2 minutes,
or after 30/60/120 minutes when unknown; at most 8 waits and 12 hours per incident.
"""
import datetime as dt
import json
import os
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

UTC = dt.timezone.utc
LIMIT = re.compile(r"^\s*(?:error:\s*)?you['’]ve hit your (?:(?:\d+-hour|weekly|daily|usage) )?limit\b", re.I)
CLOCK = re.compile(r"(?:resets?\s+(?:at\s+)?|try again at\s+)(\d{1,2})"
                   r"(?::(\d{2})\s*(am|pm)?|\s*(am|pm))\b", re.I)


def enabled():
    return os.environ.get("RPOD_QUOTA_RETRY") == "1"


def quota_message(value):
    """A deliberately narrow allowlist: generic 429, auth and crashes are not quotas."""
    if isinstance(value, dict):
        message = value.get("message", "")
        if value.get("code") == "usage_limit_reached":
            return str(message or "usage_limit_reached")[:1000]
        value = message
    if isinstance(value, str) and LIMIT.match(value):
        return value[:1000]
    return None


def result_quota(result):
    if result.get("is_error") is not True:
        return None
    # Codex puts provider failures in error; Claude puts its limit message in result.
    return quota_message(result.get("error")) or quota_message(result.get("result"))


def codex_quota(stdout):
    errors = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") in ("error", "turn.failed"):
            errors.append(quota_message(event.get("error") or event.get("message")))
    # A mixed quota and unrelated failure must not hide the unrelated failure.
    return errors[-1] if errors and all(errors) else None


def codex_text_quota(stdout, stderr):
    """Fallback for the non-JSON improver, only after nonzero exit with no candidates.

    The caller enforces those two preconditions. Ignore headers/prose, and refuse
    mixed explicit ERROR: lines so an unrelated failure is not hidden.
    """
    messages = []
    for line in (stdout + "\n" + stderr).splitlines():
        message = quota_message(line)
        if message:
            messages.append(message)
        elif re.match(r"^\s*error:", line, re.I):
            return None
    return messages[-1] if messages else None


class QuotaExceeded(RuntimeError):
    def __init__(self, messages):
        self.messages = list(messages)
        super().__init__("Provider usage quota reached")


def batch_quota(folder):
    """Only retry when every finished errored run has an explicit quota result.

    A batch can stop launching prompts early on quota, so missing statuses alone
    are not errors. Missing/malformed results for an errored run block auto-retry.
    """
    messages = []
    for status in Path(folder).glob("*/status.txt"):
        if "is_error=True" not in status.read_text(encoding="utf-8", errors="replace"):
            continue
        try:
            message = result_quota(json.loads(status.with_name("result.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, AttributeError):
            return None
        if not message:
            return None
        messages.append(message)
    return messages or None


def reset_at(message, now):
    """Parse only unambiguous clock-only notices, in the named/provider timezone.

    Date-based notices (weekly resets etc.) deliberately use fallback backoff.
    Unrecognized text is never interpreted as an arbitrary future date.
    """
    match = CLOCK.search(message)
    if not match:
        return None
    hour, minute, meridian = int(match[1]), int(match[2] or 0), match[3] or match[4]
    if minute > 59 or hour > (12 if meridian else 23) or (meridian and hour < 1):
        return None
    if meridian:
        hour = hour % 12 + (12 if meridian.lower() == "pm" else 0)
    named = re.search(r"\(([A-Za-z_]+/[A-Za-z_/]+)\)", message)
    zone_name = named[1] if named else os.environ.get("RPOD_QUOTA_TIMEZONE")
    try:
        zone = ZoneInfo(zone_name) if zone_name else None
    except (ZoneInfoNotFoundError, ValueError):
        return None
    # A naive local clock is intentional when no timezone was specified:
    # astimezone() then uses OS rules for the target date, including DST changes.
    local = now.astimezone(zone) if zone else now.astimezone().replace(tzinfo=None)
    target = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if "tomorrow" in message.lower():
        target += dt.timedelta(days=1)
    elif target.astimezone(UTC) <= now:
        # The provider message predates the end of a long batch. The waiter's
        # existing two-minute buffer becomes a short retry, not a 24-hour wait.
        if now - target.astimezone(UTC) < dt.timedelta(hours=6):
            return now
        target += dt.timedelta(days=1)
    # Reject nonexistent/ambiguous local clocks at DST transitions rather than guess.
    if (target.replace(fold=0).astimezone(zone).utcoffset() != target.replace(fold=1).astimezone(zone).utcoffset()
            or target.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != target.replace(tzinfo=None)):
        return None
    return target.astimezone(UTC)


class Waiter:
    def __init__(self, state_path, model, *, now=None, sleep=None, clock=None):
        self.state_path = Path(state_path)
        self.model = model
        self.now = now or (lambda: dt.datetime.now(UTC))
        self.sleep = sleep or time.sleep
        self.clock = clock or time.monotonic
        self.attempt = 0
        self.waited = 0

    def state(self, value):
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def wait(self, failure):
        if not enabled():
            raise failure
        now = self.now()
        resets = [reset_at(m, now) for m in failure.messages]
        if resets and all(r is not None for r in resets):
            until = max(resets) + dt.timedelta(minutes=2)
            seconds = (until - now).total_seconds()
        else:
            seconds = min(1800 * 2 ** self.attempt, 7200)
            until = now + dt.timedelta(seconds=seconds)
        if self.attempt >= 8 or self.waited + seconds > 12 * 3600:
            raise RuntimeError("Quota retry budget exhausted; checkpoint remains for manual resume") from failure
        job_end = os.environ.get("SLURM_JOB_END_TIME")
        if job_end and until.timestamp() + 300 >= float(job_end):
            raise RuntimeError("Not enough Slurm time left for a quota wait; resume manually") from failure
        self.attempt += 1
        self.waited += seconds
        status = {"state": "waiting_for_quota", "model": self.model, "attempt": self.attempt,
                  "retry_at": until.isoformat(), "wait_seconds": seconds,
                  "messages": failure.messages}
        self.state(status)
        print(f"Quota reached ({self.model}); waiting {seconds / 60:.1f} min until {until.isoformat()} "
              f"in the same job (attempt {self.attempt}/8). Status: {self.state_path}", flush=True)
        deadline = self.clock() + seconds
        try:
            while (remaining := deadline - self.clock()) > 0:
                self.sleep(min(60, remaining))
        except BaseException:
            self.state({**status, "state": "wait_interrupted"})
            raise
        self.state({**status, "state": "retrying"})
