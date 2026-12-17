"""
UPLOAD-SAFE-1 (2026-12-17): no duplicate pieces after a timeout (Idempotency-Key).
Plan: claude/UPLOAD_SAFE_1_PLAN_2026-12-17.md §4. Follows the IETF Idempotency-Key draft
(409 while in progress, 422 for a reused key) and Stripe's practice (keep the outcome 24 h;
nothing is kept when nothing was stored, so a retry runs fresh).

    run(uid, key, route, image_bytes, work, load_item)
        key None           -> work() as today
        first time         -> claim (user_id, key), work(), remember the outcome 24 h
        same key, finished -> the same answer: the stored item (as it is now) or the same refusal
        same key, running  -> 409 REQUEST_IN_PROGRESS (Retry-After 5)
        other photo/route  -> 422 IDEMPOTENCY_KEY_REUSED
        running > STALE    -> the claim is dead (server restarted mid-upload): the retry takes over

    lookup(uid, key) -> {status: processing | stored | refused | unknown, item, error, retry_after}

Remembered: only the outcome (item id, or the refusal's code + message). Never the image or a link.
Refusals remembered: 422 (gate codes) and 409 PHOTO_DIFFERENT_ITEM - the same photo gets the
same answer. Anything else (503 busy, 500, 403 limit, 400 file checks, 404, other 409s) stored
nothing, so the claim is dropped and a retry runs fresh.
"""

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Callable

from postgrest.exceptions import APIError

from core.storage.supabase_client import supabase
from shared.exceptions import (ClothingItemNotFoundError, FitCheckException,
                               IdempotencyKeyInvalidError, IdempotencyKeyReusedError,
                               RequestInProgressError)
from shared.logger import get_logger

logger = get_logger(__name__)

TABLE = "upload_requests"
KEEP_FOR = timedelta(hours=24)
STALE_AFTER = timedelta(minutes=10)
RETRY_AFTER_S = 5
KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
REMEMBERED_409 = {"PHOTO_DIFFERENT_ITEM"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(ts) -> datetime:
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


def check_key(key: str | None) -> str | None:
    if key is None:
        return None
    key = key.strip()
    if not KEY_RE.match(key):
        raise IdempotencyKeyInvalidError()
    return key


def _row(uid: str, key: str) -> dict | None:
    rows = supabase.table(TABLE).select("*").eq("user_id", uid).eq("idem_key", key)\
        .limit(1).execute().data
    return rows[0] if rows else None


def _claim(uid: str, key: str, route: str, fingerprint: str) -> dict | None:
    """Claim the key. None = claimed (run the work); a row = someone used it before."""
    now = _now()
    claim = {"user_id": uid, "idem_key": key, "route": route, "fingerprint": fingerprint,
             "status": "processing", "started_at": now.isoformat(),
             "expires_at": (now + KEEP_FOR).isoformat()}
    for _ in range(2):
        try:
            supabase.table(TABLE).insert(claim).execute()
            return None
        except APIError as exc:
            if getattr(exc, "code", None) != "23505":
                raise
        row = _row(uid, key)
        if row is None:
            continue                                     # dropped meanwhile: try again
        if _parse(row["expires_at"]) <= now:             # old, not swept yet: start over
            supabase.table(TABLE).delete().eq("user_id", uid).eq("idem_key", key).execute()
            continue
        return row
    raise RequestInProgressError()


def _take_over(uid: str, key: str, row: dict) -> bool:
    """A claim stuck in processing past STALE_AFTER: take it (only one retry wins)."""
    res = supabase.table(TABLE).update({"started_at": _now().isoformat()})\
        .eq("user_id", uid).eq("idem_key", key).eq("status", "processing")\
        .eq("started_at", row["started_at"]).execute()
    return bool(res.data)


def _finish(uid: str, key: str, fields: dict) -> None:
    try:
        supabase.table(TABLE).update({**fields, "finished_at": _now().isoformat()})\
            .eq("user_id", uid).eq("idem_key", key).execute()
    except Exception:
        logger.exception("upload request: saving the outcome failed key=%s", key)


def _drop(uid: str, key: str) -> None:
    try:
        supabase.table(TABLE).delete().eq("user_id", uid).eq("idem_key", key).execute()
    except Exception:
        logger.exception("upload request: dropping the claim failed key=%s", key)


def _remembered(exc: FitCheckException) -> bool:
    return exc.status_code == 422 or exc.code in REMEMBERED_409


def _replay(row: dict, load_item: Callable[[str], dict | None]) -> dict:
    """The answer a finished request gave, again (the item as it is now)."""
    if row["status"] == "refused":
        err = row.get("error") or {}
        raise FitCheckException(err.get("message") or "This photo was refused.",
                                code=err.get("code") or "REFUSED",
                                status_code=int(row.get("http_status") or 422))
    item = load_item(str(row["item_id"])) if row.get("item_id") else None
    if item is None:
        raise ClothingItemNotFoundError("This piece was removed.")
    logger.info("upload request replayed key=%s item=%s", row["idem_key"], row["item_id"])
    return item


def run(uid: str, key: str | None, route: str, image_bytes: bytes,
        work: Callable[[], dict], load_item: Callable[[str], dict | None]) -> dict:
    """Run an upload once per key. work() returns the API item (with item_id)."""
    if key is None:
        return work()
    uid = str(uid)
    fingerprint = hashlib.sha256(image_bytes).hexdigest()
    row = _claim(uid, key, route, fingerprint)
    if row is not None:
        if row["route"] != route or row["fingerprint"] != fingerprint:
            raise IdempotencyKeyReusedError()
        if row["status"] == "processing":
            if _now() - _parse(row["started_at"]) < STALE_AFTER or not _take_over(uid, key, row):
                raise RequestInProgressError()
            logger.info("upload request: stale claim taken over key=%s", key)
        else:
            return _replay(row, load_item)

    try:
        item = work()
    except FitCheckException as exc:
        if _remembered(exc):
            _finish(uid, key, {"status": "refused", "http_status": exc.status_code,
                               "error": {"code": exc.code, "message": exc.message}})
        else:
            _drop(uid, key)
        raise
    except BaseException:
        _drop(uid, key)
        raise
    _finish(uid, key, {"status": "stored", "item_id": str(item["item_id"]), "http_status": 200})
    return item


def lookup(uid: str, key: str, load_item: Callable[[str], dict | None]) -> dict:
    """GET /wardrobe/upload-requests/{key}: what happened to that upload (owner only)."""
    out = {"status": "unknown", "item": None, "error": None, "retry_after": None}
    try:
        key = check_key(key)
    except IdempotencyKeyInvalidError:
        return out
    row = _row(str(uid), key)
    if not row or _parse(row["expires_at"]) <= _now():
        return out
    if row["status"] == "processing":
        if _now() - _parse(row["started_at"]) >= STALE_AFTER:
            return out                                   # dead: safe to retry
        out.update(status="processing", retry_after=RETRY_AFTER_S)
    elif row["status"] == "refused":
        out.update(status="refused", error=row.get("error"))
    else:
        out.update(status="stored",
                   item=load_item(str(row["item_id"])) if row.get("item_id") else None)
    return out


def sweep() -> None:
    """Remove outcomes older than KEEP_FOR (called by the draft sweeper)."""
    supabase.table(TABLE).delete().lt("expires_at", _now().isoformat()).execute()
