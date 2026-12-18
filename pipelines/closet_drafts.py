"""
UPLOAD-SAFE-1 (2026-12-17): draft pieces. Plan: claude/UPLOAD_SAFE_1_PLAN_2026-12-17.md.

A new piece uploaded with draft=true is NOT put in closet_items. Its finished row (exactly
what would be inserted) is held in closet_drafts.item_row until the user decides:

    keep(uid, iid)     -> the row is inserted into closet_items (created_at = now), the draft
                          row is removed. No image is re-made: the files are already in S3, in
                          the same folders as kept pieces. Idempotent.
    discard(uid, iid)  -> the draft row and its files are deleted.
    nobody decides     -> sweep() deletes it after DRAFT_TTL (files + row).

Because a draft is never in closet_items, none of the ~40 closet queries (lists, counts,
search, outfits, stylist, Try-On, posts, share pages, free-tier count) can see it.

At most MAX_LIVE_DRAFTS drafts wait per user at the same time; a new one past that deletes
the user's oldest waiting draft first (no error). Kept and discarded drafts don't count.

Events are log lines (no images, no links):
    draft_event {"event": "created" | "kept" | "discarded" | "expired", ...}
"""

import asyncio
import json
from datetime import datetime, timedelta, timezone

from postgrest.exceptions import APIError

from core.constants.wardrobe_select import WARDROBE_ITEM_SELECT
from core.image.validator import check_free_tier_limit
from core.storage.s3 import storage
from core.storage.supabase_client import supabase
from shared.exceptions import ClothingItemNotFoundError
from shared.logger import get_logger
from shared.models.clothing import ClothingItem

logger = get_logger(__name__)

DRAFT_TTL = timedelta(hours=24)
MAX_LIVE_DRAFTS = 5
SWEEP_EVERY = 30 * 60            # seconds
TABLE = "closet_drafts"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(ts) -> datetime | None:
    if not ts:
        return None
    if isinstance(ts, datetime):
        return ts
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


def _event(event: str, uid: str, iid: str, created_at=None, **extra) -> None:
    data = {"event": event, "user_id": uid, "item_id": iid, **extra}
    born = _parse(created_at)
    if born:
        data["seconds_alive"] = int((_now() - born).total_seconds())
    logger.info("draft_event %s", json.dumps(data))


def _delete_files(keys: list[str] | None) -> None:
    for key in dict.fromkeys(k for k in (keys or []) if k):
        try:
            storage.delete(key)
        except Exception:
            logger.warning("draft file delete failed key=%s", key)


def _kept_row(uid: str, iid: str) -> dict | None:
    rows = supabase.table("closet_items").select(WARDROBE_ITEM_SELECT)\
        .eq("user_id", uid).eq("item_id", iid).limit(1).execute().data
    return rows[0] if rows else None


def kept_item(row: dict) -> dict:
    """A closet_items row -> the API item (same shape as GET /wardrobe/{id})."""
    row = dict(row)
    image_hash = row.pop("image_hash", None)
    out = ClothingItem(**row).model_dump(mode="json")
    out["asset_revision"] = f"md5:{image_hash}" if image_hash else None
    return out


def draft_item(draft: dict) -> dict:
    """A closet_drafts row -> the API item: is_draft true, draft_expires_at set."""
    row = dict(draft["item_row"])
    image_hash = row.pop("image_hash", None)
    row["created_at"] = draft.get("created_at")
    row["is_draft"] = True
    row["draft_expires_at"] = draft.get("expires_at")
    out = ClothingItem(**row).model_dump(mode="json")
    out["asset_revision"] = f"md5:{image_hash}" if image_hash else None
    return out


# -- create ------------------------------------------------------------------

def _make_room(uid: str) -> None:
    """Keep at most MAX_LIVE_DRAFTS - 1 waiting drafts before adding one (oldest go first)."""
    rows = supabase.table(TABLE).select("item_id, image_keys, created_at")\
        .eq("user_id", uid).order("created_at", desc=False).execute().data or []
    while len(rows) >= MAX_LIVE_DRAFTS:
        old = rows.pop(0)
        _remove(uid, old, "replaced")


def create(row: dict, image_keys: list[str]) -> dict:
    """Hold a finished closet row as a draft. Returns the draft row (with expires_at)."""
    uid, iid = str(row["user_id"]), str(row["item_id"])
    _make_room(uid)
    draft = {
        "item_id": iid,
        "user_id": uid,
        "item_row": row,
        "image_keys": [k for k in dict.fromkeys(image_keys) if k],
        "expires_at": (_now() + DRAFT_TTL).isoformat(),
    }
    res = supabase.table(TABLE).insert(draft).execute()
    saved = (res.data or [draft])[0]
    _event("created", uid, iid)
    return saved


# -- read / patch ------------------------------------------------------------

def get(uid: str, iid: str) -> dict | None:
    """The user's waiting draft, or None (never seen, kept, discarded, or past its expiry)."""
    rows = supabase.table(TABLE).select("*").eq("user_id", str(uid)).eq("item_id", str(iid))\
        .gt("expires_at", _now().isoformat()).limit(1).execute().data
    return rows[0] if rows else None


def exists(uid: str, iid: str) -> bool:
    return get(uid, iid) is not None


def patch(uid: str, iid: str, updates: dict) -> dict | None:
    """PATCH /wardrobe/{id} on a draft: the same field changes, held until Keep."""
    draft = get(uid, iid)
    if not draft:
        return None
    row = dict(draft["item_row"])
    row.update(updates)
    res = supabase.table(TABLE).update({"item_row": row})\
        .eq("user_id", str(uid)).eq("item_id", str(iid)).execute()
    return draft_item((res.data or [{**draft, "item_row": row}])[0])


# -- keep --------------------------------------------------------------------

def keep(uid: str, iid: str) -> dict:
    """Draft -> normal piece. Idempotent: a piece that's already kept comes back as is."""
    uid, iid = str(uid), str(iid)
    already = _kept_row(uid, iid)
    if already:
        supabase.table(TABLE).delete().eq("user_id", uid).eq("item_id", iid).execute()
        return kept_item(already)

    draft = get(uid, iid)
    if not draft:
        raise ClothingItemNotFoundError()

    check_free_tier_limit(uid)                       # 403 FREE_TIER_LIMIT; the draft stays

    row = dict(draft["item_row"])
    row.pop("created_at", None)                      # created_at = now: newest first
    try:
        supabase.table("closet_items").insert(row).execute()
    except APIError as exc:
        if getattr(exc, "code", None) != "23505":    # 23505: a second Keep won the race
            raise
    supabase.table(TABLE).delete().eq("user_id", uid).eq("item_id", iid).execute()
    _event("kept", uid, iid, draft.get("created_at"))
    from pipelines.closet_tidy import on_kept          # CLOSET-CLEAN-1: count an accepted tidy
    on_kept(uid, iid)

    kept = _kept_row(uid, iid)
    if not kept:
        raise ClothingItemNotFoundError()
    return kept_item(kept)


# -- discard / expiry ----------------------------------------------------------

def _remove(uid: str, draft: dict, event: str) -> None:
    """Delete a draft row and, unless the piece was kept meanwhile, its files."""
    iid = str(draft["item_id"])
    if not _kept_row(uid, iid):
        _delete_files(draft.get("image_keys"))
        from pipelines.closet_tidy import delete_for_item   # CLOSET-CLEAN-1: its tidied pictures
        delete_for_item(uid, iid)
    supabase.table(TABLE).delete().eq("user_id", uid).eq("item_id", iid).execute()
    _event(event, uid, iid, draft.get("created_at"))


def discard(uid: str, iid: str) -> bool:
    """DELETE on a draft (expired ones too, so their files go at once). False if none."""
    rows = supabase.table(TABLE).select("item_id, image_keys, created_at")\
        .eq("user_id", str(uid)).eq("item_id", str(iid)).limit(1).execute().data
    if not rows:
        return False
    _remove(str(uid), rows[0], "discarded")
    return True


def sweep() -> int:
    """Delete drafts past their expiry (files + row) and expired upload-request records."""
    now = _now().isoformat()
    rows = supabase.table(TABLE).select("item_id, user_id, image_keys, created_at")\
        .lt("expires_at", now).limit(200).execute().data or []
    for row in rows:
        try:
            _remove(str(row["user_id"]), row, "expired")
        except Exception:
            logger.exception("draft sweep failed item=%s", row.get("item_id"))
    try:
        from pipelines.upload_requests import sweep as sweep_requests
        sweep_requests()
    except Exception:
        logger.exception("upload-request sweep failed")
    return len(rows)


async def draft_sweeper() -> None:
    """Background loop started with the app: every SWEEP_EVERY seconds."""
    logger.info("draft sweeper started (every %ss, drafts live %s)", SWEEP_EVERY, DRAFT_TTL)
    await asyncio.sleep(90)
    while True:
        try:
            n = await asyncio.to_thread(sweep)
            if n:
                logger.info("draft sweep: %s expired draft(s) removed", n)
        except Exception:
            logger.exception("draft sweep pass failed")
        await asyncio.sleep(SWEEP_EVERY)
