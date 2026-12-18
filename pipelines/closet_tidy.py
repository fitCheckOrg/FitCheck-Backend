"""
CLOSET-CLEAN-1 (2026-12-18, CLOSET_CLEAN_1_BUILD_PLAN_2026-12-18.md): the tidied closet picture.

Every piece keeps TWO pictures:
  * the original cut-out (clean_image_url / cutout_url / small_url) - try-on ALWAYS uses it;
  * the tidied picture - laid out flat and front-facing by an image model, shown by the
    closet, board and posts once the user accepts it (closet_items.display_choice = tidy,
    tidy_url / tidy_small_url).

When a piece is uploaded, decide() reads the upload's GPT-4o answer (wardrobe-v5):
  neat + front                   -> skipped       (already a clean product photo; "Tidy it
                                                   anyway" = POST tidy/retry starts it)
  flat (but messy) / hanging     -> version 1 queued
  folded / crumpled / back view  -> needs_retake  (the model would have to guess hidden parts)
  person photo / not a garment   -> not_allowed / skipped
  anything else                  -> version 1 queued (GPT Image 2.5), made in the background
"Try another version" = version 2 (Nano Banana 2), once per photo.

Allowance (Keji, 2026-12-18; numbers from env, no code change to adjust them):
  * a tidy COUNTS only when the piece is kept showing it (accept on a kept piece, or Keep on a
    draft that has it accepted). Cancelled / retaken drafts and "Use my original" don't count;
  * free: max(TIDY_SETUP_FREE - all counted ever, TIDY_MONTHLY_FREE - counted this month)
    (= the first 30 pieces of a new closet, then 20 a month); premium: TIDY_MONTHLY_PREMIUM;
  * out of tidies -> uploads still work; the piece shows its original (tidy.status "quota");
  * money guards: at most TIDY_UNKEPT_DAILY un-counted tidies per user per day, and new tidies
    pause when today's estimated spend passes TIDY_DAILY_USD (whole app).

Files: wardrobe/<user>/clean/tidy_<uuid>.png + its small picture (public folders, new names
only). Deleted with the piece, with a discarded / expired draft, and when the photo is replaced.
Push (data-only, like render_ready): {"type": "tidy_ready" | "tidy_failed", "item_id", "version"}.
"""

import asyncio
import os
import time
import uuid
from datetime import datetime, timedelta, timezone

from core.storage.s3 import S3Folders, storage
from core.storage.supabase_client import supabase
from shared.exceptions import (ClothingItemNotFoundError, TidyLimitError, TidyNotAllowedError,
                               TidyNotReadyError, TidyQuotaError)
from shared.logger import get_logger

logger = get_logger(__name__)

TABLE = "closet_tidy"
FIRST_MODEL = os.getenv("TIDY_MODEL_FIRST", "gpt-image-2.5")
ANOTHER_MODEL = os.getenv("TIDY_MODEL_ANOTHER", "nano-banana-2")
GARMENTS = {"top", "bottom", "dress", "outerwear"}
HIDDEN = "needs_new_photo"
PREMIUM_TIERS = {"premium", "pro", "enterprise"}
USD_ESTIMATE = 0.098                       # model ~$0.08 + Bria $0.018
CACHE_CONTROL = "public, max-age=31536000, immutable"
MAX_ATTEMPTS = 2
STUCK_AFTER = timedelta(minutes=10)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def enabled() -> bool:
    return os.getenv("TIDY_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _day_start() -> str:
    return _now().replace(hour=0, minute=0, second=0, microsecond=0).isoformat()


def _month_start() -> str:
    return _now().replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()


def revision(row: dict) -> str | None:
    h = row.get("image_hash")
    if h:
        return f"md5:{h}"
    return row.get("asset_revision")


# ---------------------------------------------------------------- the piece (kept or draft)

def _piece(uid: str, iid: str) -> tuple[dict | None, bool]:
    """(the closet row or the draft's item_row, is_draft)."""
    from pipelines import closet_drafts
    rows = supabase.table("closet_items").select("*").eq("user_id", uid).eq("item_id", iid)\
        .limit(1).execute().data
    if rows:
        return rows[0], False
    draft = closet_drafts.get(uid, iid)
    if draft:
        return dict(draft["item_row"]), True
    return None, False


def _save(uid: str, iid: str, is_draft: bool, fields: dict) -> None:
    from pipelines import closet_drafts
    if is_draft:
        closet_drafts.patch(uid, iid, fields)
    else:
        supabase.table("closet_items").update(fields).eq("user_id", uid).eq("item_id", iid).execute()


# ---------------------------------------------------------------- decide / allowance

def decide(row: dict) -> str | None:
    """Why this photo gets no tidy (a tidy_state), or None = make one."""
    if row.get("photo_status") == HIDDEN or row.get("layout") == "worn":
        return "not_allowed"
    if str(row.get("category") or "").lower() not in GARMENTS:
        return "skipped"                        # shoes, bags, accessories: nothing to lay out
    if row.get("layout") in ("folded", "crumpled"):
        return "needs_retake"
    if row.get("view") == "back":
        return "needs_retake"
    if row.get("layout") == "neat" and row.get("view") in ("front", None):
        return "skipped"                        # already looks like a product photo


def can_start(row: dict) -> bool:
    """A garment that was skipped as already neat can still be tidied on request
    ("Tidy it anyway")."""
    return decide(row) in (None, "skipped") and str(row.get("category") or "").lower() in GARMENTS \
        and row.get("photo_status") != HIDDEN
    return None


def _tier(uid: str) -> str:
    rows = supabase.table("profiles").select("tier").eq("id", uid).limit(1).execute().data
    return str((rows[0].get("tier") if rows else None) or "free").lower()


def _counted(uid: str, since: str | None = None) -> int:
    q = supabase.table(TABLE).select("id", count="exact").eq("user_id", uid)\
        .not_.is_("counted_at", "null")
    if since:
        q = q.gte("counted_at", since)
    return q.execute().count or 0


def allowance(uid: str) -> dict:
    tier = _tier(uid)
    month = _counted(uid, _month_start())
    if tier in PREMIUM_TIERS:
        limit = _env_int("TIDY_MONTHLY_PREMIUM", 200)
        remaining = max(0, limit - month)
    else:
        setup = _env_int("TIDY_SETUP_FREE", 30)
        monthly = _env_int("TIDY_MONTHLY_FREE", 20)
        remaining = max(0, setup - _counted(uid), monthly - month)
    return {"tier": tier, "used_this_month": month, "remaining": remaining}


def _guard(uid: str) -> str | None:
    """None = a new tidy may start; else the tidy_state that stops it."""
    if not enabled():
        return "off"
    if allowance(uid)["remaining"] <= 0:
        return "quota"
    unkept = supabase.table(TABLE).select("id", count="exact").eq("user_id", uid)\
        .gte("created_at", _day_start()).is_("counted_at", "null").execute().count or 0
    if unkept >= _env_int("TIDY_UNKEPT_DAILY", 10):
        return "limit_today"
    today = supabase.table(TABLE).select("id", count="exact")\
        .gte("created_at", _day_start()).execute().count or 0
    if today * USD_ESTIMATE >= _env_float("TIDY_DAILY_USD", 5.0):
        logger.warning("tidy paused: today's estimated spend $%.2f >= TIDY_DAILY_USD", today * USD_ESTIMATE)
        return "paused"
    return None


def _enqueue(uid: str, iid: str, rev: str, version: int, model: str) -> None:
    from workers.wardrobe.tidy import TIDY_PROMPT_VERSION
    supabase.table(TABLE).insert({
        "item_id": iid, "user_id": uid, "version": version, "source_revision": rev,
        "model": model, "prompt_version": TIDY_PROMPT_VERSION, "status": "queued",
    }).execute()
    logger.info("tidy queued item=%s v%s model=%s", iid, version, model)


def start_for_new(row: dict) -> str | None:
    """After an upload (draft or not) or a replaced photo: queue version 1 or say why not.
    Returns the tidy_state written on the piece (None = queued). Never raises."""
    try:
        uid, iid = str(row["user_id"]), str(row["item_id"])
        state = decide(row)
        rev = revision(row)
        if state is None and not rev:
            state = "skipped"
        if state is None:
            state = _guard(uid)
        if state is None:
            _enqueue(uid, iid, rev, 1, FIRST_MODEL)
        logger.info("tidy decision item=%s layout=%s view=%s -> %s", iid, row.get("layout"),
                    row.get("view"), state or "queued")
        return state
    except Exception:
        logger.exception("tidy start failed item=%s (the piece keeps its original)", row.get("item_id"))
        return "failed_to_start"


# ---------------------------------------------------------------- read (API)

def _versions(item_ids: list[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    ids = list(dict.fromkeys(str(i) for i in item_ids if i))
    for i in range(0, len(ids), 80):
        for r in supabase.table(TABLE).select(
                "item_id, version, source_revision, model, status, image_key, small_key")\
                .in_("item_id", ids[i:i + 80]).order("version").execute().data or []:
            out.setdefault(str(r["item_id"]), []).append(r)
    return out


def _status(state: str | None, versions: list[dict]) -> str:
    if any(v["status"] == "ready" for v in versions):
        return "ready"
    if any(v["status"] in ("queued", "running") for v in versions):
        return "pending"
    if versions:
        return "failed"
    return state or "none"


def attach(items: list[dict]) -> list[dict]:
    """Add `tidy` to API items (one query for all). Pops the internal tidy_state."""
    if not items:
        return items
    try:
        versions = _versions([it.get("item_id") for it in items])
        remaining = {}
        for it in items:
            uid = str(it.get("user_id"))
            if uid not in remaining:
                remaining[uid] = None            # computed lazily, only if needed
            vs = [v for v in versions.get(str(it.get("item_id")), [])
                  if v.get("source_revision") == it.get("asset_revision")]
            state = it.pop("tidy_state", None)
            hidden = bool(it.get("image_hidden"))
            if hidden:
                vs = []
            status = "not_allowed" if hidden else _status(state, vs)
            can_another = (not hidden and any(v["version"] == 1 and v["status"] in ("ready", "failed") for v in vs)
                           and not any(v["version"] >= 2 for v in vs))
            if can_another:
                if remaining[uid] is None:
                    remaining[uid] = allowance(uid)["remaining"]
                can_another = remaining[uid] > 0
            it["tidy"] = {
                "status": status,
                "reason": {"needs_retake": _reason(it)}.get(status),
                "choice": it.get("display_choice") or "undecided",
                "versions": [{
                    "version": v["version"],
                    "status": {"queued": "pending", "running": "pending"}.get(v["status"], v["status"]),
                    "url": storage.public_url(v["image_key"]) if v.get("image_key") and v["status"] == "ready" else None,
                    "small_url": storage.public_url(v["small_key"]) if v.get("small_key") and v["status"] == "ready" else None,
                } for v in vs],
                "can_try_another": bool(can_another),
                # "Tidy it anyway": a garment skipped as already neat (POST tidy/retry)
                "can_start": (not vs and not hidden and state == "skipped" and can_start(it)),
            }
    except Exception:
        logger.exception("tidy attach failed (items sent without tidy details)")
        for it in items:
            it.pop("tidy_state", None)
            it.setdefault("tidy", None)
    return items


def _reason(item: dict) -> str:
    if item.get("view") == "back":
        return "back"
    return item.get("layout") or "folded"


# ---------------------------------------------------------------- choices (routes)

def _current(uid: str, iid: str) -> tuple[dict, bool, str]:
    row, is_draft = _piece(uid, iid)
    if not row:
        raise ClothingItemNotFoundError()
    return row, is_draft, revision(row)


def _version_row(iid: str, rev: str, version: int) -> dict | None:
    rows = supabase.table(TABLE).select("*").eq("item_id", iid).eq("source_revision", rev)\
        .eq("version", version).limit(1).execute().data
    return rows[0] if rows else None


def _count(uid: str, iid: str, rev: str, image_key: str | None) -> None:
    """Count one tidy for this photo (once, however many versions were made)."""
    done = supabase.table(TABLE).select("id").eq("item_id", iid).eq("source_revision", rev)\
        .not_.is_("counted_at", "null").limit(1).execute().data
    if done:
        return
    q = supabase.table(TABLE).update({"counted_at": _now().isoformat()})\
        .eq("item_id", iid).eq("source_revision", rev)
    q = q.eq("image_key", image_key) if image_key else q.eq("version", 1)
    q.execute()
    logger.info("tidy counted item=%s user=%s", iid, uid)


def accept(uid: str, iid: str, version: int) -> None:
    row, is_draft, rev = _current(uid, iid)
    if row.get("photo_status") == HIDDEN:
        raise TidyNotAllowedError()
    v = _version_row(iid, rev, int(version))
    if not v or v["status"] != "ready" or not v.get("image_key"):
        raise TidyNotReadyError()
    if not is_draft and row.get("display_choice") != "tidy":
        if allowance(uid)["remaining"] <= 0:
            raise TidyQuotaError()
    _save(uid, iid, is_draft, {
        "display_choice": "tidy",
        "tidy_url": storage.public_url(v["image_key"]),
        "tidy_small_url": storage.public_url(v["small_key"]) if v.get("small_key") else None,
    })
    if not is_draft:
        _count(uid, iid, rev, v["image_key"])


def use_original(uid: str, iid: str) -> None:
    row, is_draft, _ = _current(uid, iid)
    _save(uid, iid, is_draft, {"display_choice": "original", "tidy_url": None, "tidy_small_url": None})


def another(uid: str, iid: str) -> None:
    row, is_draft, rev = _current(uid, iid)
    if row.get("photo_status") == HIDDEN or decide(row) in ("not_allowed", "needs_retake"):
        raise TidyNotAllowedError()
    if _version_row(iid, rev, 2):
        raise TidyLimitError()
    stop = _guard(uid)
    if stop == "quota":
        raise TidyQuotaError()
    if stop:
        raise TidyQuotaError("Tidying is paused for now. Try again later.")
    _enqueue(uid, iid, rev, 2, ANOTHER_MODEL)


def retry(uid: str, iid: str, version: int) -> None:
    row, is_draft, rev = _current(uid, iid)
    if row.get("photo_status") == HIDDEN:
        raise TidyNotAllowedError()
    v = _version_row(iid, rev, int(version))
    if not v:
        if int(version) == 1 and can_start(row):
            stop = _guard(uid)
            if stop:
                raise TidyQuotaError() if stop == "quota" else TidyQuotaError("Tidying is paused for now. Try again later.")
            _enqueue(uid, iid, rev, 1, FIRST_MODEL)
            _save(uid, iid, is_draft, {"tidy_state": None})
            return
        raise TidyNotReadyError("There's nothing to retry.")
    if v["status"] != "failed":
        return                                   # queued / running / ready: nothing to do
    supabase.table(TABLE).update({"status": "queued", "error": None, "attempts": 0})\
        .eq("id", v["id"]).execute()


def on_kept(uid: str, iid: str) -> None:
    """A draft was kept: count the tidy if it shows one. Never raises."""
    try:
        row, is_draft = _piece(uid, iid)
        if row and not is_draft and row.get("display_choice") == "tidy" and row.get("tidy_url"):
            _count(uid, iid, revision(row), storage.key_from_url(row["tidy_url"]))
    except Exception:
        logger.exception("tidy count on keep failed item=%s", iid)


# ---------------------------------------------------------------- clean-up

def delete_for_item(uid: str, iid: str, keep_revision: str | None = None) -> int:
    """Delete this piece's tidy versions + files (all, or all but keep_revision's). Never raises."""
    try:
        rows = supabase.table(TABLE).select("id, source_revision, image_key, small_key")\
            .eq("user_id", str(uid)).eq("item_id", str(iid)).execute().data or []
        gone = [r for r in rows if r.get("source_revision") != keep_revision]
        for r in gone:
            for k in (r.get("image_key"), r.get("small_key")):
                if k:
                    storage.delete(k)
            supabase.table(TABLE).delete().eq("id", r["id"]).execute()
        return len(gone)
    except Exception:
        logger.exception("tidy clean-up failed item=%s", iid)
        return 0


def on_photo_replaced(uid: str, iid: str) -> None:
    """The piece has a new photo: its old tidied pictures go, the closet shows the new
    original, and a tidy of the new photo starts if it needs one. Never raises."""
    try:
        row, is_draft = _piece(uid, iid)
        if not row:
            return
        delete_for_item(uid, iid, keep_revision=revision(row))
        state = start_for_new(row)
        _save(uid, iid, is_draft, {"display_choice": "undecided", "tidy_url": None,
                                   "tidy_small_url": None, "tidy_state": state})
    except Exception:
        logger.exception("tidy reset after replace photo failed item=%s", iid)


# ---------------------------------------------------------------- worker

def _push(job: dict, ok: bool) -> None:
    try:
        from pipelines.render_push import _deliver
        data = {"type": "tidy_ready" if ok else "tidy_failed", "item_id": str(job["item_id"]),
                "version": str(job["version"])}
        result = _deliver(str(job["user_id"]), data, f"tidy:{job['item_id']}")
        logger.info("tidy push item=%s -> %s", job["item_id"], result)
    except Exception:
        logger.exception("tidy push failed item=%s", job.get("item_id"))


def _fail(job: dict, error: str, retry_later: bool = False) -> None:
    if retry_later and int(job.get("attempts") or 0) < MAX_ATTEMPTS:
        supabase.table(TABLE).update({"status": "queued", "error": error[:300]}).eq("id", job["id"]).execute()
        logger.warning("tidy will retry item=%s v%s: %s", job["item_id"], job["version"], error)
        return
    supabase.table(TABLE).update({"status": "failed", "error": error[:300],
                                  "finished_at": _now().isoformat()}).eq("id", job["id"]).execute()
    logger.warning("tidy failed item=%s v%s: %s", job["item_id"], job["version"], error)
    _push(job, ok=False)


def run_job(job: dict) -> None:
    """Make one version. Blocking; the worker runs it in a thread."""
    from workers.wardrobe.small import small_key_for, store_small
    from workers.wardrobe.tidy import make_tidy
    uid, iid = str(job["user_id"]), str(job["item_id"])
    row, _ = _piece(uid, iid)
    if not row or revision(row) != job["source_revision"]:
        return _fail(job, "the piece or its photo changed")
    if row.get("photo_status") == HIDDEN:
        return _fail(job, "person in the photo")
    src = storage.key_from_url(row.get("cutout_url") or row.get("clean_image_url"))
    if not src:
        return _fail(job, "no cut-out")
    try:
        made = make_tidy(storage.read(src), row, job["model"])
    except Exception as exc:
        return _fail(job, f"{type(exc).__name__}: {exc}", retry_later=True)

    key = f"{S3Folders.WARDROBE}/{uid}/clean/tidy_{uuid.uuid4()}.png"
    small_key = None
    try:
        storage.upload_to_key(made["bytes"], key, "image/png", CACHE_CONTROL)
        if store_small(made["bytes"], storage.public_url(key)):
            small_key = small_key_for(key)
    except Exception as exc:
        storage.delete(key)
        return _fail(job, f"storage: {exc}", retry_later=True)

    row, _ = _piece(uid, iid)                     # gone / replaced while we worked?
    if not row or revision(row) != job["source_revision"]:
        for k in (key, small_key):
            if k:
                storage.delete(k)
        return _fail(job, "the piece or its photo changed")
    supabase.table(TABLE).update({
        "status": "ready", "image_key": key, "small_key": small_key, "error": None,
        "usd": made["usd"], "seconds": made["seconds"], "finished_at": _now().isoformat(),
    }).eq("id", job["id"]).execute()
    logger.info("tidy_event %s", {"item": iid[:8], "v": job["version"], "model": job["model"],
                                   "seconds": made["seconds"], "usd": made["usd"]})
    _push(job, ok=True)


def _claim(n: int) -> list[dict]:
    if n <= 0:
        return []
    rows = supabase.table(TABLE).select("*").eq("status", "queued").order("created_at")\
        .limit(n).execute().data or []
    claimed = []
    for r in rows:
        res = supabase.table(TABLE).update({
            "status": "running", "started_at": _now().isoformat(),
            "attempts": int(r.get("attempts") or 0) + 1,
        }).eq("id", r["id"]).eq("status", "queued").execute()
        if res.data:
            claimed.append(res.data[0])
    return claimed


def _recover() -> None:
    """Rows left 'running' by a stopped server go back to the queue (or fail)."""
    cutoff = (_now() - STUCK_AFTER).isoformat()
    for r in supabase.table(TABLE).select("*").eq("status", "running")\
            .lt("started_at", cutoff).limit(50).execute().data or []:
        _fail(r, "stopped while running", retry_later=True)


async def tidy_worker() -> None:
    """Background loop started with the app."""
    concurrency = max(1, _env_int("TIDY_CONCURRENCY", 2))
    poll = max(1, _env_int("TIDY_POLL_SECONDS", 3))
    logger.info("tidy worker started (%s at once, enabled=%s)", concurrency, enabled())
    await asyncio.sleep(15)
    running = 0
    last_recover = 0.0

    async def one(job: dict) -> None:
        nonlocal running
        try:
            await asyncio.to_thread(run_job, job)
        except Exception:
            logger.exception("tidy job crashed item=%s", job.get("item_id"))
            try:
                await asyncio.to_thread(_fail, job, "crashed", True)
            except Exception:
                pass
        finally:
            running -= 1

    while True:
        try:
            if time.monotonic() - last_recover > 300:
                await asyncio.to_thread(_recover)
                last_recover = time.monotonic()
            for job in await asyncio.to_thread(_claim, concurrency - running):
                running += 1
                asyncio.create_task(one(job))
        except Exception:
            logger.exception("tidy worker pass failed")
        await asyncio.sleep(poll)
