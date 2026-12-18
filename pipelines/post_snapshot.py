"""
POST-SNAPSHOT-1 (2026-12-17, POST_SNAPSHOT_1_BACKEND_REPLY_2026-12-17.md): a post shows the
clothes exactly as they were when it was published.

At publish time every piece of the post is copied into the post itself:
    outfits.post_pieces = [{item_id, position, category, item_type, dominant_color,
                            image_key, small_key, image_hash, hidden, deleted}]
    outfits.snapshot_at
    files: server-side S3 copies, owned by the post (never by the closet row):
           wardrobe/{user}/clean/post_{post_id}_{stamp}_{position}.<ext>  (the clean cut-out)
           wardrobe/{user}/small/post_{post_id}_{stamp}_{position}.webp   (the small picture)
           Same public folders as closet cut-outs (no bucket-policy change). stamp is new for
           every snapshot, so a name is never reused and the one-year immutable cache is safe.
After that, closet edits, replace photo, archive and delete never change the post. item_id
stays as a link only.

Privacy (B21b rules, unchanged):
  * a piece whose photo has a person in it at publish time is stored hidden: true and its
    picture is NEVER copied - a post never holds a person photo;
  * a person found LATER on the same photo (the live piece is needs_new_photo and its
    image_hash still equals the snapshot's) hides the post's picture too;
  * clothes only: only the clean cut-out and its small picture are copied.

CLOSET-CLEAN-1 (2026-12-18): the copy is of the picture the closet shows - the accepted tidied
picture when there is one, else the original cut-out.

Lifetime: taken when a post is published (not when its settings change); its files are
deleted when the post is taken down (DELETE /social/posts/{id}, PATCH /outfit/{id}/publish
false) or the outfit is deleted. Publishing again later takes a NEW snapshot.

Readers (post_items / post_tags) use the snapshot; a public post without one (only before
scripts/post_snapshot_backfill.py has run) is read live, exactly as before.
"""

import logging
import uuid
from datetime import datetime, timezone

from core.storage.s3 import S3Folders, storage
from core.storage.supabase_client import supabase
from shared.exceptions import PostSnapshotFailedError

logger = logging.getLogger(__name__)

SNAPSHOT_FIELDS = "post_pieces"          # add to an outfits select to read the snapshot
HIDDEN_STATUS = "needs_new_photo"
CACHE_CONTROL = "public, max-age=31536000, immutable"
_TYPES = {"png": "image/png", "webp": "image/webp", "jpg": "image/jpeg", "jpeg": "image/jpeg"}
_LIVE_FIELDS = ("item_id, user_id, clean_image_url, small_url, photo_status, image_hash, "
                "is_archived, category, item_type, dominant_color, "
                "display_choice, tidy_url, tidy_small_url")      # CLOSET-CLEAN-1
_CHUNK = 80              # ids per IN (...) query, keeps URLs short


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chunks(ids: list[str]):
    for i in range(0, len(ids), _CHUNK):
        yield ids[i:i + _CHUNK]


def has_snapshot(post: dict | None) -> bool:
    return bool(post) and isinstance(post.get("post_pieces"), list)


# ---------------------------------------------------------------- take / delete

def _copy(src: str, dst: str) -> None:
    ext = dst.rsplit(".", 1)[-1].lower()
    try:
        storage.copy(src, dst, _TYPES.get(ext, "application/octet-stream"), CACHE_CONTROL)
    except Exception:
        storage.copy(src, dst, _TYPES.get(ext, "application/octet-stream"), CACHE_CONTROL)  # one retry


def _keys(user_id: str, post_id: str, stamp: str, position: int, clean_src: str) -> tuple[str, str]:
    ext = clean_src.rsplit(".", 1)[-1].lower() if "." in clean_src.rsplit("/", 1)[-1] else "png"
    base = f"{S3Folders.WARDROBE}/{user_id}"
    name = f"post_{post_id}_{stamp}_{position}"     # stamp: a new name per snapshot (1-year cache)
    return f"{base}/clean/{name}.{ext}", f"{base}/small/{name}.webp"


def take(user_id: str, post_id: str, item_ids: list) -> list[dict]:
    """Copy every piece of the post (the owner's own closet rows only). Returns post_pieces.
    Any copy failure deletes what was copied and raises PostSnapshotFailedError."""
    uid, pid = str(user_id), str(post_id)
    ids = [str(i) for i in (item_ids or []) if i]
    rows = {}
    for part in _chunks(list(set(ids))):
        for r in supabase.table("closet_items").select(_LIVE_FIELDS)\
                .in_("item_id", part).eq("user_id", uid).execute().data or []:
            rows[str(r["item_id"])] = r

    stamp = uuid.uuid4().hex[:8]
    pieces, copied = [], []
    try:
        for pos, iid in enumerate(ids):
            r = rows.get(iid)
            if not r:
                pieces.append({"item_id": iid, "position": pos, "deleted": True,
                               "category": None, "item_type": None, "dominant_color": None,
                               "image_key": None, "small_key": None, "image_hash": None,
                               "hidden": False})
                continue
            hidden = r.get("photo_status") == HIDDEN_STATUS
            image_key = small_key = None
            # CLOSET-CLEAN-1: the picture the closet SHOWS (the accepted tidied one, else
            # the original cut-out) is what the post keeps.
            tidy = r.get("display_choice") == "tidy" and r.get("tidy_url")
            src = storage.key_from_url(r.get("tidy_url") if tidy else r.get("clean_image_url"))
            if src and not hidden:
                image_key, small_dst = _keys(uid, pid, stamp, pos, src)
                _copy(src, image_key)
                copied.append(image_key)
                small_src = storage.key_from_url(r.get("tidy_small_url") if tidy else r.get("small_url"))
                if small_src:
                    _copy(small_src, small_dst)
                    copied.append(small_dst)
                    small_key = small_dst
            pieces.append({
                "item_id": iid, "position": pos, "deleted": False,
                "category": r.get("category"), "item_type": r.get("item_type"),
                "dominant_color": r.get("dominant_color"),
                "image_key": image_key, "small_key": small_key,
                "image_hash": r.get("image_hash"), "hidden": hidden,
            })
    except Exception:
        logger.exception("post snapshot failed post=%s user=%s", pid, uid)
        delete_files(copied)
        raise PostSnapshotFailedError()
    logger.info("post snapshot taken post=%s pieces=%s files=%s", pid, len(pieces), len(copied))
    return pieces


def files_of(pieces) -> list[str]:
    out = []
    for p in pieces or []:
        for k in (p.get("image_key"), p.get("small_key")):
            if k:
                out.append(k)
    return out


def delete_files(keys: list[str]) -> None:
    for k in keys or []:
        if not storage.delete(k):
            logger.warning("post snapshot file not deleted: %s", k)


def fields(pieces: list[dict] | None) -> dict:
    """The outfits columns to write with a snapshot (None clears it)."""
    return {"post_pieces": pieces, "snapshot_at": _now() if pieces is not None else None}


def clear(post_id: str, user_id: str, pieces=None) -> None:
    """Remove a post's snapshot: columns first, then its files. pieces = the stored snapshot
    if the caller already has it (else it is read)."""
    pid, uid = str(post_id), str(user_id)
    if pieces is None:
        rows = supabase.table("outfits").select("post_pieces")\
            .eq("outfit_id", pid).eq("user_id", uid).limit(1).execute().data
        pieces = (rows[0].get("post_pieces") if rows else None)
    if pieces is None:
        return
    supabase.table("outfits").update(fields(None)).eq("outfit_id", pid).eq("user_id", uid).execute()
    delete_files(files_of(pieces))
    logger.info("post snapshot cleared post=%s files=%s", pid, len(files_of(pieces)))


# ---------------------------------------------------------------- read

def _live_rows(item_ids) -> dict[str, dict]:
    ids = list({str(i) for i in item_ids if i})
    out = {}
    for part in _chunks(ids):
        for r in supabase.table("closet_items").select(_LIVE_FIELDS)\
                .in_("item_id", part).execute().data or []:
            out[str(r["item_id"])] = r
    return out


def _url(key: str | None) -> str | None:
    return storage.public_url(key) if key else None


def _from_snapshot(p: dict, live: dict | None, owner_view: bool, owner: str) -> dict:
    late_person = bool(live) and live.get("photo_status") == HIDDEN_STATUS \
        and p.get("image_hash") and live.get("image_hash") == p.get("image_hash")
    hidden = bool(p.get("hidden")) or bool(late_person)
    in_closet = None
    if owner_view:
        in_closet = bool(live) and str(live.get("user_id")) == owner and not live.get("is_archived")
    return {
        "item_id": str(p["item_id"]),
        "image_url": None if hidden else _url(p.get("image_key")),
        "image_url_small": None if hidden else _url(p.get("small_key")),
        "image_hidden": hidden,
        "category": p.get("category"),
        "item_type": p.get("item_type"),
        "dominant_color": p.get("dominant_color"),
        "deleted": bool(p.get("deleted")),
        "in_closet": in_closet,
    }


def _from_live(iid: str, live: dict | None, owner_view: bool, owner: str) -> dict:
    """Before the backfill only: the old live behaviour (+ in_closet)."""
    if not live:
        return {"item_id": iid, "deleted": True, "in_closet": False if owner_view else None}
    hidden = live.get("photo_status") == HIDDEN_STATUS
    return {
        "item_id": iid,
        "image_url": None if hidden else live.get("clean_image_url"),
        "image_url_small": None if hidden else live.get("small_url"),
        "image_hidden": hidden,
        "category": live.get("category"),
        "item_type": live.get("item_type"),
        "dominant_color": live.get("dominant_color"),
        "deleted": False,
        "in_closet": (str(live.get("user_id")) == owner and not live.get("is_archived"))
        if owner_view else None,
    }


def post_items(posts: list[dict], viewer: str | None, limit: int | None = None) -> dict[str, list[dict]]:
    """post_id -> the pieces to show, in outfit order (first `limit` only if given).
    posts need outfit_id, user_id, item_ids and post_pieces. viewer None = public web page.
    in_closet is only filled for the owner (viewer == post's user_id), else null."""
    def ids_of(post):
        ids = [str(i) for i in (post.get("item_ids") or [])]
        return ids[:limit] if limit else ids

    def snap_of(post):
        snap = sorted(post.get("post_pieces") or [], key=lambda p: p.get("position", 0))
        return snap[:limit] if limit else snap

    wanted = set()
    for post in posts:
        if has_snapshot(post):
            wanted.update(str(p["item_id"]) for p in snap_of(post))
        else:
            wanted.update(ids_of(post))
    live = _live_rows(wanted)

    out = {}
    for post in posts:
        owner = str(post.get("user_id"))
        owner_view = viewer is not None and str(viewer) == owner
        if has_snapshot(post):
            out[str(post["outfit_id"])] = [
                _from_snapshot(p, live.get(str(p["item_id"])), owner_view, owner) for p in snap_of(post)]
        else:
            out[str(post["outfit_id"])] = [
                _from_live(i, live.get(i), owner_view, owner) for i in ids_of(post)]
    return out


def post_tags(posts: list[dict]) -> dict[str, list[dict]]:
    """post_id -> [{item_id, category, item_type, dominant_color}] of what the post SHOWS
    (snapshot; live before the backfill). Pieces with no tags (deleted before the backfill)
    are left out. For search / related / recreate matching."""
    items = post_items(posts, None)
    return {pid: [{"item_id": p["item_id"], "category": p.get("category"),
                   "item_type": p.get("item_type"), "dominant_color": p.get("dominant_color")}
                  for p in ps if p.get("category") or p.get("item_type") or p.get("dominant_color")]
            for pid, ps in items.items()}


def image_urls(post: dict, limit: int | None = None) -> list[str]:
    """The visible cut-out URLs of one post, in order (share page / link preview / grid)."""
    pieces = post_items([post], None, limit).get(str(post["outfit_id"]), [])
    return [p["image_url"] for p in pieces if p.get("image_url") and not p.get("image_hidden")]
