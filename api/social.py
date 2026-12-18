from fastapi import APIRouter, Query, Depends
from uuid import UUID
from shared.logger import get_logger
from shared.models.responses import SuccessResponse
from shared.exceptions import FitCheckException
from core.storage.supabase_client import supabase
import os
import re
from pydantic import BaseModel
from typing import Literal
from datetime import datetime, timedelta, timezone
from shared.dependencies import get_current_user_id
from shared.models.enums import DiscoverCategory
from pipelines.users_pipeline import (
    build_users, unknown_user, _following_set, _encode_cursor, _decode_cursor,
)
from pipelines.safety_pipeline import (
    excluded_user_ids, is_blocked_either_way, not_interested_post_ids, not_in,
    mark_not_interested, unmark_not_interested, report_post,
)
from pipelines.comments_pipeline import bulk_comment_summary, mentions_for, require_handle
from pipelines.activity_pipeline import record, record_reaction
from pipelines.insights_pipeline import bulk_share_counts
from pipelines.share_page_pipeline import share_url
from pipelines import post_snapshot
from starlette.concurrency import run_in_threadpool



logger = get_logger(__name__)

router = APIRouter(prefix="/social", tags=["Social"])
# A6: five reactions, in display order. One reaction per user per post.
REACTION_TYPES = ("love", "fire", "clean", "bold", "wear")
VALID_REACTIONS = set(REACTION_TYPES)


def _empty_counts() -> dict:
    return {r: 0 for r in REACTION_TYPES}



class ReactRequest(BaseModel):
    reaction: str


MAX_CAPTION_LEN = 220


class PublishPostRequest(BaseModel):
    caption: str | None = None
    category: DiscoverCategory | None = None
    show_score: bool = True
    comments_enabled: bool = True


class ReportRequest(BaseModel):
    reason: str
    note: str | None = None


class EditPostRequest(BaseModel):
    caption: str | None = None
    category: DiscoverCategory | None = None
    show_score: bool | None = None
    comments_enabled: bool | None = None

@router.get("/health")
async def health():
    return { "service": "social", "version": "1.21.0", "status": "healthy" }


@router.post("/follow/{target_user_id}", response_model=SuccessResponse)
async def follow_user(
    target_user_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """Follow another user"""
    if str(target_user_id) == str(user_id):
        raise FitCheckException(
            "You can't follow yourself.",
            code="INVALID_FOLLOW", status_code=400
        )

    logger.info(f"Follow - follower={user_id} following={target_user_id}")

    user_result = supabase.table("profiles")\
        .select("id")\
        .eq("id", str(target_user_id))\
        .limit(1)\
        .execute()

    # E18: you can't follow someone you blocked / who blocked you.
    if not user_result.data or is_blocked_either_way(target_user_id, user_id):
        raise FitCheckException(
            "User not found.", code="USER_NOT_FOUND", status_code=404
        )

    existing = supabase.table("follows")\
        .select("follower_id")\
        .eq("follower_id", str(user_id))\
        .eq("following_id", str(target_user_id))\
        .execute()

    if existing.data:
        return SuccessResponse(data={
            "message": "Already following",
            "following_id": str(target_user_id),
            "is_following": True,
            **_get_follow_counts(str(target_user_id))
        })

    result = supabase.table("follows")\
        .insert({
            "follower_id": str(user_id),
            "following_id": str(target_user_id)
        })\
        .execute()

    if not result.data:
        raise FitCheckException(
            "Failed to follow user.", code="DATABASE_ERROR", status_code=500
        )

    record(target_user_id, user_id, "followed")              # D15

    counts = _get_follow_counts(str(target_user_id))

    return SuccessResponse(data={
        "message": "Now following",
        "following_id": str(target_user_id),
        "is_following": True,
        **counts
    })


@router.delete("/follow/{target_user_id}", response_model=SuccessResponse)
async def unfollow_user(
    target_user_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """Unfollow a user"""
    logger.info(f"Unfollow - follower={user_id} following={target_user_id}")

    supabase.table("follows")\
        .delete()\
        .eq("follower_id", str(user_id))\
        .eq("following_id", str(target_user_id))\
        .execute()

    counts = _get_follow_counts(str(target_user_id))

    return SuccessResponse(data={
        "message": "Unfollowed",
        "following_id": str(target_user_id),
        "is_following": False,
        **counts
    })


@router.get("/followers", response_model=SuccessResponse)
async def get_followers(
    user_id: UUID = Depends(get_current_user_id),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Get list of users following this user"""
    result = supabase.table("follows")\
        .select("follower_id, created_at, profiles!follows_follower_id_fkey(id, full_name)", count="exact")\
        .eq("following_id", str(user_id))\
        .order("created_at", desc=True)\
        .range(offset, offset + limit - 1)\
        .execute()

    followers = result.data or []
    total = result.count or 0

    return SuccessResponse(data={
        "followers": followers,
        "pagination": {
            "total": total, "limit": limit, "offset": offset,
            "has_more": (offset + limit) < total
        }
    })


@router.get("/following", response_model=SuccessResponse)
async def get_following(
    user_id: UUID = Depends(get_current_user_id),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Get list of users this user follows"""
    result = supabase.table("follows")\
        .select("following_id, created_at, profiles!follows_following_id_fkey(id, full_name)", count="exact")\
        .eq("follower_id", str(user_id))\
        .order("created_at", desc=True)\
        .range(offset, offset + limit - 1)\
        .execute()

    following = result.data or []
    total = result.count or 0

    return SuccessResponse(data={
        "following": following,
        "pagination": {
            "total": total, "limit": limit, "offset": offset,
            "has_more": (offset + limit) < total
        }
    })


def _get_follow_counts(user_id: str) -> dict:
    """Shared helper - returns current followers/following counts for a user."""
    followers = supabase.table("follows")\
        .select("follower_id", count="exact")\
        .eq("following_id", user_id).execute()

    following = supabase.table("follows")\
        .select("following_id", count="exact")\
        .eq("follower_id", user_id).execute()

    return {
        "followers_count": followers.count or 0,
        "following_count": following.count or 0
    }


@router.post("/reactions/{outfit_id}", response_model=SuccessResponse)
async def react_to_outfit(
    outfit_id: UUID,
    body: ReactRequest,
    user_id: UUID = Depends(get_current_user_id)
):
    """Add or update a reaction on an outfit. One reaction per user per outfit."""
    if body.reaction not in VALID_REACTIONS:
        raise FitCheckException(
            f"Invalid reaction. Must be one of: {', '.join(REACTION_TYPES)}.",
            code="INVALID_REACTION", status_code=400
        )

    post = _require_visible_outfit(str(outfit_id), str(user_id))

    logger.info(f"React - outfit={outfit_id} user={user_id} reaction={body.reaction}")

    result = supabase.table("outfit_reactions")\
        .upsert({
            "outfit_id": str(outfit_id),
            "user_id": str(user_id),
            "reaction": body.reaction,
            # B12: reacted_at = when you last reacted / changed reaction.
            "created_at": datetime.now(timezone.utc).isoformat(),
        }, on_conflict="outfit_id,user_id")\
        .execute()

    if not result.data:
        raise FitCheckException(
            "Failed to save reaction.", code="DATABASE_ERROR", status_code=500
        )

    counts = _get_reaction_counts(str(outfit_id))
    record_reaction(post["user_id"], user_id, str(outfit_id), body.reaction,
                    counts["total_reactions"])                # D15

    return SuccessResponse(data={
        "outfit_id": str(outfit_id),
        "reaction": body.reaction,
        **counts
    })


@router.delete("/reactions/{outfit_id}", response_model=SuccessResponse)
async def remove_reaction(
    outfit_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """Remove your reaction from an outfit"""
    logger.info(f"Remove reaction - outfit={outfit_id} user={user_id}")

    supabase.table("outfit_reactions")\
        .delete()\
        .eq("outfit_id", str(outfit_id))\
        .eq("user_id", str(user_id))\
        .execute()

    counts = _get_reaction_counts(str(outfit_id))

    return SuccessResponse(data={
        "outfit_id": str(outfit_id),
        "reaction": None,
        **counts
    })


@router.get("/reactions/{outfit_id}", response_model=SuccessResponse)
async def get_reactions(
    outfit_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """
    Get reaction counts for an outfit. If user_id is provided,
    also returns that user's current reaction (or null).
    """
    counts = _get_reaction_counts(str(outfit_id))

    my_reaction = None
    if user_id:
        result = supabase.table("outfit_reactions")\
            .select("reaction")\
            .eq("outfit_id", str(outfit_id))\
            .eq("user_id", str(user_id))\
            .execute()
        if result.data:
            my_reaction = result.data[0]["reaction"]

    return SuccessResponse(data={
        "outfit_id": str(outfit_id),
        "my_reaction": my_reaction,
        **counts
    })


def _require_visible_outfit(outfit_id: str, user_id: str) -> dict:
    """404 unless the outfit exists AND is public or belongs to the caller.
    E18: also 404 when it's under review or its creator is blocked either way
    (unless it's the caller's own)."""
    res = supabase.table("outfits")\
        .select("outfit_id, user_id, is_public, under_review")\
        .eq("outfit_id", outfit_id)\
        .limit(1)\
        .execute()
    row = res.data[0] if res.data else None
    mine = bool(row) and str(row.get("user_id")) == user_id
    if not row or not (row.get("is_public") or mine) or (not mine and (
            row.get("under_review") or is_blocked_either_way(row["user_id"], user_id))):
        raise FitCheckException(
            "Outfit not found.", code="OUTFIT_NOT_FOUND", status_code=404
        )
    return row


def _get_reaction_counts(outfit_id: str) -> dict:
    """Shared helper - returns reaction counts by type for an outfit."""
    counts = _empty_counts()

    result = supabase.table("outfit_reactions")\
        .select("reaction")\
        .eq("outfit_id", outfit_id)\
        .execute()

    for row in (result.data or []):
        r = row.get("reaction")
        if r in counts:
            counts[r] += 1

    return {"reaction_counts": counts, "total_reactions": sum(counts.values())}


FEED_FIELDS = (
    "outfit_id, user_id, overall_score, overall_grade, "
    "item_ids, occasion, name, created_at, published_at, is_public, category, "
    "caption, caption_mentions, ai_highlights, show_score, under_review, comments_enabled, "
    "post_pieces"                     # POST-SNAPSHOT-1: read by _decorate_posts, never sent
)


@router.get("/feed", response_model=SuccessResponse)
async def get_discover_feed(
    user_id: UUID = Depends(get_current_user_id),
    sort: Literal["recent", "popular", "trending", "following"] = Query("recent"),
    category: DiscoverCategory | None = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """
    Browse public outfits from the community.
    sort=recent    -> newest posts first (by published_at)
    sort=popular   -> most reactions ever first (across ALL posts, not per page)
    sort=trending  -> most reactions in the last 7 days first, then newest.
                      TRENDING-CITY-1: + region_label (viewer's city when it has
                      >= TRENDING_REGION_MIN_POSTS posts this week - then only
                      that city's posts) and updated_at
    sort=following -> public outfits only from users you follow, newest first
    """
    logger.info(f"Get feed - user={user_id} sort={sort} category={category}")

    feed_fields = FEED_FIELDS
    # E18: never show blocked / hidden people, posts I'm not interested in,
    # or posts under review.
    excluded = excluded_user_ids(user_id)
    skipped_posts = not_interested_post_ids(user_id)

    if sort in ("popular", "trending"):
        return _ranked_feed(sort, category, limit, offset, str(user_id), excluded, skipped_posts)

    if sort == "following":
        follows_result = supabase.table("follows")\
            .select("following_id")\
            .eq("follower_id", str(user_id))\
            .execute()
        following_ids = [f["following_id"] for f in (follows_result.data or [])
                         if str(f["following_id"]) not in excluded]

        if not following_ids:
            return SuccessResponse(data={
                "outfits": [],
                "pagination": {"total": 0, "limit": limit, "offset": offset, "has_more": False}
            })

        query = supabase.table("outfits")\
            .select(feed_fields, count="exact")\
            .eq("is_public", True)\
            .in_("user_id", following_ids)\
            .order("published_at", desc=True, nullsfirst=False)\
            .range(offset, offset + limit - 1)

    else:
        query = supabase.table("outfits")\
            .select(feed_fields, count="exact")\
            .eq("is_public", True)\
            .order("published_at", desc=True, nullsfirst=False)\
            .range(offset, offset + limit - 1)

    if category:
        query = query.eq("category", category.value)
    query = not_in(query, "user_id", excluded)
    query = not_in(query, "outfit_id", skipped_posts)
    query = query.eq("under_review", False)

    result = query.execute()
    outfits = result.data or []
    total = result.count or 0

    _decorate_posts(outfits, str(user_id))

    return SuccessResponse(data={
        "outfits": outfits,
        "pagination": {
            "total": total, "limit": limit, "offset": offset,
            "has_more": (offset + limit) < total
        }
    })
# TRENDING-CITY-1: "Trending in <city>" when the viewer's city has enough posts
# this week; otherwise the global list. Env TRENDING_REGION_MIN_POSTS overrides.
TRENDING_REGION_MIN_POSTS = int(os.getenv("TRENDING_REGION_MIN_POSTS") or 12)
TRENDING_WINDOW_DAYS = 7
REGION_USERS_CAP = 200          # ids go in the URL; move to a SQL view when cities get big


def _trending_region(viewer_id: str, excluded: set[str]) -> tuple[str | None, list[str]]:
    """(city label, ids of users in that city) or (None, []) for the global list.
    City = the viewer's profile city (B10), matched case-insensitively."""
    row = supabase.table("profiles").select("city").eq("id", viewer_id).limit(1).execute().data
    city = " ".join(str((row[0].get("city") if row else "") or "").split())
    if not city:
        return None, []
    people = supabase.table("profiles").select("id").ilike("city", city)\
        .limit(REGION_USERS_CAP).execute().data or []
    ids = [str(r["id"]) for r in people if str(r["id"]) not in excluded]
    if not ids:
        return None, []
    since = (datetime.now(timezone.utc) - timedelta(days=TRENDING_WINDOW_DAYS)).isoformat()
    recent = supabase.table("outfits").select("outfit_id", count="exact")\
        .in_("user_id", ids).eq("is_public", True).eq("under_review", False)\
        .gte("published_at", since).limit(1).execute().count or 0
    if recent < TRENDING_REGION_MIN_POSTS:
        return None, []
    return city, ids


def _ranked_feed(sort: str, category, limit: int, offset: int, user_id: str,
                 excluded: set[str] = frozenset(), skipped_posts: set[str] = frozenset()
                 ) -> SuccessResponse:
    """
    A8: popular / trending, ranked in the database across ALL public posts
    (view public_post_rank), then the page's posts are loaded and decorated.
    Ties: newest post first.
    """
    metric = "total_reactions" if sort == "popular" else "reactions_7d"
    region, region_ids = (None, [])
    if sort == "trending":
        region, region_ids = _trending_region(user_id, set(excluded))

    rq = supabase.table("public_post_rank")\
        .select("outfit_id", count="exact")
    if region_ids:
        rq = rq.in_("user_id", region_ids)                # TRENDING-CITY-1
    if category:
        rq = rq.eq("category", category.value)
    rq = not_in(rq, "user_id", excluded)
    rq = not_in(rq, "outfit_id", skipped_posts)
    ranked = rq.order(metric, desc=True)\
        .order("published_at", desc=True, nullsfirst=False)\
        .range(offset, offset + limit - 1)\
        .execute()

    ids = [r["outfit_id"] for r in (ranked.data or [])]
    total = ranked.count or 0

    outfits = []
    if ids:
        rows = supabase.table("outfits").select(FEED_FIELDS)\
            .in_("outfit_id", ids).eq("is_public", True)\
            .eq("under_review", False).execute().data or []
        by_id = {r["outfit_id"]: r for r in rows}
        outfits = [by_id[i] for i in ids if i in by_id]   # keep the ranked order

    _decorate_posts(outfits, user_id)

    data = {
        "outfits": outfits,
        "pagination": {
            "total": total, "limit": limit, "offset": offset,
            "has_more": (offset + limit) < total
        }
    }
    if sort == "trending":
        # TRENDING-CITY-1: the city name when the list is that city's, else null
        # ("Trending this week"). Ranked live, so updated_at = now.
        data["region_label"] = region
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
    return SuccessResponse(data=data)


def _decorate_posts(outfits: list[dict], user_id: str) -> None:
    """
    Turn raw public outfit rows into feed/post items, in place.
    Shared by GET /feed and GET /posts/{id} so both return the same shape.
    """
    outfit_ids = [o["outfit_id"] for o in outfits]
    creator_ids = list({o["user_id"] for o in outfits})

    excluded = excluded_user_ids(user_id) if outfits else set()
    reaction_counts_by_outfit, reactors_by_outfit = _get_bulk_reactions(outfit_ids)
    previews = _pick_reacted_by_previews(reactors_by_outfit, user_id, excluded)
    # C13: comment_count counts top-level comments + replies.
    comment_counts, top_comments = bulk_comment_summary(outfits, str(user_id), excluded)
    preview_ids = {u for ids in previews.values() for u in ids}
    creators = build_users(list(set(creator_ids) | preview_ids), user_id)
    # POST-SNAPSHOT-1: the pieces as they were when the post was published (live only for
    # a post without a snapshot, before the backfill). in_closet is filled for the owner only.
    items_by_post = post_snapshot.post_items(outfits, str(user_id))
    my_reactions = _get_bulk_my_reactions(outfit_ids, user_id)
    my_saved = _get_bulk_saved_status(outfit_ids, user_id)
    my_collections = _get_bulk_collection_ids(outfit_ids, user_id)
    share_counts = bulk_share_counts(outfit_ids)                  # E19

    for outfit in outfits:
        oid = outfit["outfit_id"]
        creator_id = outfit["user_id"]

        counts = reaction_counts_by_outfit.get(oid, _empty_counts())
        outfit["reaction_counts"] = counts
        outfit["total_reactions"] = sum(counts.values())

        # B9: the shared user shape {user_id, display_name, handle,
        # avatar_url (null), is_following, is_me} - see users_pipeline.
        creator = creators.get(str(creator_id)) or unknown_user(creator_id, user_id)
        outfit["creator"] = creator

        item_ids = outfit.get("item_ids") or []
        outfit.pop("post_pieces", None)              # stored keys / hashes are never sent
        # Pieces in outfit order (A1), from the post's snapshot (POST-SNAPSHOT-1): closet
        # edits, replace photo, archive and delete no longer change a published post.
        # {deleted: true} only for pieces already gone before the snapshot backfill.
        outfit["items"] = items_by_post.get(str(oid), [])
        # Kept for older app builds: first two cut-out images.
        outfit["cover_images"] = [
            p["image_url"] for p in outfit["items"][:2] if p.get("image_url")
        ]
        outfit["image_count"] = len(item_ids)

        outfit["my_reaction"] = my_reactions.get(oid)
        # B12: up to 2 OTHER people who reacted - people I follow first,
        # then the most recent. Never me (my_reaction covers me).
        outfit["reacted_by_preview"] = [
            creators.get(u) or unknown_user(u, user_id) for u in previews.get(oid, [])
        ]
        outfit["is_saved"] = oid in my_saved
        # A7: which of the VIEWER's collections already hold this post.
        outfit["collection_ids"] = my_collections.get(oid, [])
        outfit["is_following_creator"] = creator["is_following"]
        outfit["is_mine"] = creator_id == user_id

        outfit["comment_count"] = comment_counts.get(str(oid), 0)
        outfit["top_comments"] = top_comments.get(str(oid), [])
        outfit["comments_enabled"] = outfit.get("comments_enabled") is not False
        outfit["share_count"] = share_counts.get(str(oid), 0)
        outfit["share_url"] = share_url(oid)                      # E20
        # MENTION-CAPTION-1: tappable @handles in the caption (UTF-16 offsets).
        # People the viewer blocked / hid (or who blocked them) aren't linked.
        outfit["caption_mentions"] = [
            m for m in (outfit.get("caption_mentions") or [])
            if outfit.get("caption") and str(m.get("user_id")) not in excluded
        ]

        _apply_score_visibility(outfit)


@router.get("/posts/{post_id}", response_model=SuccessResponse)
async def get_post(
    post_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """
    A4: one post, same shape as a feed item.
    404 POST_NOT_FOUND if it doesn't exist or isn't public (deleted or
    unpublished) - for everyone, including the owner.
    """
    result = supabase.table("outfits")\
        .select(FEED_FIELDS)\
        .eq("outfit_id", str(post_id))\
        .eq("is_public", True)\
        .limit(1)\
        .execute()

    row = result.data[0] if result.data else None
    if row and str(row["user_id"]) != str(user_id) and (
            row.get("under_review") or is_blocked_either_way(row["user_id"], user_id)):
        row = None                                   # E18
    if not row:
        raise FitCheckException(
            "This post isn't available.", code="POST_NOT_FOUND", status_code=404
        )

    posts = [row]
    _decorate_posts(posts, str(user_id))
    return SuccessResponse(data=posts[0])


# ---------------------------------------------------------------- B12 who reacted

@router.get("/posts/{post_id}/reactions", response_model=SuccessResponse)
async def get_post_reactors(
    post_id: UUID,
    type: str | None = Query(None),
    cursor: str | None = Query(None),
    limit: int = Query(30, ge=1, le=50),
    user_id: UUID = Depends(get_current_user_id)
):
    """
    B12: who reacted. totals = counts per type + all (never filtered by `type`).
    items newest first; on the first page MY row comes first (if I reacted,
    and it matches `type`). Keyset cursor on (reacted_at, user_id).
    """
    pid, me = str(post_id), str(user_id)
    post = supabase.table("outfits").select("outfit_id, user_id, is_public, under_review")\
        .eq("outfit_id", pid).limit(1).execute().data
    mine = bool(post) and str(post[0].get("user_id")) == me
    if not post or not (post[0].get("is_public") or mine) or (not mine and (
            post[0].get("under_review") or is_blocked_either_way(post[0]["user_id"], me))):
        raise FitCheckException(
            "This post isn't available.", code="POST_NOT_FOUND", status_code=404
        )
    if type is not None and type not in VALID_REACTIONS:
        raise FitCheckException(
            f"Invalid reaction. Must be one of: {', '.join(REACTION_TYPES)}.",
            code="INVALID_REACTION", status_code=400
        )

    counts = _get_reaction_counts(pid)["reaction_counts"]
    totals = {**counts, "all": sum(counts.values())}

    query = supabase.table("outfit_reactions")\
        .select("user_id, reaction, created_at")\
        .eq("outfit_id", pid).neq("user_id", me)
    query = not_in(query, "user_id", excluded_user_ids(me))        # E18
    if type:
        query = query.eq("reaction", type)
    if cursor:
        ts, uid = _decode_cursor(cursor)
        query = query.or_(f'created_at.lt."{ts}",and(created_at.eq."{ts}",user_id.lt.{uid})')
    rows = query.order("created_at", desc=True).order("user_id", desc=True)\
        .limit(limit + 1).execute().data or []
    has_more = len(rows) > limit
    rows = rows[:limit]

    if not cursor:                                   # my row first, first page only
        mine = supabase.table("outfit_reactions")\
            .select("user_id, reaction, created_at")\
            .eq("outfit_id", pid).eq("user_id", me).limit(1).execute().data
        if mine and (not type or mine[0]["reaction"] == type):
            rows = mine + rows

    people = build_users([r["user_id"] for r in rows], me)
    items = [{
        "user": people.get(str(r["user_id"])) or unknown_user(r["user_id"], me),
        "reaction_type": r["reaction"],
        "reacted_at": r["created_at"],
    } for r in rows]

    next_cursor = None
    if has_more:
        last = rows[-1]
        next_cursor = _encode_cursor(str(last["created_at"]), str(last["user_id"]))
    return SuccessResponse(data={"totals": totals, "items": items, "next_cursor": next_cursor})


# ---------------------------------------------------------------- E18 safety (posts)

@router.post("/posts/{post_id}/not-interested", response_model=SuccessResponse)
async def post_not_interested(post_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    return SuccessResponse(data=mark_not_interested(user_id, post_id))


@router.delete("/posts/{post_id}/not-interested", response_model=SuccessResponse)
async def delete_not_interested(post_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    return SuccessResponse(data=unmark_not_interested(user_id, post_id))


@router.post("/posts/{post_id}/report", response_model=SuccessResponse)
async def post_report(post_id: UUID, body: ReportRequest,
                      user_id: UUID = Depends(get_current_user_id)):
    return SuccessResponse(data=report_post(user_id, post_id, body.reason, body.note))


def _clean_caption(caption) -> str | None:
    text = " ".join(str(caption or "").split())
    if len(text) > MAX_CAPTION_LEN:
        raise FitCheckException(
            f"Caption must be {MAX_CAPTION_LEN} characters or fewer.",
            code="CAPTION_TOO_LONG", status_code=400
        )
    return text or None


def _caption_mentions(caption: str | None, author: str) -> list[dict]:
    """MENTION-CAPTION-1: same rules as comments (C13) - unknown handles and
    people blocked either way / hidden by you stay plain text. You are never
    notified about mentioning yourself (activity skips it)."""
    return mentions_for(caption, author)


def _notify_caption_mentions(post_id: str, author: str, mentions: list) -> None:
    """Tell everyone mentioned. Activity keeps one row per (caption, person) and
    never repeats it, so calling this on every save notifies each person once -
    and a save that failed half-way still notifies on the next save.
    Removing a mention doesn't un-notify."""
    for uid in {str(m["user_id"]) for m in mentions}:
        record(uid, author, "mentioned", post_id=post_id)


def _own_outfit(outfit_id: str, user_id: str) -> dict:
    res = supabase.table("outfits")\
        .select("outfit_id, is_public, published_at, item_ids, post_pieces")\
        .eq("outfit_id", outfit_id).eq("user_id", user_id)\
        .limit(1).execute()
    if not res.data:
        raise FitCheckException(
            "Outfit not found.", code="OUTFIT_NOT_FOUND", status_code=404
        )
    return res.data[0]


def _post_response(post_id: str, user_id: str) -> SuccessResponse:
    res = supabase.table("outfits").select(FEED_FIELDS)\
        .eq("outfit_id", post_id).limit(1).execute()
    posts = res.data or []
    _decorate_posts(posts, user_id)
    return SuccessResponse(data=posts[0])


@router.post("/posts/{post_id}", response_model=SuccessResponse)
async def publish_post(
    post_id: UUID,
    body: PublishPostRequest,
    user_id: UUID = Depends(get_current_user_id)
):
    """
    A5: publish one of your saved outfits to Discover (or re-publish it with
    new settings). post_id = the outfit's outfit_id. Returns the post (feed shape).
    POST-SNAPSHOT-1: going public copies every piece into the post (pictures + tags);
    503 POST_SNAPSHOT_FAILED (nothing published) if the copies fail.
    HANDLE-REQ-1: 403 HANDLE_REQUIRED if you have no @handle yet.
    """
    uid, pid = str(user_id), str(post_id)
    require_handle(uid)                                 # HANDLE-REQ-1: 403 HANDLE_REQUIRED
    current = _own_outfit(pid, uid)
    caption = _clean_caption(body.caption)
    mentions = _caption_mentions(caption, uid)
    updates = {
        "is_public": True,
        "caption": caption,
        "caption_mentions": mentions,
        "category": body.category.value if body.category else None,
        "show_score": body.show_score,
        "comments_enabled": body.comments_enabled,
    }
    newly = not current.get("is_public") or not current.get("published_at")
    if newly:
        updates["published_at"] = datetime.now(timezone.utc).isoformat()

    # POST-SNAPSHOT-1: a post shows its pieces as they are NOW, at publish time. Taken when
    # the post goes public (or a public post has none yet); kept when only its settings
    # change. Copies are made BEFORE the post goes public: a failure publishes nothing
    # (503 POST_SNAPSHOT_FAILED).
    old_pieces = current.get("post_pieces")
    new_pieces = None
    if newly or not post_snapshot.has_snapshot(current):
        new_pieces = await run_in_threadpool(post_snapshot.take, uid, pid, current.get("item_ids"))
        updates.update(post_snapshot.fields(new_pieces))
    try:
        supabase.table("outfits").update(updates)\
            .eq("outfit_id", pid).eq("user_id", uid).execute()
    except Exception:
        if new_pieces is not None:
            post_snapshot.delete_files(post_snapshot.files_of(new_pieces))
        raise
    if new_pieces is not None and old_pieces:
        post_snapshot.delete_files(post_snapshot.files_of(old_pieces))   # a stale earlier one
    _notify_caption_mentions(pid, uid, mentions)
    logger.info(f"Publish post - outfit={pid} user={uid}")
    return _post_response(pid, uid)


@router.patch("/posts/{post_id}", response_model=SuccessResponse)
async def edit_post(
    post_id: UUID,
    body: EditPostRequest,
    user_id: UUID = Depends(get_current_user_id)
):
    """
    A5: edit a published post. Only the fields you send change.
    caption "" clears it. 404 POST_NOT_FOUND if not yours or not published.
    """
    uid, pid = str(user_id), str(post_id)
    current = _own_outfit(pid, uid)
    if not current.get("is_public"):
        raise FitCheckException(
            "This post isn't available.", code="POST_NOT_FOUND", status_code=404
        )

    sent = body.model_fields_set
    updates = {}
    new_mentions = None
    if "caption" in sent:
        updates["caption"] = _clean_caption(body.caption)
        new_mentions = _caption_mentions(updates["caption"], uid)
        updates["caption_mentions"] = new_mentions
    if "category" in sent:
        updates["category"] = body.category.value if body.category else None
    if "show_score" in sent and body.show_score is not None:
        updates["show_score"] = body.show_score
    if "comments_enabled" in sent and body.comments_enabled is not None:
        updates["comments_enabled"] = body.comments_enabled

    if updates:
        supabase.table("outfits").update(updates)\
            .eq("outfit_id", pid).eq("user_id", uid).execute()
    if new_mentions is not None:
        _notify_caption_mentions(pid, uid, new_mentions)
    return _post_response(pid, uid)


@router.delete("/posts/{post_id}", response_model=SuccessResponse)
async def delete_post(
    post_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """
    A5: take a post off Discover. The outfit itself stays in your Lookbook.
    Removes the post's reactions, comments (C13) and other users' bookmarks
    of it, and clears caption + published_at. Idempotent.
    POST-SNAPSHOT-1: its snapshot (post_pieces + its own picture copies) is deleted too;
    publishing again later takes a new one.
    """
    uid, pid = str(user_id), str(post_id)
    current = _own_outfit(pid, uid)

    supabase.table("outfits").update({
        "is_public": False, "caption": None, "caption_mentions": [], "published_at": None,
        **post_snapshot.fields(None),                       # POST-SNAPSHOT-1
    }).eq("outfit_id", pid).eq("user_id", uid).execute()
    post_snapshot.delete_files(post_snapshot.files_of(current.get("post_pieces")))

    reactions = supabase.table("outfit_reactions").delete()\
        .eq("outfit_id", pid).execute()
    saves = supabase.table("saved_outfits").delete()\
        .eq("outfit_id", pid).neq("user_id", uid).execute()
    comments = supabase.table("comments").delete().eq("post_id", pid).execute()

    logger.info(f"Delete post - outfit={pid} user={uid}")
    return SuccessResponse(data={
        "post_id": pid,
        "deleted": True,
        "reactions_removed": len(reactions.data or []),
        "saves_removed": len(saves.data or []),
        "comments_removed": len(comments.data or []),
    })


# Public "why this works" note (A3). The stored AI texts are written TO the
# owner ("your minimalist style", "complements your athletic build"), so they
# can reveal the owner's style settings or body. Only sentences that talk
# purely about the clothes are allowed into a public post.
_PRIVATE_WORDS = re.compile(
    r"\b(you|your|yours|you're|youre|yourself|"
    r"build|body|bodies|shape|figure|frame|physique|height|tall|short|petite|"
    r"weight|waist|hips?|shoulders?|chest|bust|torso|legs?|arms?|skin|"
    r"complexion|undertone|tone)\b",
    re.IGNORECASE,
)
MAX_PUBLIC_NOTE_SENTENCES = 2


def _public_note(highlights) -> str | None:
    clean = []
    for sentence in (highlights or []):
        text = str(sentence or "").strip()
        if text and not _PRIVATE_WORDS.search(text):
            clean.append(text)
        if len(clean) >= MAX_PUBLIC_NOTE_SENTENCES:
            break
    return " ".join(clean) or None


def _apply_score_visibility(outfit: dict) -> None:
    """
    A3: the creator chooses whether the score + note are shown on the post.
    show_score defaults to True. When False, score, grade and note are null.
    The raw ai_summary / ai_highlights / ai_personalization_note are never
    sent in social responses (see _public_note).
    """
    note = _public_note(outfit.pop("ai_highlights", None))
    show = outfit.get("show_score")
    show = True if show is None else bool(show)
    outfit["show_score"] = show
    outfit["ai_summary"] = note if show else None
    if not show:
        outfit["overall_score"] = None
        outfit["overall_grade"] = None


PREVIEW_SIZE = 2


def _get_bulk_reactions(outfit_ids: list[str]) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """One query: counts by type per outfit, and reactor user_ids per outfit (newest first)."""
    counts: dict[str, dict] = {oid: _empty_counts() for oid in outfit_ids}
    reactors: dict[str, list[str]] = {oid: [] for oid in outfit_ids}
    if not outfit_ids:
        return counts, reactors

    rows = supabase.table("outfit_reactions")\
        .select("outfit_id, user_id, reaction, created_at")\
        .in_("outfit_id", outfit_ids)\
        .order("created_at", desc=True)\
        .execute().data or []

    for row in rows:
        oid, r = row["outfit_id"], row["reaction"]
        if oid in counts and r in counts[oid]:
            counts[oid][r] += 1
            reactors[oid].append(str(row["user_id"]))
    return counts, reactors


def _pick_reacted_by_previews(reactors_by_outfit: dict[str, list[str]],
                              viewer_id: str, excluded: set[str] = frozenset()
                              ) -> dict[str, list[str]]:
    """Per outfit: up to PREVIEW_SIZE reactor ids, people the viewer follows first.
    Never the viewer, never blocked / hidden people (E18)."""
    skip = set(excluded) | {viewer_id}
    everyone = list({u for ids in reactors_by_outfit.values() for u in ids if u not in skip})
    followed = _following_set(viewer_id, everyone)
    out = {}
    for oid, ids in reactors_by_outfit.items():
        others = [u for u in ids if u not in skip]
        ordered = [u for u in others if u in followed] + [u for u in others if u not in followed]
        out[oid] = ordered[:PREVIEW_SIZE]
    return out


def _get_bulk_item_details(item_ids: list[str]) -> dict[str, dict]:
    """
    Fetch the public piece info for many wardrobe items in one query.
    Only the clean cut-out image and descriptive tags - nothing personal.
    IMG-THUMB-1 (2026-12-13): + image_url_small (640 px WebP grid picture; null until made
    -> the app uses image_url). Used by posts, Activity, collection covers and Fit Notes.
    B21b (2026-12-13): a piece whose photo has a person in it (photo_status needs_new_photo)
    sends no picture at all - image_url / image_url_small null, image_hidden true.
    """
    if not item_ids:
        return {}

    result = supabase.table("closet_items")\
        .select("item_id, clean_image_url, small_url, photo_status, category, item_type, dominant_color, "
                "display_choice, tidy_url, tidy_small_url")\
        .in_("item_id", item_ids)\
        .execute()

    def _pic(row, small: bool):
        """CLOSET-CLEAN-1: the picture the closet shows (tidied if accepted, else the original)."""
        if row.get("photo_status") == "needs_new_photo":
            return None
        if row.get("display_choice") == "tidy" and row.get("tidy_url"):
            return (row.get("tidy_small_url") or row.get("tidy_url")) if small else row.get("tidy_url")
        return row.get("small_url") if small else row.get("clean_image_url")

    return {
        row["item_id"]: {
            "item_id": row["item_id"],
            "image_url": _pic(row, False),
            "image_url_small": _pic(row, True),
            "image_hidden": row.get("photo_status") == "needs_new_photo",            # B21b
            "category": row.get("category"),
            "item_type": row.get("item_type"),
            "dominant_color": row.get("dominant_color"),
            "deleted": False,
        }
        for row in (result.data or [])
    }


def _get_bulk_my_reactions(outfit_ids: list[str], user_id: str) -> dict[str, str]:
    """Fetch the current user's reaction (if any) on each outfit in one query."""
    if not outfit_ids:
        return {}

    result = supabase.table("outfit_reactions")\
        .select("outfit_id, reaction")\
        .eq("user_id", user_id)\
        .in_("outfit_id", outfit_ids)\
        .execute()

    return {row["outfit_id"]: row["reaction"] for row in (result.data or [])}


def _get_bulk_saved_status(outfit_ids: list[str], user_id: str) -> set[str]:
    """Fetch which of these outfits the current user has bookmarked, in one query."""
    if not outfit_ids:
        return set()

    result = supabase.table("saved_outfits")\
        .select("outfit_id")\
        .eq("user_id", user_id)\
        .in_("outfit_id", outfit_ids)\
        .execute()

    return {row["outfit_id"] for row in (result.data or [])}


def _get_bulk_collection_ids(outfit_ids: list[str], user_id: str) -> dict[str, list[str]]:
    """A7: post_id -> ids of the viewer's collections that contain it (one query)."""
    if not outfit_ids:
        return {}

    result = supabase.table("collection_entries")\
        .select("post_id, collection_id")\
        .eq("user_id", user_id)\
        .in_("post_id", outfit_ids)\
        .execute()

    found: dict[str, list[str]] = {}
    for row in (result.data or []):
        found.setdefault(row["post_id"], []).append(row["collection_id"])
    return found


@router.post("/save/{outfit_id}", response_model=SuccessResponse)
async def save_outfit_bookmark(
    outfit_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """Bookmark an outfit for later"""
    logger.info(f"Save outfit - outfit={outfit_id} user={user_id}")

    _require_visible_outfit(str(outfit_id), str(user_id))

    existing = supabase.table("saved_outfits")\
        .select("outfit_id")\
        .eq("user_id", str(user_id))\
        .eq("outfit_id", str(outfit_id))\
        .execute()

    if existing.data:
        return SuccessResponse(data={"message": "Already saved", "outfit_id": str(outfit_id)})

    result = supabase.table("saved_outfits")\
        .insert({
            "user_id": str(user_id),
            "outfit_id": str(outfit_id)
        })\
        .execute()

    if not result.data:
        raise FitCheckException(
            "Failed to save outfit.", code="DATABASE_ERROR", status_code=500
        )

    return SuccessResponse(data={"message": "Outfit saved", "outfit_id": str(outfit_id)})


@router.delete("/save/{outfit_id}", response_model=SuccessResponse)
async def remove_saved_outfit(
    outfit_id: UUID,
    user_id: UUID = Depends(get_current_user_id)
):
    """Remove a bookmarked outfit"""
    logger.info(f"Unsave outfit - outfit={outfit_id} user={user_id}")

    supabase.table("saved_outfits")\
        .delete()\
        .eq("user_id", str(user_id))\
        .eq("outfit_id", str(outfit_id))\
        .execute()

    return SuccessResponse(data={"message": "Outfit removed from saved", "outfit_id": str(outfit_id)})


@router.get("/saved", response_model=SuccessResponse)
async def get_saved_outfits(
    user_id: UUID = Depends(get_current_user_id),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Get outfits this user has bookmarked"""
    result = supabase.table("saved_outfits")\
        .select("outfit_id, created_at, outfits(outfit_id, user_id, overall_score, overall_grade, item_ids, occasion, name, is_public)", count="exact")\
        .eq("user_id", str(user_id))\
        .order("created_at", desc=True)\
        .range(offset, offset + limit - 1)\
        .execute()

    # Never show someone else's outfit once it's no longer public.
    saved = [
        row for row in (result.data or [])
        if row.get("outfits") and (
            row["outfits"].get("is_public")
            or str(row["outfits"].get("user_id")) == str(user_id)
        )
    ]
    total = result.count or 0

    return SuccessResponse(data={
        "saved_outfits": saved,
        "pagination": {
            "total": total, "limit": limit, "offset": offset,
            "has_more": (offset + limit) < total
        }
    })
