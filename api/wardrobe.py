from fastapi import APIRouter, UploadFile, File, Form, Query, Depends
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from typing import Optional
from uuid import UUID
from datetime import datetime, UTC
from shared.logger import get_logger
from shared.models.responses import SuccessResponse
from shared.models.enums import Category
from shared.exceptions import ClothingItemNotFoundError, ClosureInvalidError, MaterialInvalidError
from core.storage.supabase_client import supabase
from core.storage.s3 import storage
from pipelines.outdated_pipeline import outdate_garment
from pipelines.wardrobe_pipeline import run_wardrobe_pipeline
from pipelines.wardrobe_replace_pipeline import replace_photo
from shared.dependencies import get_current_user_id
from shared.models.clothing import ClothingItem
from core.constants.wardrobe_select import WARDROBE_ITEM_SELECT
from core.constants.garment_vocab import check_closure, check_material, vocab_payload

from pipelines.tryon_slots import slot_for_category

logger = get_logger(__name__)

router = APIRouter(prefix="/wardrobe", tags=["Wardrobe"])


def _with_slot(item: dict) -> dict:
    """Try-On v2 T2-1 B1: every item says which try-on slot it goes in (or null)."""
    item["tryon_slot"] = slot_for_category(item.get("category"))
    return item


class UpdateClothingItemRequest(BaseModel):
    brand: str | None = None
    material: str | None = None         # B21: a word from garment_vocab.MATERIALS
    item_type: str | None = None
    # B21 (2026-12-04): correct the garment's CONSTRUCTION (what it has), not how it is
    # worn. buttons / zip need closure_extent full | placket; none / unknown take none.
    closure_type: str | None = None
    closure_extent: str | None = None


# -- Fixed routes first (before dynamic /{item_id}) ---------------------------

@router.get("/health")
async def health():
    return { "service": "wardrobe", "version": "1.5.1", "status": "healthy" }


@router.get("/materials", response_model=SuccessResponse)
async def get_materials(user_id: UUID = Depends(get_current_user_id)):
    """2026-12-15: the material and closure words PATCH /{item_id} accepts, with display
    names, in picker order. The same list the server checks (garment_vocab.py), so the app
    never hard-codes it. `version` changes when a word or label changes."""
    return SuccessResponse(data=vocab_payload())


@router.get("/stats/summary", response_model=SuccessResponse)
async def get_wardrobe_stats(user_id: UUID = Depends(get_current_user_id)):
    """
    Closet stats.
      total, by_category -> ACTIVE items only (archived excluded)
      archived_count     -> number of archived items
    """
    logger.info(f"Get stats user={user_id}")

    result = supabase.table("closet_items")\
        .select("category, is_archived")\
        .eq("user_id", str(user_id))\
        .execute()

    counts = {}
    active_total = 0
    archived_count = 0
    for item in result.data or []:
        if item.get("is_archived"):
            archived_count += 1
            continue
        active_total += 1
        cat = item["category"]
        counts[cat] = counts.get(cat, 0) + 1

    return SuccessResponse(data={
        "total": active_total,
        "by_category": counts,
        "archived_count": archived_count
    })


# -- Collection routes --------------------------------------------------------

@router.post("/upload", response_model=SuccessResponse)
async def upload_clothing_item(
    file: UploadFile = File(...),
    user_id: UUID = Depends(get_current_user_id)
):
    """Upload and process a clothing item.
    UPLOAD-SAFE-1 Phase 0: the file is read here, the blocking pipeline runs in a worker
    thread, so other requests keep being answered during the 10-60 s upload."""
    logger.info(f"Wardrobe upload user={user_id}")
    image_bytes = await file.read()
    item = await run_in_threadpool(run_wardrobe_pipeline, image_bytes, file.content_type, str(user_id))
    return SuccessResponse(data=_with_slot(item.model_dump()))


@router.get("/", response_model=SuccessResponse)
async def get_wardrobe(
    user_id: UUID = Depends(get_current_user_id),
    category: Optional[Category] = Query(None),
    search: Optional[str] = Query(None),
    favorites_only: bool = Query(False),
    archived: Optional[bool] = Query(None),
    include_archived: bool = Query(False),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    sort: str = Query("newest")
):
    """
    Get closet items for a user.

    Archive filter:
      archived=true   -> archived items only
      archived=false  -> active items only
      (not sent)      -> legacy: include_archived=false (default) -> active only,
                         include_archived=true -> active + archived
      If both are sent, `archived` wins.
    """
    logger.info(
        f"Get wardrobe user={user_id} category={category} search={search} "
        f"archived={archived} include_archived={include_archived}"
    )

    query = supabase.table("closet_items")\
    .select(WARDROBE_ITEM_SELECT, count="exact")\
    .eq("user_id", str(user_id))

    if category:
        query = query.eq("category", category.value)
    if favorites_only:
        query = query.eq("favorite", True)

    if archived is not None:
        query = query.eq("is_archived", archived)
    elif not include_archived:
        query = query.eq("is_archived", False)

    if search:
        query = query.ilike("search_text", f"%{search}%")

    sort_map = {
        "newest": ("created_at", True),
        "oldest": ("created_at", False),
        "most_worn": ("times_worn", True),
        "least_worn": ("times_worn", False),
    }
    sort_col, sort_desc = sort_map.get(sort, ("created_at", True))
    query = query.order(sort_col, desc=sort_desc)
    query = query.range(offset, offset + limit - 1)

    result = query.execute()
    total = result.count or 0
    items = [_with_slot(ClothingItem(**row).model_dump(mode="json")) for row in result.data]
    return SuccessResponse(data={
        "items": items,
        "pagination": {
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": (offset + limit) < total
        }
    })


# -- Item routes --------------------------------------------------------------

@router.get("/{item_id}", response_model=SuccessResponse)
async def get_wardrobe_item(item_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    result = supabase.table("closet_items")\
        .select(WARDROBE_ITEM_SELECT)\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .maybe_single()\
        .execute()

    if not result or not result.data:
        raise ClothingItemNotFoundError()

    row = dict(result.data)
    image_hash = row.pop("image_hash", None)
    item = ClothingItem(**row)
    item_dict = _with_slot(item.model_dump(mode="json"))
    item_dict["asset_revision"] = f"md5:{image_hash}" if image_hash else None
    return SuccessResponse(data=item_dict)

@router.patch("/{item_id}", response_model=SuccessResponse)
async def update_wardrobe_item(
    item_id: UUID,
    body: UpdateClothingItemRequest,
    user_id: UUID = Depends(get_current_user_id)
):
    """Edit clothing item metadata.

    B21 (2026-12-04):
      material      -> must be a word from the list (400 MATERIAL_INVALID); sets material_source user
      closure_type  -> buttons | zip (+ closure_extent full | placket) | none | unknown
                       (400 CLOSURE_INVALID); sets closure_source user. The user's answer is
                       never overwritten by the AI or the backfill. Outfits read after this
                       show the new fit_defaults.closure.
    """
    logger.info(f"Update item={item_id} user={user_id}")

    updates = {}
    if body.brand is not None: updates["brand"] = body.brand
    if body.item_type is not None: updates["item_type"] = body.item_type
    if body.material is not None:
        material = check_material(body.material)
        if material is None:
            raise MaterialInvalidError()
        updates["material"] = material
        updates["material_source"] = "user"
    if body.closure_type is not None:
        pair = check_closure(body.closure_type, body.closure_extent)
        if pair is None:
            raise ClosureInvalidError()
        updates["closure_type"], updates["closure_extent"] = pair
        updates["closure_source"] = "user"
    elif body.closure_extent is not None:
        raise ClosureInvalidError("closure_extent needs closure_type in the same request.")

    if not updates:
        return SuccessResponse(data={"message": "Nothing to update"})

    result = supabase.table("closet_items")\
        .update(updates)\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .execute()

    if not result.data:
        raise ClothingItemNotFoundError()

    item = _with_slot(ClothingItem(**result.data[0]).model_dump(mode="json"))
    return SuccessResponse(data=item)



@router.post("/{item_id}/photo", response_model=SuccessResponse)
async def replace_wardrobe_photo(
    item_id: UUID,
    file: UploadFile = File(...),
    user_id: UUID = Depends(get_current_user_id),
):
    """B21b: replace this piece's photo, keeping the piece (same item_id, outfits, looks,
    wear count, your own closure / material). The new photo goes through the upload gate.
    422 gate codes (GARMENT_ON_PERSON, ...) | 409 PHOTO_DIFFERENT_ITEM | 404 not yours."""
    logger.info(f"Replace photo item={item_id} user={user_id}")
    image_bytes = await file.read()
    item = await run_in_threadpool(replace_photo, image_bytes, file.content_type,
                                   str(user_id), str(item_id))          # UPLOAD-SAFE-1 Phase 0
    return SuccessResponse(data=_with_slot(item))


@router.delete("/{item_id}", response_model=SuccessResponse)
async def delete_wardrobe_item(item_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    """Delete clothing item + S3 images (original, clean cut-out, since B14-0 the sharp
    cut-out when it is a separate file, and since IMG-THUMB-1 its small grid picture)."""
    logger.info(f"Delete item={item_id} user={user_id}")

    # Get item first
    result = supabase.table("closet_items")\
        .select("original_image_url, clean_image_url, cutout_url, small_url")\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .single()\
        .execute()

    if not result.data:
        raise ClothingItemNotFoundError()

    item = result.data

    # Delete S3 first
    keys = []
    for url_key in ["original_image_url", "clean_image_url", "cutout_url", "small_url"]:
        url = item.get(url_key)
        if url:
            key = url.split(".amazonaws.com/")[-1]
            if key not in keys:                 # new uploads: cutout_url = clean_image_url
                keys.append(key)
    for key in keys:
        storage.delete(key)
        logger.info(f"S3 deleted: {key}")

    #delete from DB
    supabase.table("closet_items")\
        .delete()\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .execute()

    # Try-On v2 B6: renders showing this piece are outdated; their files are
    # deleted unless a saved look keeps them. Never fails the delete.
    outdate_garment(user_id, item_id)

    return SuccessResponse(data={"message": "Item deleted successfully"})


@router.patch("/{item_id}/favorite", response_model=SuccessResponse)
async def toggle_favorite(item_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    result = supabase.table("closet_items")\
        .select("favorite")\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .single()\
        .execute()

    if not result.data:
        raise ClothingItemNotFoundError()

    new_status = not result.data["favorite"]

    supabase.table("closet_items")\
        .update({"favorite": new_status})\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .execute()

    return SuccessResponse(data={"item_id": str(item_id), "favorite": new_status})

@router.patch("/{item_id}/worn", response_model=SuccessResponse)
async def log_worn(item_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    """Log item as worn today"""
    logger.info(f"Log worn item={item_id} user={user_id}")

    result = supabase.table("closet_items")\
        .select("times_worn")\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .single()\
        .execute()

    if not result.data:
        raise ClothingItemNotFoundError()

    current = result.data.get("times_worn") or 0
    new_count = current + 1

    supabase.table("closet_items")\
        .update({
            "times_worn": new_count,
            "last_worn": datetime.now(UTC).isoformat()
        })\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .execute()

    return SuccessResponse(data={"item_id": str(item_id), "times_worn": new_count})


@router.patch("/{item_id}/archive", response_model=SuccessResponse)
async def toggle_archive(item_id: UUID, user_id: UUID = Depends(get_current_user_id)):
    """Toggle archive status"""
    logger.info(f"Toggle archive item={item_id} user={user_id}")

    result = supabase.table("closet_items")\
        .select("is_archived")\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .single()\
        .execute()

    if not result.data:
        raise ClothingItemNotFoundError()

    new_status = not result.data["is_archived"]

    supabase.table("closet_items")\
        .update({"is_archived": new_status})\
        .eq("item_id", str(item_id))\
        .eq("user_id", str(user_id))\
        .execute()

    return SuccessResponse(data={"item_id": str(item_id), "is_archived": new_status})
