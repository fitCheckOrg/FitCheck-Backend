"""
Try-On Studio R1 (2026-11-30): the render signature, the explicit identity of a photo.

A try-on photo is ONE row in tryon_renders, found by its cache key:
    (avatar_id, avatar_version, garment_id, asset_revision, provider, model, renderer_version)
  * avatar_id + avatar_version   which avatar photo (a new upload bumps the version)
  * garment_id + asset_revision  the garment(s) and the exact file rendered (md5 of the render
                                 input); a two-piece photo is the chain key, which holds BOTH
                                 garments, both files and their order
  * provider / model / renderer_version
                                 the model and its settings (FASHN v1.6, quality, seed 42);
                                 any settings change bumps RENDERER_VERSION in tryon_pipeline.py

render_signature = sha256 of that key (the same formula render_jobs.signature has used since B2).
An outfit's signature is the key of its final step; an image's signature is the key of its own
row. So "On you ✓" <=> image.render_signature == outfit.render_signature, with nothing else
to compare. Things that don't change the photo are NOT in it: outfit_id, tray pieces (shoes,
bags, accessories, outerwear under a top), style choices (fit) and the board layout.
"""

import hashlib
import json

from core.storage.supabase_client import supabase

KEY_FIELDS = ("avatar_id", "avatar_version", "garment_id", "asset_revision",
              "provider", "model", "renderer_version")
ROW_FIELDS = "id, s3_key, " + ", ".join(KEY_FIELDS)


def signature(key: dict | None) -> str | None:
    """Signature of a cache key (a dict with KEY_FIELDS), or None."""
    if not key:
        return None
    try:
        core = {f: key[f] for f in KEY_FIELDS}
    except KeyError:
        return None
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


def row_signature(row: dict | None) -> str | None:
    """Signature of a tryon_renders row (it carries its own key columns)."""
    return signature(row) if row else None


def signatures_by_id(ids) -> dict[str, str]:
    """{tryon_renders.id: signature} for these render ids (one query)."""
    ids = sorted({str(i) for i in ids if i})
    if not ids:
        return {}
    rows = supabase.table("tryon_renders").select(ROW_FIELDS).in_("id", ids).execute().data or []
    return {str(r["id"]): row_signature(r) for r in rows}


def signatures_by_key(s3_keys) -> dict[str, str]:
    """{tryon_renders.s3_key: signature} (old looks saved before render_id existed)."""
    keys = sorted({k for k in s3_keys if k})
    if not keys:
        return {}
    rows = supabase.table("tryon_renders").select(ROW_FIELDS).in_("s3_key", keys).execute().data or []
    return {r["s3_key"]: row_signature(r) for r in rows if r.get("s3_key")}


def active_job_for(uid: str, sig: str | None) -> str | None:
    """job_id of a queued / running job of this user for this signature (any device), or None."""
    if not sig:
        return None
    rows = supabase.table("render_jobs").select("job_id").eq("user_id", uid)\
        .eq("signature", sig).in_("status", ["queued", "running"])\
        .order("created_at").limit(1).execute().data
    return str(rows[0]["job_id"]) if rows else None