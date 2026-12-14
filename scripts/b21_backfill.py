"""
B21 (2026-12-04): check existing closet items with the upload gate and read their
construction (closure) and material from the ORIGINAL photo.
Plan: claude/TRYON_B21_UPLOAD_GATE_CLOSURE_PLAN_2026-12-04.md, section 7.

Three steps, each resumable. Run from the FitCheckAI folder:

  python -m scripts.b21_backfill --dry-run     local only, free: person check + quality on every
                                               original; lists flagged items; prints the GPT-4o
                                               cost of the next step. Writes nothing to the DB.
  python -m scripts.b21_backfill --classify    GPT-4o on the originals that passed the person
                                               check (never on flagged ones). Results go to
                                               scripts/out/b21_backfill.json, NOT the DB.
                                               Report: closure / material found, items whose
                                               default closure changes, would-be refusals.
  python -m scripts.b21_backfill --write       applies the saved results to closet_items:
                                               gate_version + gate_result always; closure_* and
                                               material only where the source isn't "user".

Options: --user <uuid> (one account), --limit N (first N items).
Nothing is ever deleted or refused here: existing items stay in the closet.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

from core.config.settings import settings
from core.constants.garment_vocab import normalize_closure, normalize_material
from core.storage.supabase_client import supabase
from pipelines.garment_gate import (GATE_VERSION, classification_refusals, measure_quality,
                                    person_verdict, quality_refusals, working_copy)
from tryon.max_prompt import closure_for

OUT_DIR = os.path.join("scripts", "out")
CACHE = os.path.join(OUT_DIR, "b21_backfill.json")
REPORT = os.path.join(OUT_DIR, "b21_report.json")
COST_PER_CALL = 0.005            # GPT-4o, one 1024 px image, rough
COLUMNS = ("item_id, user_id, category, item_type, original_image_url, closure_type, "
           "closure_extent, closure_source, material, material_source, gate_version, is_archived")


# ---------------------------------------------------------------- helpers

def _s3():
    import boto3
    return boto3.client("s3", region_name=settings.AWS_REGION,
                        aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY)


def _download(s3, url: str) -> bytes:
    key = url.split(".amazonaws.com/")[-1].split("?")[0]
    for attempt in range(3):
        try:
            return s3.get_object(Bucket=settings.AWS_BUCKET_NAME, Key=key)["Body"].read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))


def _db(fn, tries=3):
    for attempt in range(tries):
        try:
            return fn()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _items(user: str | None, limit: int | None) -> list[dict]:
    rows, start = [], 0
    while True:
        q = supabase.table("closet_items").select(COLUMNS).order("created_at")
        if user:
            q = q.eq("user_id", user)
        page = _db(lambda: q.range(start, start + 499).execute().data) or []
        rows += page
        if len(page) < 500:
            break
        start += 500
    rows = [r for r in rows if r.get("original_image_url")]
    return rows[:limit] if limit else rows


def _load_cache() -> dict:
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = CACHE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)
    os.replace(tmp, CACHE)


def _label(row: dict) -> str:
    return f"{str(row['item_id'])[:8]} {row.get('category')}/{row.get('item_type')}"


def _local_checks(s3, row: dict) -> dict:
    """Person + quality on the original, all on this machine. Never raises."""
    try:
        rgb, jpeg = working_copy(_download(s3, row["original_image_url"]))
        quality = measure_quality(rgb)
        person = person_verdict(rgb)
        return {"ok": True, "quality": quality, "quality_refusals": quality_refusals(quality),
                "person": person, "jpeg": jpeg}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- steps

def dry_run(rows: list[dict]) -> None:
    s3 = _s3()
    flagged, quality, errors, clear = [], [], [], 0
    print(f"Local checks on {len(rows)} originals (free) ...")
    for n, row in enumerate(rows, 1):
        c = _local_checks(s3, row)
        if not c["ok"]:
            errors.append((row, c["error"]))
            print(f"  [{n}] {_label(row)}  ERROR {c['error']}")
            continue
        p = c["person"]
        mark = ""
        if p["result"] != "clear":
            flagged.append((row, p))
            mark = f"  PERSON CHECK: {p['result']} {p}"
        else:
            clear += 1
        if c["quality_refusals"]:
            quality.append((row, c["quality_refusals"], c["quality"]))
            mark += f"  WOULD REFUSE {c['quality_refusals']} {c['quality']}"
        print(f"  [{n}] {_label(row)}  blur {c['quality']['blur']}  p99 {c['quality']['p99']}"
              f"  contrast {c['quality']['contrast']}{mark}")

    print("\n=== dry run ===")
    print(f"items: {len(rows)}   person check clear: {clear}   flagged: {len(flagged)}   errors: {len(errors)}")
    if flagged:
        print("\nFLAGGED by the person check (open these originals and look - they will NOT go to GPT-4o):")
        for row, p in flagged:
            print(f"  {row['item_id']}  {row.get('category')}/{row.get('item_type')}  -> {p}")
    if quality:
        print("\nWould be refused on quality (enforce only; shadow just records):")
        for row, codes, q in quality:
            print(f"  {row['item_id']}  {row.get('category')}/{row.get('item_type')}  {codes}  {q}")
    print(f"\nNext step (--classify): {clear} GPT-4o calls ~ ${clear * COST_PER_CALL:.2f}")


def classify(rows: list[dict]) -> None:
    from workers.wardrobe.classifier import PROMPT_VERSION, classify_raw
    s3 = _s3()
    cache = _load_cache()
    todo = [r for r in rows if cache.get(str(r["item_id"]), {}).get("gate_version") != GATE_VERSION]
    new_calls = sum(1 for r in todo if cache.get(str(r["item_id"]), {}).get("seen") is None)
    print(f"{len(rows)} items, {len(rows) - len(todo)} already done, {len(todo)} to check, "
          f"at most {new_calls} new GPT-4o calls (~ ${new_calls * COST_PER_CALL:.2f}); "
          f"earlier answers are reused")
    for n, row in enumerate(todo, 1):
        iid = str(row["item_id"])
        c = _local_checks(s3, row)
        entry = {"gate_version": GATE_VERSION, "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if not c["ok"]:
            entry.update({"status": "error", "error": c["error"]})
        elif c["person"]["result"] != "clear":
            entry.update({"status": "person", "quality": c["quality"], "person": c["person"]})
        elif cache.get(iid, {}).get("seen") is not None:
            # GPT-4o already answered for this photo under an older gate version: the local
            # checks are redone, the answer is reused (no second call, no cost)
            old = cache[iid]
            person, codes, _ = classification_refusals(old["seen"])
            entry.update({k: old[k] for k in ("seen", "closure_type", "closure_extent", "material",
                                              "ai_type", "classifier") if k in old})
            entry.update({"status": "person" if person else "ok", "quality": c["quality"],
                          "person": c["person"], "refusals": c["quality_refusals"] + codes,
                          "reused_answer": True})
        else:
            try:
                raw = classify_raw(c["jpeg"], "image/jpeg")
            except Exception as e:
                entry.update({"status": "error", "error": f"classify: {type(e).__name__}: {e}"})
            else:
                person, codes, seen = classification_refusals(raw)
                ctype, extent = normalize_closure(raw.get("closure_type"), raw.get("closure_extent"))
                entry.update({
                    "status": "person" if person else "ok",
                    "quality": c["quality"], "person": c["person"], "seen": seen,
                    "refusals": c["quality_refusals"] + codes,
                    "closure_type": ctype, "closure_extent": extent,
                    "material": normalize_material(raw.get("material")),
                    "ai_type": raw.get("type"),
                    "classifier": {"prompt_version": PROMPT_VERSION, "model": settings.MODEL_NAME},
                })
        cache[iid] = entry
        _save_cache(cache)                       # after every item: safe to stop and resume
        print(f"  [{n}/{len(todo)}] {_label(row)} -> {entry['status']} "
              f"{entry.get('closure_type', '')}/{entry.get('closure_extent', '')} {entry.get('material', '')}")
    report(rows, cache)


def _after(row: dict, entry: dict) -> dict:
    """The row as it will be after --write."""
    new = dict(row)
    if entry.get("status") == "ok":
        if row.get("closure_source") != "user":
            new["closure_type"], new["closure_extent"] = entry["closure_type"], entry["closure_extent"]
        if row.get("material_source") != "user":
            new["material"] = entry["material"]
    return new


def report(rows: list[dict], cache: dict) -> None:
    status, closures, materials = Counter(), Counter(), Counter()
    changes, refusals, persons = [], [], []
    for row in rows:
        entry = cache.get(str(row["item_id"]))
        if not entry:
            status["not checked"] += 1
            continue
        status[entry["status"]] += 1
        if entry["status"] == "person":
            persons.append((row, entry.get("person"), entry.get("seen")))
            continue
        if entry["status"] != "ok":
            continue
        closures[f"{entry['closure_type']}/{entry['closure_extent']}"] += 1
        materials[entry["material"]] += 1
        before, after = closure_for(row), closure_for(_after(row, entry))
        if before != after:
            changes.append((row, before, after, entry))
        if entry.get("refusals"):
            refusals.append((row, entry["refusals"], entry.get("quality"), entry.get("seen")))

    print("\n=== report ===")
    print("status:", dict(status))
    print("closure found:", dict(closures))
    print("material found:", dict(materials))
    print(f"\nDEFAULT CLOSURE CHANGES ({len(changes)}) - only these items' render signatures change:")
    for row, before, after, entry in changes:
        print(f"  {row['item_id']}  {row.get('category')}/{row.get('item_type')}  "
              f"{before} -> {after}   (photo: {entry['closure_type']}/{entry['closure_extent']}, "
              f"AI type now: {entry.get('ai_type')})")
    if persons:
        print(f"\nPERSON ({len(persons)}) - not classified, closure left as it is:")
        for row, p, seen in persons:
            print(f"  {row['item_id']}  {row.get('category')}/{row.get('item_type')}  local {p}  gpt {seen}")
    print(f"\nWOULD BE REFUSED under enforce ({len(refusals)}) - check for false refusals:")
    for row, codes, q, seen in refusals:
        print(f"  {row['item_id']}  {row.get('category')}/{row.get('item_type')}  {codes}  {q}  {seen}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"status": status, "closure": closures, "material": materials,
                   "changes": [{"item_id": str(r["item_id"]), "before": b, "after": a}
                               for r, b, a, _ in changes]}, f, indent=1)
    print(f"\n(saved to {REPORT})")


def write(rows: list[dict]) -> None:
    cache = _load_cache()
    done = skipped = 0
    for row in rows:
        iid = str(row["item_id"])
        entry = cache.get(iid)
        if not entry or entry.get("gate_version") != GATE_VERSION or entry["status"] == "error":
            skipped += 1
            continue
        update = {"gate_version": GATE_VERSION,
                  "gate_result": {"version": GATE_VERSION, "mode": "backfill",
                                  "passed": entry["status"] == "ok" and not entry.get("refusals"),
                                  "checks": {"quality": entry.get("quality"),
                                             "person": entry.get("person"),
                                             "classification": entry.get("seen")},
                                  "refusals": entry.get("refusals", []) if entry["status"] == "ok"
                                  else ["GARMENT_ON_PERSON"],
                                  "classifier": entry.get("classifier"),
                                  "checked_at": entry.get("checked_at")}}
        from pipelines.photo_status import state_from_gate                     # B21b
        update["photo_status"], update["photo_issues"] = state_from_gate(update["gate_result"])
        if entry["status"] == "ok":
            if row.get("closure_source") != "user":
                update.update({"closure_type": entry["closure_type"],
                               "closure_extent": entry["closure_extent"], "closure_source": "ai"})
            if row.get("material_source") != "user":
                update.update({"material": entry["material"], "material_source": "ai"})
        _db(lambda: supabase.table("closet_items").update(update).eq("item_id", iid).execute())
        done += 1
    print(f"written: {done}   skipped (not classified / error / older gate): {skipped}")


def main() -> int:
    ap = argparse.ArgumentParser(description="B21 backfill: gate checks + closure + material")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--classify", action="store_true")
    mode.add_argument("--report", action="store_true", help="print the report from the saved results")
    mode.add_argument("--write", action="store_true")
    ap.add_argument("--user")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    rows = _items(args.user, args.limit)
    if args.dry_run:
        dry_run(rows)
    elif args.classify:
        classify(rows)
    elif args.report:
        report(rows, _load_cache())
    else:
        write(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
