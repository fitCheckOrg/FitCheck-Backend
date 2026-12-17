"""UPLOAD-SAFE-1 offline test of the wardrobe routes: drafts, Keep, Discard, Idempotency-Key,
status lookup, the 5-draft cap and the expiry sweep. No network, no cost.
Run from FitCheckAI:  python tests/upload_safe/test_api.py   -> ends with ALL PASSED"""
import sys, os, uuid, threading, time
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))
import fakes
state = fakes.install()
from fakes import mod, DB, DELETED_FILES
from uuid import UUID
from fastapi import Query

async def get_current_user_id(user_id: UUID = Query(...)): return user_id
mod("shared.dependencies", get_current_user_id=get_current_user_id)

CALLS = {"pipeline": 0}
from shared.exceptions import GarmentGateRefusedError, BackgroundRemovalUnavailableError, FitCheckException

def fake_pipeline(image_bytes, content_type, user_id, draft=False):
    CALLS["pipeline"] += 1
    if image_bytes == b"person": raise GarmentGateRefusedError("GARMENT_ON_PERSON", "Lay it flat")
    if image_bytes == b"busy": raise BackgroundRemovalUnavailableError()
    if image_bytes.startswith(b"slow"): time.sleep(1.0)
    from shared.models.clothing import ClothingItem
    iid = str(uuid.uuid4())
    row = {"item_id": iid, "user_id": user_id, "original_image_url": f"https://x.amazonaws.com/wardrobe/{user_id}/original/{iid}.png",
           "clean_image_url": f"https://x.amazonaws.com/wardrobe/{user_id}/clean/{iid}.png", "category": "top", "item_type": "polo shirt",
           "colors": ["green"], "dominant_color": "green", "pattern": "solid", "style": "casual", "seasons": ["summer"],
           "occasions": ["everyday"], "pairs_well_with": [], "image_width": 10, "image_height": 10, "classification_confidence": 0.9,
           "favorite": False, "times_worn": 0, "is_archived": False, "image_hash": "abc", "photo_status": "ok", "photo_issues": [],
           "small_url": f"https://x.amazonaws.com/wardrobe/{user_id}/small/{iid}.webp", "cutout_url": None}
    keys = [f"wardrobe/{user_id}/original/{iid}.png", f"wardrobe/{user_id}/clean/{iid}.png", f"wardrobe/{user_id}/small/{iid}.webp"]
    if draft:
        from pipelines.closet_drafts import create
        held = create(row, keys)
        item = ClothingItem(**row); item.is_draft = True
        item.draft_expires_at = __import__("datetime").datetime.fromisoformat(held["expires_at"])
    else:
        DB["closet_items"].append(dict(row, created_at="2026-12-17T00:00:00+00:00"))
        item = ClothingItem(**row)
    return item

mod("pipelines.wardrobe_pipeline", run_wardrobe_pipeline=fake_pipeline)
def fake_replace(image_bytes, content_type, uid, iid):
    from shared.exceptions import ClothingItemNotFoundError
    if not any(r["item_id"] == iid for r in DB["closet_items"]): raise ClothingItemNotFoundError()
    return {"item_id": iid, "category": "top"}
mod("pipelines.wardrobe_replace_pipeline", replace_photo=fake_replace)

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import api.wardrobe as W
app = FastAPI()
@app.exception_handler(FitCheckException)
async def h(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"success": False, "error": {"code": exc.code, "message": exc.message}}, headers=exc.headers)
app.include_router(W.router, prefix="/api")
c = TestClient(app)
U = str(uuid.uuid4()); U2 = str(uuid.uuid4())
q = f"user_id={U}"
def up(data=b"shirt", draft=True, key=None, user=U):
    h = {"Idempotency-Key": key} if key else {}
    return c.post(f"/api/wardrobe/upload?user_id={user}", files={"file": ("a.jpg", data, "image/jpeg")}, data={"draft": "true" if draft else "false"}, headers=h)
ok = lambda cond, msg: print(("PASS " if cond else "FAIL ") + msg) or (cond or sys.exit(1))

# T1 draft upload invisible
r = up(); d = r.json()["data"]
ok(r.status_code == 200 and d["is_draft"] is True and d["draft_expires_at"], "T1 draft upload -> is_draft + expiry")
lst = c.get(f"/api/wardrobe/?{q}").json()["data"]["items"]
ok(all(i["item_id"] != d["item_id"] for i in lst) and len(DB["closet_items"]) == 0, "T1 draft not in GET /wardrobe nor closet_items")
g = c.get(f"/api/wardrobe/{d['item_id']}?{q}")
ok(g.status_code == 200 and g.json()["data"]["is_draft"] is True and g.json()["data"]["tryon_slot"] == "top", "T1 owner GET returns the draft")
ok(c.get(f"/api/wardrobe/{d['item_id']}?user_id={U2}").status_code == 404, "T1 other user GET -> 404")
for path, m in [("favorite","patch"),("worn","patch"),("archive","patch")]:
    rr = getattr(c, m)(f"/api/wardrobe/{d['item_id']}/{path}?{q}")
    ok(rr.status_code == 409 and rr.json()["error"]["code"] == "ITEM_IS_DRAFT", f"T1 {path} on draft -> 409 ITEM_IS_DRAFT")
rr = c.post(f"/api/wardrobe/{d['item_id']}/photo?{q}", files={"file": ("a.jpg", b"x", "image/jpeg")})
ok(rr.status_code == 409 and rr.json()["error"]["code"] == "ITEM_IS_DRAFT", "T1 photo on draft -> 409 ITEM_IS_DRAFT")
# PATCH draft
rr = c.patch(f"/api/wardrobe/{d['item_id']}?{q}", json={"material": "cotton"})
ok(rr.status_code == 200 and rr.json()["data"]["material"] == "cotton" and rr.json()["data"]["is_draft"], "PATCH draft -> updated, still draft")
# T2 keep
DB_BEFORE_KEEP = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
k = c.post(f"/api/wardrobe/{d['item_id']}/keep?{q}")
kd = k.json()["data"]
ok(k.status_code == 200 and kd["is_draft"] is False and kd["material"] == "cotton" and kd["draft_expires_at"] is None, "T2 keep -> kept, patch carried over")
ok(len(DB["closet_items"]) == 1 and len(DB["closet_drafts"]) == 0, "T2 row moved: 1 closet row, 0 drafts")
ok(DB["closet_items"][0]["created_at"] >= DB_BEFORE_KEEP, "T2 created_at = keep time (set by the database at Keep)")
k2 = c.post(f"/api/wardrobe/{d['item_id']}/keep?{q}")
ok(k2.status_code == 200 and k2.json()["data"]["item_id"] == d["item_id"] and len(DB["closet_items"]) == 1, "T2 keep again -> 200 same item, no copy")
ok(c.post(f"/api/wardrobe/{uuid.uuid4()}/keep?{q}").status_code == 404, "T2 keep unknown -> 404")
# T3 discard
r = up(); d3 = r.json()["data"]; before = len(DELETED_FILES)
dl = c.delete(f"/api/wardrobe/{d3['item_id']}?{q}")
ok(dl.status_code == 200 and len(DB["closet_drafts"]) == 0 and len(DELETED_FILES) - before == 3, "T3 delete draft -> row + 3 files gone")
ok(c.get(f"/api/wardrobe/{d3['item_id']}?{q}").status_code == 404, "T3 GET after discard -> 404")
ok(c.delete(f"/api/wardrobe/{uuid.uuid4()}?{q}").status_code == 404, "F5 delete unknown -> 404 (not 500)")
ok(c.post(f"/api/wardrobe/{d3['item_id']}/keep?{q}").status_code == 404, "keep after discard -> 404")
# T4 no draft -> closet
n = len(DB["closet_items"]); r = up(draft=False)
ok(r.status_code == 200 and r.json()["data"]["is_draft"] is False and len(DB["closet_items"]) == n + 1, "T4 draft=false -> straight into closet")
# free tier on keep
r = up(); d5 = r.json()["data"]; state["limit_full"] = True
k = c.post(f"/api/wardrobe/{d5['item_id']}/keep?{q}")
ok(k.status_code == 403 and len(DB["closet_drafts"]) == 1, "keep with full closet -> 403, draft stays")
state["limit_full"] = False; c.delete(f"/api/wardrobe/{d5['item_id']}?{q}")
# T5 idempotent success
key = str(uuid.uuid4()); CALLS["pipeline"] = 0
a = up(key=key); b = up(key=key)
ok(a.status_code == 200 and b.status_code == 200 and a.json()["data"]["item_id"] == b.json()["data"]["item_id"] and CALLS["pipeline"] == 1 and len(DB["closet_drafts"]) == 1, "T5 same key twice -> same draft, pipeline once")
# replay after keep -> kept item
c.post(f"/api/wardrobe/{a.json()['data']['item_id']}/keep?{q}")
b2 = up(key=key)
ok(b2.status_code == 200 and b2.json()["data"]["is_draft"] is False, "T5 replay after keep -> the kept piece")
# T7 reused key with other photo
r = up(data=b"other", key=key)
ok(r.status_code == 422 and r.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED", "T7 same key, other photo -> 422 IDEMPOTENCY_KEY_REUSED")
r = up(draft=False, key=key)
ok(r.status_code == 422 and r.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED", "T7 same key, other endpoint mode -> 422")
# T8 refusal remembered
key2 = str(uuid.uuid4()); CALLS["pipeline"] = 0
a = up(data=b"person", key=key2); b = up(data=b"person", key=key2)
ok(a.status_code == 422 and b.status_code == 422 and b.json()["error"]["code"] == "GARMENT_ON_PERSON" and CALLS["pipeline"] == 1, "T8 refusal replayed, no second check")
# 503 not remembered
key3 = str(uuid.uuid4()); CALLS["pipeline"] = 0
a = up(data=b"busy", key=key3); b = up(data=b"busy", key=key3)
ok(a.status_code == 503 and b.status_code == 503 and CALLS["pipeline"] == 2, "503 not remembered -> retry runs fresh")
# T9 lookup
lk = c.get(f"/api/wardrobe/upload-requests/{key}?{q}").json()["data"]
ok(lk["status"] == "stored" and lk["item"]["is_draft"] is False, "T9 lookup stored -> item")
lk = c.get(f"/api/wardrobe/upload-requests/{key2}?{q}").json()["data"]
ok(lk["status"] == "refused" and lk["error"]["code"] == "GARMENT_ON_PERSON", "T9 lookup refused -> error")
ok(c.get(f"/api/wardrobe/upload-requests/{uuid.uuid4()}?{q}").json()["data"]["status"] == "unknown", "T9 lookup random -> unknown")
ok(c.get(f"/api/wardrobe/upload-requests/{key}?user_id={U2}").json()["data"]["status"] == "unknown", "T9 lookup other user -> unknown")
ok(c.get(f"/api/wardrobe/upload-requests/{key3}?{q}").json()["data"]["status"] == "unknown", "T9 lookup after 503 -> unknown (safe to retry)")
# T6 in progress
key4 = str(uuid.uuid4()); res = {}
t = threading.Thread(target=lambda: res.setdefault("a", up(data=b"slow1", key=key4)))
t.start(); time.sleep(0.3)
mid = up(data=b"slow1", key=key4)
lkmid = c.get(f"/api/wardrobe/upload-requests/{key4}?{q}").json()["data"]
t.join()
ok(mid.status_code == 409 and mid.json()["error"]["code"] == "REQUEST_IN_PROGRESS" and mid.headers.get("retry-after") == "5", "T6 same key while running -> 409 REQUEST_IN_PROGRESS + Retry-After")
ok(lkmid["status"] == "processing" and lkmid["retry_after"] == 5, "T9 lookup while running -> processing")
ok(res["a"].status_code == 200, "T6 first request still succeeds")
# stale claim takeover
key5 = str(uuid.uuid4())
DB["upload_requests"].append({"user_id": U, "idem_key": key5, "route": "upload:draft", "fingerprint": __import__("hashlib").sha256(b"shirt").hexdigest(),
  "status": "processing", "started_at": "2026-12-16T00:00:00+00:00", "expires_at": "2099-01-01T00:00:00+00:00"})
r = up(key=key5)
ok(r.status_code == 200 and r.json()["data"]["is_draft"], "stale claim (>10 min) taken over -> runs")
# bad key
r = up(key="bad key!")
ok(r.status_code == 400 and r.json()["error"]["code"] == "IDEMPOTENCY_KEY_INVALID", "bad key -> 400")
# T11 cap 5
for row in list(DB["closet_drafts"]): c.delete(f"/api/wardrobe/{row['item_id']}?{q}")
ids = []
for i in range(6):
    ids.append(up().json()["data"]["item_id"]); time.sleep(0.01)
live = [r["item_id"] for r in DB["closet_drafts"] if r["user_id"] == U]
ok(len(live) == 5 and ids[0] not in live and ids[5] in live, "T11 6th draft -> oldest gone, 5 left")
# T10 expiry sweep
from pipelines import closet_drafts as CD
DB["closet_drafts"][0]["expires_at"] = "2020-01-01T00:00:00+00:00"; exp_id = DB["closet_drafts"][0]["item_id"]
ok(c.get(f"/api/wardrobe/{exp_id}?{q}").status_code == 404, "T10 expired draft reads as gone before the sweep")
before = len(DELETED_FILES); n = CD.sweep()
ok(n == 1 and all(r["item_id"] != exp_id for r in DB["closet_drafts"]) and len(DELETED_FILES) - before == 3, "T10 sweep removes expired row + files")
# sweep never deletes files of a kept piece
d6 = up().json()["data"]; c.post(f"/api/wardrobe/{d6['item_id']}/keep?{q}")
DB["closet_drafts"].append({"item_id": d6["item_id"], "user_id": U, "item_row": {}, "image_keys": ["k1","k2"], "created_at": "2026-12-17T00:00:00+00:00", "expires_at": "2020-01-01T00:00:00+00:00"})
before = len(DELETED_FILES); CD.sweep()
ok(len(DELETED_FILES) == before, "sweep: leftover draft of a kept piece -> row only, files kept")
print("ALL PASSED")
