"""CLOSET-CLEAN-1 (2026-12-18): the tidied closet picture. Offline (in-memory Supabase / S3 /
drafts / push; the image model is replaced), no network, no cost.

    python -m tests.closet_tidy.test_tidy
"""
import os
import sys
import types
from datetime import datetime, timedelta, timezone

NOW = datetime.now(timezone.utc)
DB = {"closet_items": [], "closet_tidy": [], "profiles": [], "drafts": {}}
FILES: set = set()
PUSHED: list = []
BASE = "https://b.s3/"


class Res:
    def __init__(self, data, count=None):
        self.data, self.count = data, count


class Not:
    def __init__(self, q): self.q = q
    def is_(self, c, v): self.q.f.append(lambda r: r.get(c) is not None); return self.q


class Q:
    def __init__(self, t):
        self.t, self.f, self.op, self.payload, self.n, self.cnt, self.ord = t, [], "select", None, None, False, None
        self.not_ = Not(self)

    def select(self, *a, count=None): self.cnt = bool(count); return self
    def eq(self, c, v): self.f.append(lambda r: str(r.get(c)) == str(v)); return self
    def in_(self, c, vs): vs = {str(x) for x in vs}; self.f.append(lambda r: str(r.get(c)) in vs); return self
    def is_(self, c, v): self.f.append(lambda r: r.get(c) is None); return self
    def gte(self, c, v): self.f.append(lambda r: r.get(c) is not None and str(r.get(c)) >= str(v)); return self
    def lt(self, c, v): self.f.append(lambda r: r.get(c) is not None and str(r.get(c)) < str(v)); return self
    def order(self, c, desc=False): self.ord = (c, desc); return self
    def limit(self, n): self.n = n; return self
    def update(self, d): self.op, self.payload = "update", d; return self
    def delete(self): self.op = "delete"; return self

    def insert(self, d):
        row = {"id": f"t{len(DB[self.t]) + 1}", "created_at": NOW.isoformat(), "attempts": 0,
               "counted_at": None, "status": "queued", **d}
        DB[self.t].append(row)
        self.op = "noop"; self._ins = [dict(row)]; return self

    def execute(self):
        if self.op == "noop":
            return Res(self._ins)
        rows = [r for r in DB[self.t] if all(f(r) for f in self.f)]
        if self.op == "update":
            for r in rows:
                r.update(self.payload)
        elif self.op == "delete":
            DB[self.t] = [r for r in DB[self.t] if r not in rows]
        if self.ord:
            rows = sorted(rows, key=lambda r: r.get(self.ord[0]) or 0, reverse=self.ord[1])
        count = len(rows)
        if self.n:
            rows = rows[:self.n]
        return Res([dict(r) for r in rows], count if self.cnt else None)


class Storage:
    def public_url(self, k): return BASE + k
    def key_from_url(self, u): return u[len(BASE):] if u and u.startswith(BASE) else u
    def read(self, k): assert k in FILES, k; return b"cut"
    def upload_to_key(self, b, k, ct, cc=None): FILES.add(k); return {"key": k, "url": BASE + k}
    def delete(self, k): FILES.discard(k); return True


def mod(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m


for n in ("core", "core.storage", "core.config"):
    sys.modules.setdefault(n, types.ModuleType(n))
mod("core.config.settings", settings=types.SimpleNamespace(ENV="testing", LOG_LEVEL="WARNING",
                                                           FAL_KEY=None, MODEL_NAME="gpt-4o"))
mod("core.storage.supabase_client", supabase=types.SimpleNamespace(table=lambda t: Q(t)))
mod("core.storage.s3", storage=Storage(), S3Folders=types.SimpleNamespace(WARDROBE="wardrobe"))


def draft_get(uid, iid):
    d = DB["drafts"].get(iid)
    return d if d and d["user_id"] == uid else None


def draft_patch(uid, iid, updates):
    d = draft_get(uid, iid)
    if d:
        d["item_row"].update(updates)
    return d


mod("pipelines.closet_drafts", get=draft_get, patch=draft_patch)
mod("pipelines.render_push", _deliver=lambda uid, data, collapse: PUSHED.append(data) or "ok")


def small_key_for(k):
    k = Storage().key_from_url(k)
    return k.replace("/clean/", "/small/").rsplit(".", 1)[0] + ".webp"


def store_small(b, url):
    k = small_key_for(url); FILES.add(k); return BASE + k


mod("workers.wardrobe.small", small_key_for=small_key_for, store_small=store_small)
MAKE = {"fail": False, "calls": []}


def fake_make(b, item, model):
    MAKE["calls"].append(model)
    if MAKE["fail"]:
        raise RuntimeError("model down")
    return {"bytes": b"tidy", "width": 10, "height": 12, "usd": 0.098, "seconds": 1.0}


import workers.wardrobe.tidy as tidy_mod            # noqa: E402  (real prompt code)
tidy_mod.make_tidy = fake_make
from pipelines import closet_tidy as ct             # noqa: E402
from shared.exceptions import TidyLimitError, TidyNotReadyError, TidyQuotaError  # noqa: E402

U = "u1"


def reset():
    for k in ("closet_items", "closet_tidy", "profiles"):
        DB[k].clear()
    DB["drafts"].clear(); FILES.clear(); PUSHED.clear(); MAKE.update(fail=False, calls=[])
    for k in ("TIDY_ENABLED", "TIDY_DAILY_USD", "TIDY_UNKEPT_DAILY"):
        os.environ.pop(k, None)


def piece(iid, layout="hanging", view="front", cat="top", status="ok", h=None, draft=False, kind="t-shirt"):
    row = {"item_id": iid, "user_id": U, "category": cat, "layout": layout, "view": view,
           "photo_status": status, "image_hash": h or f"h{iid}", "item_type": kind,
           "clean_image_url": BASE + f"wardrobe/{U}/clean/{iid}.png", "cutout_url": None,
           "display_choice": "undecided", "tidy_url": None, "tidy_small_url": None}
    FILES.add(f"wardrobe/{U}/clean/{iid}.png")
    if draft:
        DB["drafts"][iid] = {"user_id": U, "item_id": iid, "item_row": row}
    else:
        DB["closet_items"].append(row)
    return row


def api_item(row):
    """What the API sends before attach (ClothingItem dump stand-in)."""
    return {**row, "asset_revision": f"md5:{row['image_hash']}",
            "image_hidden": row["photo_status"] == "needs_new_photo"}


def work():
    for job in ct._claim(5):
        ct.run_job(job)


# ---------------------------------------------------------------------------
def test_decide():
    assert ct.decide({"category": "top", "layout": "neat", "view": "front"}) == "skipped"
    assert ct.decide({"category": "top", "layout": "flat", "view": "front"}) is None      # flat but messy
    assert ct.decide({"category": "top", "layout": "hanging", "view": "front"}) is None
    assert ct.decide({"category": "top", "layout": "crumpled"}) == "needs_retake"
    assert ct.decide({"category": "bottom", "layout": "folded"}) == "needs_retake"
    assert ct.decide({"category": "top", "layout": "neat", "view": "back"}) == "needs_retake"
    assert ct.decide({"category": "top", "layout": "flat", "view": "side"}) is None
    assert ct.decide({"category": "shoes", "layout": "hanging"}) == "skipped"
    assert ct.decide({"category": "top", "photo_status": "needs_new_photo"}) == "not_allowed"
    assert ct.decide({"category": "dress", "layout": "worn"}) == "not_allowed"


def test_tidy_anyway_for_neat():
    reset()
    row = piece("n", layout="neat")
    assert ct.start_for_new(row) == "skipped" and not DB["closet_tidy"]
    it = ct.attach([api_item({**row, "tidy_state": "skipped"})])[0]
    assert it["tidy"]["status"] == "skipped" and it["tidy"]["can_start"] is True
    ct.retry(U, "n", 1)
    assert DB["closet_tidy"][0]["version"] == 1
    shoe = piece("s", cat="shoes")
    it = ct.attach([api_item({**shoe, "tidy_state": "skipped"})])[0]
    assert it["tidy"]["can_start"] is False


def test_type_guard_prompt():
    p = tidy_mod.prompt_for({"item_type": "t-shirt", "closure_type": "none"})
    assert "THIS GARMENT IS A T-SHIRT" in p and "never add a collar" in p and "no buttons and no zip" in p
    p = tidy_mod.prompt_for({"item_type": "polo shirt", "closure_type": "buttons", "closure_extent": "placket"})
    assert "buttons only at the neck" in p


def test_full_flow_kept_piece():
    reset()
    row = piece("a")
    assert ct.start_for_new(row) is None and DB["closet_tidy"][0]["model"] == "gpt-image-2.5"
    it = ct.attach([api_item(row)])[0]
    assert it["tidy"]["status"] == "pending" and "tidy_state" not in it
    work()
    it = ct.attach([api_item(row)])[0]
    v = it["tidy"]["versions"][0]
    assert it["tidy"]["status"] == "ready" and v["url"].endswith(".png") and v["small_url"].endswith(".webp")
    assert it["tidy"]["can_try_another"] is True and PUSHED[-1]["type"] == "tidy_ready"
    ct.accept(U, "a", 1)
    assert row["display_choice"] == "tidy" and row["tidy_url"] == v["url"]
    assert ct.allowance(U)["used_this_month"] == 1                    # kept piece: counted
    ct.accept(U, "a", 1)
    assert ct.allowance(U)["used_this_month"] == 1                    # never twice
    ct.use_original(U, "a")
    assert row["display_choice"] == "original" and row["tidy_url"] is None


def test_another_once_and_counted_once():
    reset()
    row = piece("a"); ct.start_for_new(row); work()
    ct.another(U, "a")
    assert DB["closet_tidy"][-1]["model"] == "nano-banana-2" and DB["closet_tidy"][-1]["version"] == 2
    try:
        ct.another(U, "a"); assert False
    except TidyLimitError:
        pass
    work()
    ct.accept(U, "a", 2); ct.accept(U, "a", 1)
    assert ct.allowance(U)["used_this_month"] == 1


def test_draft_counts_only_when_kept():
    reset()
    row = piece("d", draft=True); ct.start_for_new(row); work()
    ct.accept(U, "d", 1)
    assert row["display_choice"] == "tidy" and ct.allowance(U)["used_this_month"] == 0
    DB["closet_items"].append(dict(row)); DB["drafts"].clear()      # Keep
    ct.on_kept(U, "d")
    assert ct.allowance(U)["used_this_month"] == 1


def test_cancelled_draft_costs_nothing_and_files_go():
    reset()
    row = piece("d", draft=True); ct.start_for_new(row); work()
    keys = [k for k in FILES if "tidy_" in k]
    assert keys and ct.allowance(U)["used_this_month"] == 0
    ct.delete_for_item(U, "d")
    assert not [k for k in FILES if "tidy_" in k] and not DB["closet_tidy"]


def test_not_ready_and_quota():
    reset()
    row = piece("a"); ct.start_for_new(row)
    try:
        ct.accept(U, "a", 1); assert False
    except TidyNotReadyError:
        pass
    reset()
    for i in range(30):                                                # 30 counted this month
        DB["closet_tidy"].append({"id": f"x{i}", "user_id": U, "item_id": f"x{i}", "version": 1,
                                  "source_revision": "r", "status": "ready", "created_at": NOW.isoformat(),
                                  "counted_at": NOW.isoformat()})
    assert ct.allowance(U)["remaining"] == 0
    row = piece("b")
    assert ct.start_for_new(row) == "quota" and len(DB["closet_tidy"]) == 30
    it = ct.attach([api_item({**row, "tidy_state": "quota"})])[0]
    assert it["tidy"]["status"] == "quota"


def test_allowance_rules():
    reset()
    assert ct.allowance(U)["remaining"] == 30                         # new closet
    last = (NOW.replace(day=1) - timedelta(days=2)).isoformat()
    for i in range(30):                                                # set-up used last month
        DB["closet_tidy"].append({"id": f"x{i}", "user_id": U, "item_id": f"x{i}", "version": 1,
                                  "source_revision": "r", "status": "ready", "created_at": last, "counted_at": last})
    assert ct.allowance(U)["remaining"] == 20                         # then 20 a month
    DB["profiles"].append({"id": U, "tier": "premium"})
    assert ct.allowance(U)["remaining"] == 200


def test_money_guards():
    reset()
    os.environ["TIDY_UNKEPT_DAILY"] = "2"
    for i in range(2):
        ct.start_for_new(piece(f"p{i}"))
    assert ct.start_for_new(piece("p3")) == "limit_today"
    reset()
    os.environ["TIDY_DAILY_USD"] = "0.05"
    ct.start_for_new(piece("p1"))
    assert ct.start_for_new(piece("p2")) == "paused"
    reset()
    os.environ["TIDY_ENABLED"] = "0"
    assert ct.start_for_new(piece("p1")) == "off" and not DB["closet_tidy"]


def test_hidden_and_retake():
    reset()
    row = piece("h", status="needs_new_photo")
    assert ct.start_for_new(row) == "not_allowed" and not DB["closet_tidy"]
    it = ct.attach([api_item(row)])[0]
    assert it["tidy"]["status"] == "not_allowed" and it["tidy"]["versions"] == []
    row = piece("f", layout="folded")
    assert ct.start_for_new(row) == "needs_retake"
    it = ct.attach([api_item({**row, "tidy_state": "needs_retake"})])[0]
    assert it["tidy"]["reason"] == "folded" and not it["tidy"]["can_try_another"]


def test_worker_failure_retry_then_failed():
    reset()
    row = piece("a"); ct.start_for_new(row)
    MAKE["fail"] = True
    work()
    assert DB["closet_tidy"][0]["status"] == "queued"                 # one retry
    work()
    assert DB["closet_tidy"][0]["status"] == "failed" and PUSHED[-1]["type"] == "tidy_failed"
    MAKE["fail"] = False
    ct.retry(U, "a", 1); work()
    assert DB["closet_tidy"][0]["status"] == "ready"


def test_photo_replaced_meanwhile_and_after():
    reset()
    row = piece("a"); ct.start_for_new(row)
    job = ct._claim(1)[0]
    row["image_hash"] = "new"                                         # replaced while running
    ct.run_job(job)
    assert DB["closet_tidy"][0]["status"] == "failed" and not [k for k in FILES if "tidy_" in k]
    reset()
    row = piece("a"); ct.start_for_new(row); work(); ct.accept(U, "a", 1)
    row["image_hash"] = "new2"
    ct.on_photo_replaced(U, "a")
    assert row["display_choice"] == "undecided" and row["tidy_url"] is None
    assert [r["source_revision"] for r in DB["closet_tidy"]] == ["md5:new2"]
    assert not [k for k in FILES if "tidy_" in k]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  pass  {name}")
        except Exception as exc:
            failed += 1
            import traceback; traceback.print_exc()
            print(f"  FAIL  {name}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
