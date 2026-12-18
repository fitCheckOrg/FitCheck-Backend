"""POST-SNAPSHOT-1 offline tests: in-memory stand-ins for Supabase and S3 (no network)."""
import sys
import types

BASE = "https://bucket.s3.test/"
DB = {"closet_items": [], "outfits": []}
FILES: set[str] = set()
FAIL_COPY_AFTER = {"n": None}            # make the n-th copy fail (None = never)
COPIES = {"n": 0}


class Res:
    def __init__(self, data, count=None):
        self.data, self.count = data, count


class Q:
    def __init__(self, t):
        self.t, self.f, self.op, self.payload, self._limit = t, [], "select", None, None

    def select(self, *a, **k): self.op = "select"; return self
    def eq(self, c, v): self.f.append(lambda r: str(r.get(c)) == str(v)); return self
    def neq(self, c, v): self.f.append(lambda r: str(r.get(c)) != str(v)); return self
    def in_(self, c, vs):
        vs = {str(x) for x in vs}; self.f.append(lambda r: str(r.get(c)) in vs); return self
    def is_(self, c, v): self.f.append(lambda r: r.get(c) is None); return self
    def order(self, *a, **k): return self
    def range(self, a, b): return self
    def limit(self, n): self._limit = n; return self
    def update(self, d): self.op, self.payload = "update", d; return self
    def delete(self): self.op = "delete"; return self

    def execute(self):
        rows = [r for r in DB[self.t] if all(f(r) for f in self.f)]
        if self.op == "update":
            for r in rows:
                r.update(self.payload)
        elif self.op == "delete":
            DB[self.t] = [r for r in DB[self.t] if r not in rows]
        if self._limit:
            rows = rows[:self._limit]
        return Res([dict(r) for r in rows], len(rows))


class Storage:
    def public_url(self, key): return BASE + key

    def key_from_url(self, v):
        if not v:
            return None
        return v[len(BASE):] if v.startswith(BASE) else v

    def copy(self, src, dst, content_type, cache_control=None):
        COPIES["n"] += 1
        if FAIL_COPY_AFTER["n"] is not None and COPIES["n"] >= FAIL_COPY_AFTER["n"]:
            raise RuntimeError("copy failed")
        assert src in FILES, f"copy of a missing file {src}"
        FILES.add(dst)
        return {"key": dst, "url": self.public_url(dst)}

    def delete(self, key):
        FILES.discard(key)
        return True


def install():
    for name in ("core", "core.storage", "core.config"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sb = types.ModuleType("core.storage.supabase_client")
    sb.supabase = types.SimpleNamespace(table=lambda name: Q(name))
    sys.modules["core.storage.supabase_client"] = sb
    s3 = types.ModuleType("core.storage.s3")
    s3.storage = Storage()
    s3.S3Folders = types.SimpleNamespace(WARDROBE="wardrobe")
    sys.modules["core.storage.s3"] = s3


def reset():
    DB["closet_items"].clear(); DB["outfits"].clear(); FILES.clear()
    FAIL_COPY_AFTER["n"] = None; COPIES["n"] = 0


def piece(iid, user="u1", status="ok", kind="jeans", colour="blue", cat="bottom", small=True, h=None):
    clean = f"wardrobe/{user}/clean/{iid}.png"
    sm = f"wardrobe/{user}/small/{iid}.webp"
    FILES.add(clean)
    if small:
        FILES.add(sm)
    row = {"item_id": iid, "user_id": user, "clean_image_url": BASE + clean,
           "small_url": BASE + sm if small else None, "photo_status": status,
           "image_hash": h or f"hash-{iid}", "is_archived": False, "category": cat,
           "item_type": kind, "dominant_color": colour}
    DB["closet_items"].append(row)
    return row


def post(pid, items, user="u1", pieces=None):
    row = {"outfit_id": pid, "user_id": user, "item_ids": items, "is_public": True,
           "under_review": False, "post_pieces": pieces}
    DB["outfits"].append(row)
    return row
