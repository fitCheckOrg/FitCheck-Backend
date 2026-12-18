"""UPLOAD-SAFE-1 offline tests: an in-memory stand-in for Supabase + S3 (no network, no cost)."""
import sys, types, copy, uuid, logging
from datetime import datetime, timezone
from postgrest.exceptions import APIError

PK = {"closet_items": ("item_id",), "closet_drafts": ("item_id",), "upload_requests": ("user_id", "idem_key")}
DB = {"closet_items": [], "closet_drafts": [], "upload_requests": [], "profiles": []}
DELETED_FILES = []

class Res:
    def __init__(self, data, count=None): self.data, self.count = data, count

class Q:
    def __init__(self, t): self.t, self.f, self.op, self.payload, self._limit, self._order, self._single = t, [], "select", None, None, None, False
    def select(self, *_a, **_k): self.op = "select"; return self
    def eq(self, c, v): self.f.append(lambda r: str(r.get(c)) == str(v)); return self
    def gt(self, c, v): self.f.append(lambda r: r.get(c) is not None and str(r.get(c)) > str(v)); return self
    def lt(self, c, v): self.f.append(lambda r: r.get(c) is not None and str(r.get(c)) < str(v)); return self
    def in_(self, c, vs): vs = {str(x) for x in vs}; self.f.append(lambda r: str(r.get(c)) in vs); return self
    def is_(self, c, v): self.f.append(lambda r: r.get(c) is None); return self
    def gte(self, c, v): self.f.append(lambda r: r.get(c) is not None and str(r.get(c)) >= str(v)); return self
    @property
    def not_(self):                                           # CLOSET-CLEAN-1: .not_.is_(col, "null")
        q = self
        class _Not:
            def is_(self, c, v): q.f.append(lambda r: r.get(c) is not None); return q
        return _Not()
    def ilike(self, c, v): return self
    def order(self, c, desc=False): self._order = (c, desc); return self
    def limit(self, n): self._limit = n; return self
    def range(self, a, b): return self
    def maybe_single(self): self._single = True; return self
    def insert(self, d): self.op, self.payload = "insert", d; return self
    def update(self, d): self.op, self.payload = "update", d; return self
    def delete(self): self.op = "delete"; return self
    def _rows(self): return [r for r in DB.setdefault(self.t, []) if all(f(r) for f in self.f)]
    def execute(self):
        if self.op == "insert":
            row = copy.deepcopy(self.payload)
            row.setdefault("created_at", datetime.now(timezone.utc).isoformat())
            keys = PK.get(self.t, ())
            for r in DB.setdefault(self.t, []):
                if keys and all(str(r.get(k)) == str(row.get(k)) for k in keys):
                    raise APIError({"code": "23505", "message": "duplicate key", "details": "", "hint": ""})
            DB.setdefault(self.t, []).append(row); return Res([copy.deepcopy(row)])
        rows = self._rows()
        if self.op == "update":
            for r in rows: r.update(copy.deepcopy(self.payload))
            return Res([copy.deepcopy(r) for r in rows])
        if self.op == "delete":
            for r in rows: DB[self.t].remove(r)
            return Res([copy.deepcopy(r) for r in rows])
        if self._order:
            c, d = self._order; rows = sorted(rows, key=lambda r: str(r.get(c)), reverse=d)
        if self._limit is not None: rows = rows[: self._limit]
        out = [copy.deepcopy(r) for r in rows]
        if self._single: return Res(out[0] if out else None)
        return Res(out, len(out))

class FakeSupabase:
    def table(self, t): DB.setdefault(t, []); return Q(t)

def mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

class FakeStorage:
    def delete(self, key): DELETED_FILES.append(key); return True
    def key_from_url(self, u): return u.split(".amazonaws.com/")[-1] if u else None

class FreeTier(Exception): pass

def install():
    sb = FakeSupabase()
    mod("core.storage.supabase_client", supabase=sb)
    mod("core.storage.s3", storage=FakeStorage(), S3Folders=types.SimpleNamespace(WARDROBE="wardrobe"))
    state = {"limit_full": False}
    def check_free_tier_limit(uid):
        if state["limit_full"]:
            from shared.exceptions import FreeTierLimitError
            raise FreeTierLimitError("full")
    mod("core.image.validator", check_free_tier_limit=check_free_tier_limit, validate_image=lambda *a, **k: None)
    mod("shared.logger", get_logger=lambda n: logging.getLogger(n))
    mod("pipelines.outdated_pipeline", outdate_garment=lambda *a, **k: None)
    mod("pipelines.tryon_slots", slot_for_category=lambda c: "top" if c == "top" else None)
    return state
