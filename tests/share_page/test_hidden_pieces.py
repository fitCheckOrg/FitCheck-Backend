"""Share page never shows a piece whose photo has a person in it (B21b fix, 2026-12-17).
Offline: a tiny stand-in for Supabase, no network.

    python -m tests.share_page.test_hidden_pieces
"""
import sys
import types

ITEMS = [
    {"item_id": "a", "clean_image_url": "https://img/a.png", "photo_status": "ok"},
    {"item_id": "b", "clean_image_url": "https://img/b.png", "photo_status": "needs_new_photo"},
    {"item_id": "c", "clean_image_url": "https://img/c.png", "photo_status": "retake_suggested"},
    {"item_id": "d", "clean_image_url": None, "photo_status": "ok"},
    {"item_id": "e", "clean_image_url": "https://img/e.png", "photo_status": None},
]
POSTS = [
    {"outfit_id": "p1", "item_ids": ["a", "b"]},
    {"outfit_id": "p2", "item_ids": ["b"]},            # every piece hidden
    {"outfit_id": "p3", "item_ids": ["c", "e", "d"]},
]


class _Res:
    def __init__(self, data, count=None):
        self.data, self.count = data, count


class _Q:
    def __init__(self, table):
        self.table, self.ids = table, None

    def select(self, *a, **k): return self
    def in_(self, col, vals): self.ids = {str(v) for v in vals}; return self
    def eq(self, *a): return self
    def order(self, *a, **k): return self
    def limit(self, *a): return self

    def execute(self):
        if self.table == "closet_items":
            return _Res([r for r in ITEMS if self.ids is None or r["item_id"] in self.ids])
        return _Res(POSTS, len(POSTS))


fake = types.ModuleType("core.storage.supabase_client")
fake.supabase = types.SimpleNamespace(table=lambda name: _Q(name))
for name in ("core", "core.storage"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["core.storage.supabase_client"] = fake

from pipelines import share_page_pipeline as sp          # noqa: E402


def test_post_pieces_skip_hidden():
    assert sp._piece_images(["a", "b"]) == ["https://img/a.png"]
    assert sp._piece_images(["b"]) == []
    # retake_suggested / no status still show; a piece with no cut-out is skipped
    assert sp._piece_images(["c", "e", "d"]) == ["https://img/c.png", "https://img/e.png"]


def test_profile_grid_skips_hidden():
    tiles, total = sp._look_tiles("u1")
    assert total == 3
    assert tiles == [{"post_id": "p1", "images": ["https://img/a.png"]},
                     {"post_id": "p3", "images": ["https://img/c.png", "https://img/e.png"]}]
    assert all("https://img/b.png" not in t["images"] for t in tiles)


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]:
        try:
            fn()
            print(f"  pass  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc!r}")
    print(f"{2 - failed}/2 passed")
    sys.exit(1 if failed else 0)
