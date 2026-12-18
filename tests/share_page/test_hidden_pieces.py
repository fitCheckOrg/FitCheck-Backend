"""Share pages: clothes only, never a piece whose photo has a person in it (B21b fix,
2026-12-17), and since POST-SNAPSHOT-1 the pictures are the post's own snapshot copies.
Offline (tests/post_snapshot/fakes.py), no network.

    python -m tests.share_page.test_hidden_pieces
"""
import sys

from tests.post_snapshot import fakes as F

F.install()
from pipelines import post_snapshot as ps                 # noqa: E402
from pipelines import share_page_pipeline as sp           # noqa: E402


def _setup():
    F.reset()
    F.piece("a"); F.piece("b", status="needs_new_photo"); F.piece("c"); F.piece("e", small=False)


def test_live_post_skips_hidden():                         # a post with no snapshot yet
    _setup()
    post = F.post("p1", ["a", "b"])
    assert sp._piece_images(post) == [F.BASE + "wardrobe/u1/clean/a.png"]
    assert sp._piece_images(F.post("p2", ["b"])) == []


def test_snapshot_post_uses_own_copies_and_skips_hidden():
    _setup()
    post = F.post("p1", ["a", "b", "gone"])
    post["post_pieces"] = ps.take("u1", "p1", post["item_ids"])
    F.FILES.discard("wardrobe/u1/clean/a.png")             # closet photo replaced / deleted
    F.DB["closet_items"] = [r for r in F.DB["closet_items"] if r["item_id"] != "a"]
    assert sp._piece_images(post) == [F.BASE + post["post_pieces"][0]["image_key"]]


def test_profile_grid():
    _setup()
    p1 = F.post("p1", ["a", "b"])
    p1["post_pieces"] = ps.take("u1", "p1", p1["item_ids"])
    F.post("p2", ["b"])                                     # every piece hidden -> no tile
    F.post("p3", ["c", "e", "gone"])                        # live fallback
    tiles, total = sp._look_tiles("u1")
    assert total == 3
    assert tiles == [{"post_id": "p1", "images": [F.BASE + p1["post_pieces"][0]["image_key"]]},
                     {"post_id": "p3", "images": [F.BASE + "wardrobe/u1/clean/c.png",
                                                  F.BASE + "wardrobe/u1/clean/e.png"]}]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  pass  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
