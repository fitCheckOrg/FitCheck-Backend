"""POST-SNAPSHOT-1: a post shows its pieces as they were when it was published.
Offline (fakes.py), no network, no cost.

    python -m tests.post_snapshot.test_post_snapshot
"""
import sys

from tests.post_snapshot import fakes as F

F.install()
from pipelines import post_snapshot as ps          # noqa: E402
from shared.exceptions import PostSnapshotFailedError   # noqa: E402


def _publish(pid, items, user="u1"):
    post = F.post(pid, items, user)
    post["post_pieces"] = ps.take(user, pid, items)
    return post


def _row(iid):
    return next(r for r in F.DB["closet_items"] if r["item_id"] == iid)


def test_take_copies_own_files():
    F.reset()
    F.piece("a"); F.piece("b", kind="polo shirt", cat="top", colour="pink")
    post = _publish("p1", ["a", "b"])
    keys = ps.files_of(post["post_pieces"])
    stamp = keys[0].split("_")[-2]
    assert keys == [f"wardrobe/u1/clean/post_p1_{stamp}_0.png", f"wardrobe/u1/small/post_p1_{stamp}_0.webp",
                    f"wardrobe/u1/clean/post_p1_{stamp}_1.png", f"wardrobe/u1/small/post_p1_{stamp}_1.webp"]
    assert all(k in F.FILES for k in keys)
    items = ps.post_items([post], "viewer")["p1"]
    assert items[0]["image_url"] == F.BASE + keys[0]
    again = ps.take("u1", "p1", ["a", "b"])                    # a new snapshot never reuses a name
    assert not set(ps.files_of(again)) & set(keys)
    assert items[1]["item_type"] == "polo shirt" and items[1]["dominant_color"] == "pink"


def test_closet_changes_never_change_the_post():
    F.reset()
    F.piece("a"); F.piece("b"); F.piece("c")
    post = _publish("p1", ["a", "b", "c"])
    before = ps.post_items([post], "viewer")["p1"]
    # replace photo of a (new file, new hash, old file deleted), edit b, archive + delete c
    r = _row("a"); F.FILES.discard("wardrobe/u1/clean/a.png")
    r.update(clean_image_url=F.BASE + "wardrobe/u1/clean/a2.png", image_hash="new")
    _row("b").update(item_type="cargo trousers", dominant_color="green")
    _row("c")["is_archived"] = True
    F.DB["closet_items"] = [x for x in F.DB["closet_items"] if x["item_id"] != "c"]
    after = ps.post_items([post], "viewer")["p1"]
    for x, y in zip(before, after):
        for k in ("image_url", "image_url_small", "item_type", "dominant_color", "deleted", "image_hidden"):
            assert x[k] == y[k], (k, x[k], y[k])
    assert all(k in F.FILES for k in ps.files_of(post["post_pieces"]))   # own copies survive


def test_person_photo_never_copied():
    F.reset()
    F.piece("a", status="needs_new_photo"); F.piece("b")
    post = _publish("p1", ["a", "b"])
    a = post["post_pieces"][0]
    assert a["hidden"] is True and a["image_key"] is None and a["small_key"] is None
    items = ps.post_items([post], None)["p1"]
    assert items[0]["image_url"] is None and items[0]["image_hidden"] is True
    assert not any("post_p1_" in k and k.endswith("_0.png") for k in F.FILES)


def test_person_found_later_same_photo_hides():
    F.reset()
    F.piece("a")
    post = _publish("p1", ["a"])
    _row("a")["photo_status"] = "needs_new_photo"              # same photo, flagged later
    assert ps.post_items([post], None)["p1"][0]["image_hidden"] is True
    _row("a").update(photo_status="ok", image_hash="replaced")  # replaced since: post keeps its copy
    item = ps.post_items([post], None)["p1"][0]
    assert item["image_hidden"] is False and item["image_url"].endswith("_0.png") and "post_p1_" in item["image_url"]
    _row("a").update(photo_status="needs_new_photo")            # the NEW photo is bad: not the post's
    assert ps.post_items([post], None)["p1"][0]["image_hidden"] is False


def test_in_closet_owner_only():
    F.reset()
    F.piece("a"); F.piece("b")
    post = _publish("p1", ["a", "b"])
    _row("b")["is_archived"] = True
    mine = ps.post_items([post], "u1")["p1"]
    assert [p["in_closet"] for p in mine] == [True, False]
    theirs = ps.post_items([post], "someone")["p1"]
    assert [p["in_closet"] for p in theirs] == [None, None]
    F.DB["closet_items"] = [x for x in F.DB["closet_items"] if x["item_id"] != "a"]
    assert ps.post_items([post], "u1")["p1"][0]["in_closet"] is False


def test_copy_failure_publishes_nothing():
    F.reset()
    F.piece("a"); F.piece("b")
    before = set(F.FILES)
    F.FAIL_COPY_AFTER["n"] = 4                                 # 4th copy fails (twice: + retry)
    try:
        ps.take("u1", "p1", ["a", "b"])
        assert False, "should have failed"
    except PostSnapshotFailedError as exc:
        assert exc.code == "POST_SNAPSHOT_FAILED" and exc.status_code == 503
    assert F.FILES == before                                   # copied files removed


def test_missing_piece_and_no_small_and_others_items():
    F.reset()
    F.piece("a", small=False)
    F.piece("x", user="u2")                                    # someone else's piece
    post = _publish("p1", ["a", "gone", "x"])
    a, gone, x = post["post_pieces"]
    assert a["image_key"] and a["small_key"] is None
    assert gone["deleted"] is True and x["deleted"] is True    # never copies another user's piece
    items = ps.post_items([post], None)["p1"]
    assert items[1]["deleted"] is True and items[1].get("image_url") is None


def test_clear_deletes_files_and_columns():
    F.reset()
    F.piece("a")
    post = _publish("p1", ["a"])
    F.DB["outfits"][0]["post_pieces"] = post["post_pieces"]
    keys = ps.files_of(post["post_pieces"])
    ps.clear("p1", "u1")
    assert not any(k in F.FILES for k in keys)
    assert F.DB["outfits"][0]["post_pieces"] is None and F.DB["outfits"][0]["snapshot_at"] is None
    assert "wardrobe/u1/clean/a.png" in F.FILES               # the closet's own file untouched


def test_fallback_live_before_backfill():
    F.reset()
    F.piece("a"); F.piece("b", status="needs_new_photo")
    post = F.post("p1", ["a", "b", "gone"])                    # post_pieces None
    items = ps.post_items([post], "u1")["p1"]
    assert items[0]["image_url"] == F.BASE + "wardrobe/u1/clean/a.png" and items[0]["in_closet"] is True
    assert items[1]["image_hidden"] is True and items[1]["image_url"] is None
    assert items[2] == {"item_id": "gone", "deleted": True, "in_closet": False}


def test_tags_limit_and_image_urls():
    F.reset()
    F.piece("a", colour="black", kind="jacket", cat="outerwear"); F.piece("b", status="needs_new_photo")
    post = _publish("p1", ["a", "b", "gone"])
    tags = ps.post_tags([post])["p1"]
    assert [t["item_id"] for t in tags] == ["a", "b"]          # deleted (no tags) left out
    assert tags[0]["dominant_color"] == "black"
    assert ps.image_urls(post) == [F.BASE + post["post_pieces"][0]["image_key"]]
    assert len(ps.post_items([post], None, limit=1)["p1"]) == 1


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
