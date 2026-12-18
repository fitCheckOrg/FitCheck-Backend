"""KEEP-TYPES-1 (2026-12-17): every endpoint that returns a piece sends the same types.
asset_revision is always the string "md5:<image_hash>" (list, upload, GET, keep, draft,
replace photo); numbers stay numbers. Offline, no network.

    python -m tests.wardrobe_types.test_item_types
"""
import sys

from shared.models.clothing import ClothingItem

ROW = {
    "item_id": "11111111-1111-4111-8111-111111111111",
    "user_id": "22222222-2222-4222-8222-222222222222",
    "original_image_url": "https://x/o.jpg", "clean_image_url": "https://x/c.png",
    "category": "top", "item_type": "polo shirt", "colors": ["pink"], "dominant_color": "pink",
    "pattern": "solid", "style": "casual", "seasons": ["summer"], "occasions": ["everyday"],
    "pairs_well_with": [], "image_width": 800, "image_height": 1000,
    "classification_confidence": 0.9, "times_worn": 3, "cutout_width": 600, "cutout_height": 900,
    "image_hash": "abc123", "photo_status": "ok",
}


def test_list_row_gets_string_revision():
    out = ClothingItem(**ROW).model_dump(mode="json")
    assert out["asset_revision"] == "md5:abc123"


def test_types_are_numbers():
    out = ClothingItem(**ROW).model_dump(mode="json")
    for k in ("image_width", "image_height", "cutout_width", "cutout_height", "times_worn"):
        assert isinstance(out[k], int) and not isinstance(out[k], bool), k
    assert isinstance(out["classification_confidence"], float)
    # strings from the database (e.g. numeric columns) still come out as numbers
    out2 = ClothingItem(**{**ROW, "image_width": "800", "classification_confidence": "1"}).model_dump(mode="json")
    assert out2["image_width"] == 800 and out2["classification_confidence"] == 1.0


def test_no_hash_is_null_and_explicit_wins():
    row = {k: v for k, v in ROW.items() if k != "image_hash"}
    assert ClothingItem(**row).model_dump(mode="json")["asset_revision"] is None
    assert ClothingItem(**{**ROW, "asset_revision": "md5:other"}).model_dump(mode="json")["asset_revision"] == "md5:other"


def test_display_picture():
    """CLOSET-CLEAN-1: display_* = the accepted tidied picture, else the original; hidden photos
    send neither."""
    base = {**ROW, "cutout_url": "https://x/cut.png", "small_url": "https://x/small.webp"}
    out = ClothingItem(**base).model_dump(mode="json")
    assert out["display_url"] == "https://x/cut.png" and out["display_small_url"] == "https://x/small.webp"
    assert "tidy_url" not in out and out["display_choice"] == "undecided"
    tidy = {**base, "display_choice": "tidy", "tidy_url": "https://x/t.png", "tidy_small_url": "https://x/t.webp"}
    out = ClothingItem(**tidy).model_dump(mode="json")
    assert out["display_url"] == "https://x/t.png" and out["display_small_url"] == "https://x/t.webp"
    assert out["clean_image_url"] == "https://x/c.png"          # try-on still gets the original
    out = ClothingItem(**{**tidy, "photo_status": "needs_new_photo"}).model_dump(mode="json")
    assert out["display_url"] is None and out["display_small_url"] is None


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  pass  {name}")
        except Exception as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
