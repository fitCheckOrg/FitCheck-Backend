"""
B21 review helper: download the ORIGINAL photos of some closet items to scripts/out/review/
(git-ignored) and open the folder, so they can be looked at by eye. Reads only; changes nothing.

  python -m scripts.b21_review <item_id> [<item_id> ...]
"""

import os
import sys

from core.storage.supabase_client import supabase
from scripts.b21_backfill import OUT_DIR, _download, _s3

REVIEW_DIR = os.path.join(OUT_DIR, "review")


def main(ids: list[str]) -> int:
    if not ids:
        print(__doc__)
        return 1
    os.makedirs(REVIEW_DIR, exist_ok=True)
    rows = supabase.table("closet_items").select("item_id, category, item_type, original_image_url")\
        .in_("item_id", ids).execute().data or []
    s3 = _s3()
    for row in rows:
        kind = str(row.get("item_type") or "item").replace(" ", "-").replace("/", "-")
        path = os.path.join(REVIEW_DIR, f"{str(row['item_id'])[:8]}_{row.get('category')}_{kind}.jpg")
        with open(path, "wb") as f:
            f.write(_download(s3, row["original_image_url"]))
        print("saved", path)
    missing = set(ids) - {str(r["item_id"]) for r in rows}
    for m in missing:
        print("not found:", m)
    if os.name == "nt":
        os.startfile(os.path.abspath(REVIEW_DIR))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))