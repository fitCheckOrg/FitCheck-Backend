"""
p2 preview (2026-12-17, RENDER_PROMPT_P2_PLAN_2026-12-17.md). FREE: reads the closet, no AI calls.

Prints, for every piece of one user's closet, the closure control the app will get
(fit_defaults.closure: buttoned / open / none) and the exact p2 words the renderer will send.

    python -m scripts.p2_preview --user 15bacab3-5873-401b-9c9a-52f8b3eeeaf7
"""

import argparse

from core.storage.supabase_client import supabase
from tryon.max_prompt import PROMPT_VERSION, build_prompt, closure_for


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True)
    args = ap.parse_args()
    rows = supabase.table("closet_items").select(
        "item_id, category, item_type, closure_type, closure_extent, is_archived")\
        .eq("user_id", args.user).order("created_at", desc=True).execute().data or []
    print(f"prompt version {PROMPT_VERSION}, {len(rows)} pieces\n")
    print(f"{'piece':9} {'category':10} {'type':26} {'front':16} {'control':9} words")
    for g in rows:
        if g.get("is_archived"):
            continue
        front = f"{g.get('closure_type') or '?'}/{g.get('closure_extent') or '?'}"
        print(f"{str(g['item_id'])[:8]:9} {str(g.get('category') or ''):10} "
              f"{str(g.get('item_type') or '')[:26]:26} {front[:16]:16} "
              f"{closure_for(g) or 'none':9} {build_prompt(g)}")


if __name__ == "__main__":
    main()
