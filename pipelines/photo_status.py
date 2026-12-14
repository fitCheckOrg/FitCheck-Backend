"""
B21b (2026-12-13): a garment photo's condition, and whether it may go to the renderer.
Plan: claude/TRYON_B21B_NEEDS_NEW_PHOTO_PLAN_2026-12-08.md, section 9 (Keji's review).

Two separate answers, never mixed:

    photo_status   the photo's CONDITION:  ok | needs_new_photo | retake_suggested
                   needs_new_photo means a person is in the photo - nothing else.
    can_render /   whether the photo may be SENT TO THE RENDERER (FASHN):
    render_block   null | person_in_photo | several_pieces | not_a_garment | not_supported

    issue (gate code)          photo_status        can_render / render_block
    GARMENT_ON_PERSON          needs_new_photo     false / person_in_photo
    GARMENT_MULTIPLE           retake_suggested    false / several_pieces   (until a test shows
                                                                             the renderer keeps
                                                                             to one piece)
    GARMENT_NOT_DETECTED       retake_suggested    false / not_a_garment
    GARMENT_NOT_SUPPORTED      retake_suggested    false / not_supported
    PHOTO_TOO_BLURRY / _DARK   retake_suggested    true (the user judges the result)
    none                       ok                  true

The backend decides; the app only shows it. The API enforces it (POST /api/tryon/jobs 409,
and the render worker checks again right before every provider call).
A needs_new_photo item's pictures are never sent in any response (image_hidden: true):
its cut-out can contain another person's body.
"""

BLOCKS = {                                   # gate issue -> render_block, in priority order
    "GARMENT_ON_PERSON": "person_in_photo",
    "GARMENT_MULTIPLE": "several_pieces",
    "GARMENT_NOT_DETECTED": "not_a_garment",
    "GARMENT_NOT_SUPPORTED": "not_supported",
}
KNOWN_ISSUES = tuple(BLOCKS) + ("PHOTO_TOO_BLURRY", "PHOTO_TOO_DARK")


def clean_issues(issues) -> list[str]:
    out = []
    for i in issues or []:
        code = str(i or "").strip().upper()
        if code in KNOWN_ISSUES and code not in out:
            out.append(code)
    return out


def status_for(issues) -> str:
    issues = clean_issues(issues)
    if "GARMENT_ON_PERSON" in issues:
        return "needs_new_photo"
    return "retake_suggested" if issues else "ok"


def render_block_for(issues) -> str | None:
    issues = clean_issues(issues)
    for code, block in BLOCKS.items():
        if code in issues:
            return block
    return None


def state_from_gate(gate_result: dict | None) -> tuple[str, list[str]]:
    """(photo_status, photo_issues) from a stored gate_result (upload, backfill or replace)."""
    issues = clean_issues((gate_result or {}).get("refusals"))
    return status_for(issues), issues


def row_render_block(row: dict | None) -> str | None:
    """render_block for a closet_items row (needs photo_issues; old rows without it -> None)."""
    if not row:
        return None
    return render_block_for(row.get("photo_issues"))


def hidden(row: dict | None) -> bool:
    return bool(row) and row.get("photo_status") == "needs_new_photo"
