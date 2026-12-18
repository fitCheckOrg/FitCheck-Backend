WARDROBE_ITEM_SELECT = (
    "item_id, user_id, original_image_url, clean_image_url, category, "
    "item_type, colors, dominant_color, dominant_hex, secondary_color, "
    "secondary_hex, accent_color, accent_hex, pattern, style, seasons, "
    "occasions, brand, pairs_well_with, material, image_width, image_height, "
    "classification_confidence, favorite, times_worn, last_worn, "
    "is_archived, created_at, image_hash, "
    # Try-On Studio B14-0 (2026-11-27): the sharp cut-out for the board
    "cutout_url, cutout_width, cutout_height, cutout_bbox, "
    # B21 (2026-12-04): construction + who set it (gate_result stays server-side)
    "closure_type, closure_extent, closure_source, material_source, "
    # IMG-THUMB-1 (2026-12-13): small grid picture -> cutout_url_small / clean_image_url_small
    "small_url, "
    # B21b (2026-12-13): photo condition -> photo_status, can_render, render_block, image_hidden
    "photo_status, photo_issues, "
    # CLOSET-CLEAN-1 (2026-12-18): how the photo is laid out + the tidied closet picture
    "layout, view, tidy_state, display_choice, tidy_url, tidy_small_url"
)
