# wardrobe-v3 (B21, 2026-12-04): the photo is now the ORIGINAL upload (downscaled), sent
# before background removal, so the answer also says whether the photo can be accepted
# (is_garment, person_visible, pieces, supported) and what the garment is made like
# (closure_type, closure_extent, material). Version: workers/wardrobe/classifier.py.
# wardrobe-v4 (2026-12-15, SCAN-GUIDE-1 ask 2): a body part wearing clothing at the edge of
# the photo (a sleeve or cuff on an arm, a collar on a neck) counts as person_visible; type
# and category say "unknown" when no real piece can be named (the gate then refuses it).
# wardrobe-v5 (2026-12-18, CLOSET-CLEAN-1): "layout" and "view" say how the piece lies in the
# photo, so the server knows whether a tidied closet picture is needed / possible.
WARDROBE_CLASSIFICATION_PROMPT = """
Analyze this photo of a clothing item and return ONLY a JSON object.
Do not wrap in markdown. Do not include explanations.

{
    "is_garment": true if the photo shows a clothing item, shoes, a bag or an accessory, else false,
    "person_visible": true if a person is visible in the photo (wearing the item, a model, a mirror selfie, a face or a body), INCLUDING any body part that is wearing clothing, even partly or at the edge of the photo (a sleeve or cuff on an arm or wrist, a collar on a neck, a waistband on a body). A bare hand that is only holding the item, or a hanger, does NOT count. Else false,
    "pieces": number of separate main items shown (one shirt = 1; a shirt and trousers laid together = 2),
    "supported": false only for underwear, lingerie or swimwear, else true,
    "category": "top|bottom|shoes|bag|accessory|jewellery|headwear|scarf|belt|outerwear|dress, or unknown if no single real piece can be named",
    "type": "specific type e.g. hoodie, jeans, sneakers, button-up shirt, polo shirt; unknown if you can't name the piece (never guess)",
    "closure_type": "buttons|zip|none|unknown",
    "closure_extent": "full|placket|null",
    "material": "cotton|denim|linen|wool|knit|fleece|polyester|nylon|silk|satin|leather|suede|canvas|mixed|unknown",
    "dominant_color": "human-readable color name e.g. navy",
    "dominant_hex": "hex code of the dominant color e.g. #1F3B73",
    "secondary_color": "human-readable color name or null if none",
    "secondary_hex": "hex code or null if no secondary color",
    "accent_color": "human-readable color name or null if none",
    "accent_hex": "hex code or null if no accent color",
    "pattern": "solid|striped|floral|graphic|checkered|animal|abstract",
    "style": "casual|formal|streetwear|business|athletic|vintage",
    "season": ["spring|summer|fall|winter"],
    "occasion": ["everyday|work|party|sport|formal|outdoor"],
    "brand": "brand name if visible or unknown",
    "pairs_well_with": ["color or item suggestions"],
    "layout": "neat|flat|hanging|folded|crumpled|worn",
    "view": "front|back|side",
    "confidence": 0.0 to 1.0
}

Layout is how the piece lies in THIS photo:
- "neat" = it ALREADY looks like a clean product photo: laid flat or hung straight, smooth,
  symmetric, front-facing, nothing twisted or out of place (only answer neat when it really does);
- "flat" = lying flat and spread, nothing important hidden, but wrinkled, creased, askew or
  not neatly arranged;
- "hanging" = on a hanger, hook, door, chair or held up;
- "folded" = folded so a real part is hidden (sleeves folded in, a folded stack, folded in half);
- "crumpled" = balled up, twisted or heaped so most of its shape is hidden;
- "worn" = on a person or mannequin.
View is which side faces the camera: "front", "back" or "side" (lying on its side, seen
from the side, mostly turned away).

Closure is the opening on the FRONT of the garment that it HAS (how it is made, not how it
is worn):
- "buttons" or "zip" with closure_extent "full" = it opens from the neckline all the way down
  (button-up shirt, cardigan, zip jacket);
- "buttons" or "zip" with closure_extent "placket" = only a short opening at the neck
  (polo, henley, rugby shirt, quarter-zip);
- "none" = no front opening (t-shirt, sweater, hoodie without a zip, jeans and trousers
  count their fly as "none");
- "unknown" = you can't clearly see it (folded, back view, covered). Do NOT guess:
  "unknown" is a correct answer. closure_extent is null unless closure_type is buttons or zip.

Material: use "unknown" unless the fabric is clearly recognisable in the photo.

Estimate hex codes as accurately as possible based on what you
visually observe in the image. Return only the JSON. Nothing else.
"""
