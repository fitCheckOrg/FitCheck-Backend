"""
B22 (2026-12-08): background-removal bake-off. remove.bg's API shut down on 1 Dec 2026.

Same photos, five removers, blind side-by-side viewer (like B14a). Only the OUTLINE matters:
since B14-0 the cut-out is the original photo's own pixels + the remover's mask, so every
column below goes through the real make_cutout() and shows exactly what the closet would get.

Columns (shuffled per row, letters A-F, key saved for --reveal):
  current        the item's existing cut-out (made by remove.bg before it closed)
  isnet          local ISNet general-use (onnxruntime, ~170 MB model)
  birefnet-lite  local BiRefNet general lite (~220 MB)
  birefnet       local BiRefNet general (~970 MB)
  fal-birefnet   fal BiRefNet v2 "General Use (Heavy)"   (GPU, fractions of a cent)
  fal-bria       fal Bria RMBG 2.0                       ($0.018 / image)

Privacy: only garment photos (no people) are used. fal calls use sync_mode (result comes back
in the response, not kept in request history) and X-Fal-Store-IO: 0.

Run from FitCheckAI (needs:  pip install onnxruntime ):
  python -m prototypes.b22.bg_test --dry-run      what will run, model downloads, cost
  python -m prototypes.b22.bg_test --run          everything (resumable: done outputs are kept)
  python -m prototypes.b22.bg_test --reveal       viewer with the real names
Options: --items <id> ... (default: the 9 test garments below), --only isnet birefnet ...
Viewer: prototypes/b22/out/index.html  (git-ignored)
"""

import argparse
import base64
import hashlib
import io
import json
import os
import random
import sys
import time

import httpx
import numpy as np
from PIL import Image, ImageOps

from core.storage.supabase_client import supabase
from scripts.b21_backfill import _download, _s3
from workers.wardrobe.cutout import make_cutout

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
MODELS = os.path.join("models", "bg")
MAX_SIDE = 1600                      # same as settings.MAX_IMAGE_SIZE: the cut-out's size
SEED = 20261208
SPEND_CAP_USD = 1.00

# garment-only photos chosen for the hard cases (no photos with people)
DEFAULT_ITEMS = [
    "cb13467e-585f-4a4f-82fe-bac29082424e",   # beige tee lying on jeans, dark bed
    "25989827-db9d-4d65-90b3-12f5357b0b44",   # white long-sleeve tee on white, blurry
    "7e16734e-6cb2-4254-adf5-4695549ad5db",   # white tee
    "d20577a1-01e9-4d6f-87a1-5ca89c3badba",   # black tee
    "3a46afa7-e179-4d8b-a007-ef9af08fe27b",   # blue striped short-sleeve shirt (dim photo)
    "7aeb558a-82d0-4d24-a501-ae55377d130b",   # gray polo on a dark background
    "2a32b5bb-c3ea-48f9-ac8d-5849eee866ba",   # pink striped polo (product shot)
    "70c9bb98-0da6-4630-8176-471de4574751",   # indigo jeans
    "86cdf563-f862-47e7-af5e-e6efd2447bd7",   # light grey wide-leg jeans
]

LOCAL = {
    "isnet": {"file": "isnet-general-use.onnx", "mb": 170,
              "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
              "md5": "fc16ebd8b0c10d971d3513d564d01e29",
              "mean": (0.5, 0.5, 0.5), "std": (1.0, 1.0, 1.0), "sigmoid": False},
    "birefnet-lite": {"file": "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", "mb": 220,
                      "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
                      "md5": "4fab47adc4ff364be1713e97b7e66334",
                      "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": True},
    "birefnet": {"file": "BiRefNet-general-epoch_244.onnx", "mb": 970,
                 "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
                 "md5": "7a35a0141cbbc80de11d9c9a28f52697",
                 "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "sigmoid": True},
}
FAL = {
    "fal-birefnet": {"endpoint": "fal-ai/birefnet/v2", "usd": 0.002,
                     "body": {"model": "General Use (Heavy)", "operating_resolution": "1024x1024",
                              "mask_only": True, "output_format": "png"}},
    "fal-bria": {"endpoint": "fal-ai/bria/background/remove", "usd": 0.018, "body": {}},
}
ALL = ["current"] + list(LOCAL) + list(FAL)


# ---------------------------------------------------------------- inputs

def _rows(ids: list[str]) -> list[dict]:
    rows = supabase.table("closet_items").select(
        "item_id, category, item_type, original_image_url, cutout_url, clean_image_url")\
        .in_("item_id", ids).execute().data or []
    by_id = {str(r["item_id"]): r for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def _prepared(original: bytes) -> tuple[Image.Image, bytes]:
    """The photo upright, long side <= MAX_SIDE (what make_cutout uses), + JPEG for fal."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(original))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return img, buf.getvalue()


# ---------------------------------------------------------------- local models

def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_model(name: str) -> str:
    spec = LOCAL[name]
    path = os.path.join(MODELS, spec["file"])
    if os.path.exists(path):
        return path
    os.makedirs(MODELS, exist_ok=True)
    print(f"  downloading {spec['file']} (~{spec['mb']} MB) ...")
    tmp = path + ".part"
    with httpx.stream("GET", spec["url"], follow_redirects=True, timeout=None) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done, last = 0, 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done - last > total // 10:
                    last = done
                    print(f"    {done * 100 // total}%")
    if _md5(tmp) != spec["md5"]:
        os.remove(tmp)
        raise RuntimeError(f"{spec['file']}: checksum mismatch - download again")
    os.replace(tmp, path)
    return path


_sessions: dict = {}


def _session(name: str):
    if name not in _sessions:
        import onnxruntime as ort
        _sessions[name] = ort.InferenceSession(_ensure_model(name), providers=["CPUExecutionProvider"])
    return _sessions[name]


def _local_mask(name: str, img: Image.Image) -> Image.Image:
    """Same pre/post-processing as rembg's sessions (dis_general_use / birefnet_general)."""
    spec, sess = LOCAL[name], _session(name)
    im = img.resize((1024, 1024), Image.Resampling.LANCZOS)
    pixels = np.asarray(im)
    levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
    tensor = np.empty((1, 3, 1024, 1024), dtype=np.float32)
    for c in range(3):
        lookup = ((levels - spec["mean"][c]) / spec["std"][c]).astype(np.float32)
        tensor[0, c] = lookup[pixels[:, :, c]]
    pred = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][:, 0, :, :]
    if spec["sigmoid"]:
        pred = 1 / (1 + np.exp(-pred))
    pred = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-6)
    mask = Image.fromarray((np.squeeze(pred) * 255).astype("uint8"), mode="L")
    return mask.resize(img.size, Image.Resampling.LANCZOS)


def _local_mask_isolated(name: str, img: Image.Image, folder: str) -> tuple[Image.Image, float]:
    """Run one local model in a child process. BiRefNet on CPU can need more than 7 GB of RAM:
    if the child is killed (out of memory), only that column fails, not the whole run.
    The seconds are the model's own inference time (loading excluded)."""
    import subprocess
    _ensure_model(name)
    src, dst = os.path.join(folder, "_in.png"), os.path.join(folder, f"_mask_{name}.png")
    img.save(src)
    proc = subprocess.run([sys.executable, "-m", "prototypes.b22.bg_test", "--_mask", name, src, dst],
                          capture_output=True, text=True)
    if proc.returncode != 0 or not os.path.exists(dst):
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or [""]
        hint = " (likely out of memory)" if proc.returncode in (-9, 137, 3221225477, -1073741819) or "MemoryError" in tail[0] else ""
        raise RuntimeError(f"model process exited {proc.returncode}{hint}: {tail[0][:200]}")
    secs = json.loads(proc.stdout.strip().splitlines()[-1])["seconds"]
    mask = Image.open(dst).convert("L")
    os.remove(dst)
    return mask, secs


def _child_mask(name: str, src: str, dst: str) -> int:
    img = Image.open(src).convert("RGB")
    _session(name)
    t0 = time.perf_counter()
    _local_mask(name, img).save(dst)
    print(json.dumps({"seconds": round(time.perf_counter() - t0, 1)}))
    return 0


# ---------------------------------------------------------------- fal

def _fal_mask(name: str, img: Image.Image, jpeg: bytes) -> Image.Image:
    key = os.getenv("FAL_KEY")
    if not key:
        raise RuntimeError("FAL_KEY is not set in .env")
    spec = FAL[name]
    body = {**spec["body"], "sync_mode": True,
            "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}
    r = httpx.post(f"https://fal.run/{spec['endpoint']}", json=body, timeout=180,
                   headers={"Authorization": f"Key {key}", "X-Fal-Store-IO": "0"})
    if r.status_code >= 400:
        raise RuntimeError(f"fal {r.status_code}: {r.text[:300]}")
    url = r.json()["image"]["url"]
    if url.startswith("data:"):
        data = base64.b64decode(url.split(",", 1)[1])
    else:
        data = httpx.get(url, timeout=60).content
    out = Image.open(io.BytesIO(data))
    mask = out.getchannel("A") if out.mode in ("RGBA", "LA") else out.convert("L")
    return mask.resize(img.size, Image.Resampling.LANCZOS)


# ---------------------------------------------------------------- cut-out, like B14-0

def _cutout_from_mask(img: Image.Image, jpeg: bytes, mask: Image.Image) -> dict:
    rgba = img.convert("RGBA")
    rgba.putalpha(mask)
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    return make_cutout(jpeg, buf.getvalue())


# ---------------------------------------------------------------- viewer

def _viewer(results: dict, reveal: bool) -> str:
    key = results.setdefault("key", {})
    rng = random.Random(SEED)
    rows = []
    for iid, item in results["items"].items():
        names = [n for n in ALL if n in item["outputs"]]
        if iid not in key or set(key[iid].values()) != set(names):
            order = names[:]
            rng.shuffle(order)
            key[iid] = {chr(65 + i): n for i, n in enumerate(order)}
        cells = []
        for letter, name in key[iid].items():
            o = item["outputs"][name]
            label = f"{letter} = {name}" if reveal else letter
            info = f"{o.get('seconds', '-')} s" if reveal else ""
            cells.append(f'<figure><img src="{iid[:8]}/{name}.png" loading="lazy">'
                         f'<figcaption><b>{label}</b> {info}</figcaption></figure>')
        rows.append(f'<section><h2>{iid[:8]} · {item["label"]}</h2>'
                    f'<figure><img src="{iid[:8]}/original.jpg"><figcaption>original</figcaption></figure>'
                    + "".join(cells) + "</section>")
    title = "B22 background removal - " + ("REVEALED" if reveal else "blind")
    return f"""<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#f4f4f2}}
section{{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start;margin-bottom:28px}}
h2{{width:100%;margin:0 0 4px;font-size:15px}}
figure{{margin:0;width:230px}} figcaption{{font-size:13px;margin-top:4px}}
img{{width:230px;height:290px;object-fit:contain;border:1px solid #ccc;border-radius:6px;
background-color:#fff;background-image:linear-gradient(45deg,#ddd 25%,transparent 25%),
linear-gradient(-45deg,#ddd 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#ddd 75%),
linear-gradient(-45deg,transparent 75%,#ddd 75%);background-size:16px 16px;
background-position:0 0,0 8px,8px -8px,-8px 0}}
body.dark img{{background:#222}} body.green img{{background:#3c8d4f}}
#bar{{position:sticky;top:0;background:#f4f4f2;padding:6px 0 10px;z-index:2}}
</style>
<div id="bar"><b>{title}</b> &nbsp; background:
<button onclick="document.body.className=''">checker</button>
<button onclick="document.body.className='dark'">dark</button>
<button onclick="document.body.className='green'">green</button>
&nbsp; Look for: garment edges, collar and sleeve tips kept, nothing extra (bed, jeans, shadows) left in.</div>
{''.join(rows)}"""


def _save(results: dict, reveal: bool = False) -> None:
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(_viewer(results, reveal))


def _load() -> dict:
    path = os.path.join(OUT, "results.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {"items": {}, "spent_usd": 0.0}


# ---------------------------------------------------------------- main

def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--_mask":
        return _child_mask(sys.argv[2], sys.argv[3], sys.argv[4])
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--reveal", action="store_true")
    ap.add_argument("--items", nargs="*")
    ap.add_argument("--only", nargs="*", choices=ALL)
    args = ap.parse_args()

    results = _load()
    if args.reveal:
        _save(results, reveal=True)
        print("revealed:", os.path.join(OUT, "index.html"))
        if os.name == "nt":
            os.startfile(os.path.join(OUT, "index.html"))
        return 0

    names = args.only or ALL
    rows = _rows(args.items or DEFAULT_ITEMS)
    fal_cost = sum(FAL[n]["usd"] for n in names if n in FAL) * len(rows)
    print(f"{len(rows)} garments x {len(names)} removers: {', '.join(names)}")
    for r in rows:
        print(f"  {str(r['item_id'])[:8]}  {r.get('category')}/{r.get('item_type')}")
    for n in names:
        if n in LOCAL:
            path = os.path.join(MODELS, LOCAL[n]["file"])
            print(f"  model {n}: {'present' if os.path.exists(path) else 'will download ~%d MB' % LOCAL[n]['mb']}")
    print(f"fal cost at most ~ ${fal_cost:.2f} (spent so far ${results.get('spent_usd', 0):.2f}, cap ${SPEND_CAP_USD:.2f})")
    if args.dry_run:
        try:
            import onnxruntime
            print("onnxruntime", onnxruntime.__version__, "OK")
        except ImportError:
            print("onnxruntime NOT installed - run:  pip install onnxruntime")
        print("FAL_KEY", "set" if os.getenv("FAL_KEY") else "MISSING")
        return 0

    s3 = _s3()
    for row in rows:
        iid = str(row["item_id"])
        folder = os.path.join(OUT, iid[:8])
        os.makedirs(folder, exist_ok=True)
        item = results["items"].setdefault(iid, {"label": f"{row.get('category')}/{row.get('item_type')}",
                                                 "outputs": {}})
        original = _download(s3, row["original_image_url"])
        img, jpeg = _prepared(original)
        img.save(os.path.join(folder, "original.jpg"), quality=88)
        print(f"\n{iid[:8]} {item['label']}  ({img.size[0]}x{img.size[1]})")
        for name in names:
            path = os.path.join(folder, f"{name}.png")
            if name in item["outputs"] and os.path.exists(path):
                print(f"  {name:14} done before")
                continue
            try:
                t0 = time.perf_counter()
                if name == "current":
                    url = row.get("cutout_url") or row.get("clean_image_url")
                    data = _download(s3, url)
                    with open(path, "wb") as f:
                        f.write(data)
                    item["outputs"][name] = {"seconds": None}
                    print(f"  {name:14} existing cut-out")
                    continue
                if name in FAL:
                    if results.get("spent_usd", 0) + FAL[name]["usd"] > SPEND_CAP_USD:
                        print(f"  {name:14} skipped: spend cap")
                        continue
                    mask = _fal_mask(name, img, jpeg)
                    results["spent_usd"] = round(results.get("spent_usd", 0) + FAL[name]["usd"], 4)
                    secs = round(time.perf_counter() - t0, 1)
                else:
                    mask, secs = _local_mask_isolated(name, img, folder)
                cut = _cutout_from_mask(img, jpeg, mask)
                with open(path, "wb") as f:
                    f.write(cut["bytes"])
                item["outputs"][name] = {"seconds": secs, "size": [cut["width"], cut["height"]]}
                print(f"  {name:14} {secs:6.1f} s   cut-out {cut['width']}x{cut['height']}")
            except Exception as e:
                print(f"  {name:14} FAILED {type(e).__name__}: {e}")
            _save(results)
    _save(results)
    print(f"\nfal spent: ${results.get('spent_usd', 0):.3f}")
    print("viewer:", os.path.join(OUT, "index.html"))
    if os.name == "nt":
        os.startfile(os.path.join(OUT, "index.html"))
    return 0


if __name__ == "__main__":
    sys.exit(main())