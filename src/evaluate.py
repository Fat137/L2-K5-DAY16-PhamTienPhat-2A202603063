"""Bước 4: đánh giá sau khi đã khóa danh sách chọn (work/selection.json).

Chỉ bước này mới mở nhãn tracklet KITTI (nhãn độc lập với các cách chọn):
- mẫu khó   : ảnh có >=1 Pedestrian/Person_sitting/Cyclist trong ảnh (truncation 0/1)
              và bị che một phần trở lên (occlusion 1/2).
- nhóm cảnh : drive KITTI (mỗi drive là một chuyến/cảnh thu riêng).
- cặp kiểm  : với mỗi cách, mỗi ảnh đã chọn ghép với ảnh gần nhất theo pHash trong
              cùng danh sách; ghi mỗi cặp một lần. Cột near_duplicate do người kiểm bằng
              mắt điền trong evidence/pairs_review.csv rồi chạy src/finalize_pairs.py.

Ghi: evidence/selected.csv, evidence/pairs_review.csv, evidence/results.json,
     evidence/extra_results.csv, data_manifest.csv, figures/*.jpg

Chạy:  python src/evaluate.py
"""
import csv
import io
import json
import math
import os
import xml.etree.ElementTree as ET
import zipfile
from itertools import combinations

import imagehash
import numpy as np
from PIL import Image, ImageDraw

from config import DATA, WORK, EVID, FIG, ROOT, HARD_CLASSES, GPS_NEAR_M

LICENSE = "CC-BY-NC-SA-3.0 (https://www.cvlibs.net/datasets/kitti/raw_data.php)"


def load_tracklets(drive):
    """frame -> list[(class, occlusion, truncation)]"""
    z = zipfile.ZipFile(os.path.join(DATA, drive, "tracklets.zip"))
    xml = [n for n in z.namelist() if n.endswith("tracklet_labels.xml")][0]
    root = ET.parse(io.BytesIO(z.read(xml))).getroot()
    per = {}
    for it in root.find("tracklets").findall("item"):
        cls, f0 = it.findtext("objectType"), int(it.findtext("first_frame"))
        for i, p in enumerate(it.find("poses").findall("item")):
            per.setdefault(f0 + i, []).append(
                (cls, int(p.findtext("occlusion")), int(p.findtext("truncation"))))
    return per


def is_hard(objs):
    return any(c in HARD_CLASSES and t in (0, 1) and o in (1, 2) for c, o, t in objs)


def gps_m(a, b):
    lat = math.radians((a["lat"] + b["lat"]) / 2)
    dy = (a["lat"] - b["lat"]) * 111_320
    dx = (a["lon"] - b["lon"]) * 111_320 * math.cos(lat)
    return math.hypot(dx, dy)


def nn_pairs(ids, P):
    """Mỗi ảnh ghép với ảnh có pHash gần nhất trong cùng danh sách; bỏ cặp trùng."""
    pairs = set()
    for a in ids:
        b = min((x for x in ids if x != a), key=lambda x: (P[a]["ph"] - P[x]["ph"], x))
        pairs.add(tuple(sorted((a, b))))
    return sorted(pairs)


def thumb_sheet(ids, P, title, path, cols=4):
    tw, th = 372, 112
    W, H = cols * tw, 30 + math.ceil(len(ids) / cols) * (th + 18)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((6, 8), title, fill="black")
    for k, s in enumerate(ids):
        x, y = (k % cols) * tw, 30 + (k // cols) * (th + 18)
        im = Image.open(os.path.join(os.path.dirname(DATA), P[s]["path"])).convert("RGB")
        sheet.paste(im.resize((tw - 4, th)), (x + 2, y))
        tag = f"#{k + 1} {s}" + ("  KHO" if P[s]["hard"] else "")
        d.text((x + 4, y + th + 2), tag, fill="red" if P[s]["hard"] else "black")
    sheet.save(path, quality=85)


def pair_image(a, b, P, path):
    ims = [Image.open(os.path.join(os.path.dirname(DATA), P[s]["path"])).convert("RGB")
           .resize((621, 188)) for s in (a, b)]
    out = Image.new("RGB", (621, 2 * 188 + 4), "white")
    out.paste(ims[0], (0, 0)); out.paste(ims[1], (0, 192))
    out.save(path, quality=85)


def main():
    os.makedirs(EVID, exist_ok=True); os.makedirs(os.path.join(FIG, "pairs"), exist_ok=True)
    pool = json.load(open(os.path.join(WORK, "pool.json"), encoding="utf-8"))
    sel = json.load(open(os.path.join(WORK, "selection.json"), encoding="utf-8"))
    index = {(i["drive"], i["frame"]): i for i in
             json.load(open(os.path.join(DATA, "index.json"), encoding="utf-8"))}
    trk = {d: load_tracklets(d) for d in sorted({p["drive"] for p in pool})}
    P = {}
    for p in pool:
        objs = trk[p["drive"]].get(p["frame"], [])
        P[p["sample_id"]] = dict(p, ph=imagehash.hex_to_hash(p["phash"]), hard=is_hard(objs),
                                 scene=p["drive"].replace("2011_09_26_", ""))

    def stats(ids):
        n_pairs = sum(1 for a, b in combinations(ids, 2)
                      if P[a]["drive"] == P[b]["drive"] and gps_m(P[a], P[b]) < GPS_NEAR_M)
        return {"k": len(ids), "n_scenes": len({P[s]["scene"] for s in ids}),
                "n_hard": sum(P[s]["hard"] for s in ids),
                "gps_near_pairs_all": n_pairs, "all_pairs": len(ids) * (len(ids) - 1) // 2}

    # ---- selected.csv
    with open(os.path.join(EVID, "selected.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "rank", "sample_id", "verified", "reference", "scene_id"])
        for m in ("baseline", "proposed"):
            for r, s in enumerate(sel[m], 1):
                w.writerow([m, r, s, str(P[s]["hard"]).lower(), f"figures/selected_{m}.jpg",
                            P[s]["scene"]])

    # ---- pairs_review.csv (người kiểm điền near_duplicate)
    with open(os.path.join(EVID, "pairs_review.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "left_id", "right_id", "phash_dist", "same_drive", "gps_dist_m",
                    "image", "near_duplicate", "reviewer", "note"])
        for m in ("baseline", "proposed"):
            for a, b in nn_pairs(sel[m], P):
                img = f"figures/pairs/{m}_{a}__{b}.jpg"
                pair_image(a, b, P, os.path.join(ROOT, img))
                same = P[a]["drive"] == P[b]["drive"]
                w.writerow([m, a, b, P[a]["ph"] - P[b]["ph"], str(same).lower(),
                            round(gps_m(P[a], P[b]), 1) if same else "", img, "", "", ""])

    # ---- tổng hợp
    res = {"pool": {"n_images": len(P), "n_scenes": len({p["scene"] for p in P.values()}),
                    "n_hard": sum(p["hard"] for p in P.values())}}
    for m in ("baseline", "proposed", "lowconf_only", "diversity_only"):
        res[m] = stats(sel[m])
    runs = [stats(r) for r in sel["random_runs"]]
    res["random_200_runs"] = {k: {"mean": float(np.mean([r[k] for r in runs])),
                                  "std": float(np.std([r[k] for r in runs])),
                                  "min": int(min(r[k] for r in runs)),
                                  "max": int(max(r[k] for r in runs))}
                              for k in ("n_scenes", "n_hard", "gps_near_pairs_all")}
    json.dump(res, open(os.path.join(EVID, "results.json"), "w", encoding="utf-8"), indent=1)
    with open(os.path.join(EVID, "extra_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "k", "n_scenes", "n_hard", "gps_near_pairs_all", "all_pairs"])
        for m in ("baseline", "proposed", "lowconf_only", "diversity_only"):
            w.writerow([m] + [res[m][c] for c in ("k", "n_scenes", "n_hard", "gps_near_pairs_all", "all_pairs")])
        rr = res["random_200_runs"]
        w.writerow(["random_200_runs_mean", 20] + [round(rr[c]["mean"], 2) for c in
                                                   ("n_scenes", "n_hard", "gps_near_pairs_all")] + [190])

    # ---- manifest: mọi ảnh trong kho
    with open(os.path.join(ROOT, "data_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "source_name", "source_url", "source_version", "source_item_id",
                    "access_date", "license_ref", "rights_status", "approved_use",
                    "rights_checked_on", "rights_checked_by", "share_allowed", "transformations",
                    "checksum", "role", "group_id"])
        import hashlib
        for s, p in sorted(P.items()):
            it = index[(p["drive"], p["frame"])]
            raw = open(os.path.join(os.path.dirname(DATA), p["path"]), "rb").read()
            w.writerow([s, "KITTI raw", it["source_url"], "2011_09_26 sync", it["source_item_id"],
                        "2026-11-30", LICENSE, "allowed", "lab-research-noncommercial",
                        "2026-11-30", "2A202603063", "yes",
                        "none (thumbnail resize only in figures)",
                        "sha256:" + hashlib.sha256(raw).hexdigest()[:16], "pool", p["scene"]])

    # ---- hình
    for m in ("baseline", "proposed", "lowconf_only", "diversity_only"):
        thumb_sheet(sel[m], P, f"{m}: {res[m]['n_scenes']} canh, {res[m]['n_hard']}/{len(sel[m])} mau kho",
                    os.path.join(FIG, f"selected_{m}.jpg"))
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
