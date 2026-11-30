"""Bước 5: sau khi người kiểm xem ảnh ghép, điền/sửa cột near_duplicate (true/false)
và ghi MSHV vào cột reviewer trong evidence/pairs_review.csv, ghi evidence/pairs.csv
theo đúng mẫu nộp và in tổng kết.

Chạy:  python src/finalize_pairs.py
"""
import csv
import os

from config import EVID

rows = list(csv.DictReader(open(os.path.join(EVID, "pairs_review.csv"), encoding="utf-8")))
missing = [r for r in rows if r["near_duplicate"].strip().lower() not in ("true", "false")]
if missing:
    raise SystemExit(f"Còn {len(missing)} cặp chưa điền near_duplicate (true/false), "
                     f"ví dụ {missing[0]['left_id']} - {missing[0]['right_id']}")
unreviewed = [r for r in rows if not r["reviewer"].strip()]
if unreviewed:
    raise SystemExit(f"Còn {len(unreviewed)} cặp chưa có người kiểm (cột reviewer = MSHV người đã xem ảnh)")
with open(os.path.join(EVID, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "left_id", "right_id", "near_duplicate", "reference"])
    for r in rows:
        w.writerow([r["method"], r["left_id"], r["right_id"],
                    r["near_duplicate"].strip().lower(), r["image"]])
for m in ("baseline", "proposed"):
    mine = [r for r in rows if r["method"] == m]
    nd = sum(r["near_duplicate"].strip().lower() == "true" for r in mine)
    print(f"{m}: {nd}/{len(mine)} cặp gần trùng")
