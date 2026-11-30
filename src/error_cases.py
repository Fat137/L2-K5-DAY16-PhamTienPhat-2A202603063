"""Hình minh họa ca đúng/sai cho mục phân tích lỗi (figures/error_cases.jpg).

Chạy:  python src/error_cases.py
"""
import json
import os

from PIL import Image, ImageDraw

from config import DATA, WORK, FIG

CASES = [  # (sample_id, nhãn hiển thị)
    ("0019_000360", "DUNG: proposed chon, mau kho (nguoi bi che mot phan)"),
    ("0011_000090", "BO SOT: mau kho cung cum 12, proposed lay 0011_000060 (unc 4) thay vi anh nay (unc 0)"),
    ("0036_000150", "BO SOT: nguoi bi che nhieu, detector unc 0, ca 4 cach deu khong chon"),
    ("0005_000150", "CHON DUNG LOAI nhung khong tinh: nguoi di xe dap ro rang, khong bi che -> khong la mau kho"),
]


def main():
    pool = {p["sample_id"]: p for p in json.load(open(os.path.join(WORK, "pool.json"), encoding="utf-8"))}
    W, H = 1242, 375
    out = Image.new("RGB", (W, len(CASES) * (H + 24)), "white")
    d = ImageDraw.Draw(out)
    for k, (sid, label) in enumerate(CASES):
        im = Image.open(os.path.join(os.path.dirname(DATA), pool[sid]["path"])).convert("RGB")
        out.paste(im.resize((W, H)), (0, k * (H + 24) + 22))
        d.text((4, k * (H + 24) + 5), f"{sid}  {label}", fill="black")
    out = out.resize((out.width * 2 // 3, out.height * 2 // 3))
    out.save(os.path.join(FIG, "error_cases.jpg"), quality=85)


if __name__ == "__main__":
    main()
