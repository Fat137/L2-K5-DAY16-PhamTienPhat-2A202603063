"""Bước 2: tính đặc trưng cho toàn bộ kho ứng viên.

- emb:   embedding ResNet18 (ImageNet) 512 chiều, chuẩn hóa L2  -> dùng để phân cụm.
- phash: pHash 64 bit                                             -> dùng để lấy cặp kiểm gần trùng.
- unc:   số phát hiện SSDlite320 có điểm 0,2-0,5                  -> độ "không chắc chắn".
- gps:   lat/lon từ OXTS                                          -> gợi ý cặp cùng vị trí.
Nhãn tracklet KHÔNG được đọc ở bước này (chỉ dùng khi đánh giá).

Chạy:  python src/features.py
"""
import json
import os

import imagehash
import numpy as np
import torch
import torchvision
from PIL import Image

from config import DATA, WORK, DET_LOW, DET_HIGH, DET_CLASSES


def main():
    torch.manual_seed(0)
    os.makedirs(WORK, exist_ok=True)
    index = json.load(open(os.path.join(DATA, "index.json"), encoding="utf-8"))

    w_cls = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    enc = torchvision.models.resnet18(weights=w_cls)
    enc.fc = torch.nn.Identity()
    enc.eval()
    w_det = torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    det = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=w_det, score_thresh=0.01)
    det.eval()
    norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    embs, rows = [], []
    with torch.no_grad():
        for it in index:
            sid = f"{it['drive'][-4:]}_{it['frame']:06d}"
            path = os.path.join(DATA, it["drive"], "image_02", f"{it['frame']:010d}.png")
            img = Image.open(path).convert("RGB")
            # embedding: giữ tỉ lệ ảnh rộng, cao 224 px
            small = img.resize((round(img.width * 224 / img.height), 224), Image.BILINEAR)
            x = norm(torchvision.transforms.functional.to_tensor(small)).unsqueeze(0)
            e = enc(x)[0].numpy()
            embs.append(e / np.linalg.norm(e))
            # detector
            out = det([torchvision.transforms.functional.to_tensor(img)])[0]
            s, lab = out["scores"].numpy(), out["labels"].numpy()
            keep = np.isin(lab, list(DET_CLASSES))
            unc = int(((s >= DET_LOW) & (s < DET_HIGH) & keep).sum())
            conf = int(((s >= DET_HIGH) & keep).sum())
            # gps
            ox = open(os.path.join(DATA, it["drive"], "oxts", f"{it['frame']:010d}.txt")).read().split()
            rows.append({"sample_id": sid, "drive": it["drive"], "frame": it["frame"],
                         "path": os.path.relpath(path, os.path.dirname(DATA)),
                         "phash": str(imagehash.phash(img)), "unc": unc, "n_conf": conf,
                         "lat": float(ox[0]), "lon": float(ox[1]), "yaw": float(ox[5])})
            print(sid, "unc", unc, "conf", conf, flush=True)
    np.save(os.path.join(WORK, "emb.npy"), np.stack(embs).astype(np.float32))
    json.dump(rows, open(os.path.join(WORK, "pool.json"), "w", encoding="utf-8"), indent=1)
    print("Xong", len(rows), "ảnh")


if __name__ == "__main__":
    main()
