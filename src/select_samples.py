"""Bước 3: chọn K ảnh từ cùng kho ứng viên bằng các cách khác nhau.

Không đọc nhãn tracklet ở bước này: các cách chọn chỉ thấy ảnh và đặc trưng.

- baseline : chọn ngẫu nhiên K ảnh (seed cố định).
- proposed : k-means K cụm trên embedding ResNet18, mỗi cụm lấy ảnh có độ không chắc
             chắn của detector cao nhất (hòa thì lấy ảnh gần tâm cụm nhất).
Hai cách phụ để phân tích từng thành phần (thử thách bổ sung):
- lowconf_only   : chỉ lấy K ảnh có độ không chắc chắn cao nhất.
- diversity_only : k-means như proposed nhưng mỗi cụm lấy ảnh gần tâm nhất.

Chạy:  python src/select_samples.py
"""
import json
import os

import numpy as np
from sklearn.cluster import KMeans

from config import WORK, K, SEED


def proposed_and_diversity(emb, unc):
    km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(emb)
    dist = np.linalg.norm(emb - km.cluster_centers_[km.labels_], axis=1)
    sizes = np.bincount(km.labels_, minlength=K)
    prop, div = [], []
    for c in np.argsort(-sizes, kind="stable"):          # cụm lớn xếp hạng trước
        m = np.where(km.labels_ == c)[0]
        div.append(int(m[np.argmin(dist[m])]))
        # khóa sắp xếp: unc giảm dần, rồi khoảng cách tới tâm tăng dần
        prop.append(int(sorted(m, key=lambda i: (-unc[i], dist[i]))[0]))
    return prop, div, km.labels_.tolist()


def main():
    emb = np.load(os.path.join(WORK, "emb.npy"))
    pool = json.load(open(os.path.join(WORK, "pool.json"), encoding="utf-8"))
    unc = np.array([p["unc"] for p in pool])
    n = len(pool)
    rng = np.random.default_rng(SEED)
    baseline = rng.choice(n, size=K, replace=False).tolist()
    proposed, diversity, labels = proposed_and_diversity(emb, unc)
    lowconf = sorted(range(n), key=lambda i: (-unc[i], pool[i]["sample_id"]))[:K]
    random_runs = [np.random.default_rng(SEED + r).choice(n, size=K, replace=False).tolist()
                   for r in range(1, 201)]
    ids = lambda idx: [pool[i]["sample_id"] for i in idx]
    out = {"k": K, "seed": SEED, "pool_size": n,
           "baseline": ids(baseline), "proposed": ids(proposed),
           "lowconf_only": ids(lowconf), "diversity_only": ids(diversity),
           "random_runs": [ids(r) for r in random_runs],
           "cluster_of": {pool[i]["sample_id"]: int(labels[i]) for i in range(n)}}
    json.dump(out, open(os.path.join(WORK, "selection.json"), "w", encoding="utf-8"), indent=1)
    for m in ("baseline", "proposed", "lowconf_only", "diversity_only"):
        print(m, out[m])


if __name__ == "__main__":
    main()
