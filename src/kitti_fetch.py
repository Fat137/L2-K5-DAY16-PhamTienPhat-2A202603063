"""Tải kho ảnh KITTI raw cho đề C (chỉ thư viện chuẩn).

Không tải nguyên file *_sync.zip (450-900 MB/drive): đọc mục lục zip qua HTTP Range
rồi chỉ lấy ảnh camera màu trái (image_02) theo bước nhảy STRIDE, kèm file OXTS
(GPS/IMU) của đúng frame đó. Tracklet (nhãn 3D có cờ che khuất) tải nguyên file vì nhỏ.

Chạy:  python src/kitti_fetch.py            (ghi vào data/kitti_raw/)
"""
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
DATE = "2011_09_26"
# 12 drive, đủ ba loại cảnh của KITTI raw (City / Residential / Road).
# Chốt trước khi chạy bất kỳ phương pháp chọn mẫu nào.
DRIVES = ["0005", "0009", "0011", "0014", "0018", "0057",   # City
          "0019", "0022", "0036", "0061",                   # Residential
          "0015", "0028"]                                   # Road
STRIDE = 30          # lấy 1 frame mỗi 30 frame (= 3 giây ở 10 Hz)
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "kitti_raw")


class HttpRangeFile(io.RawIOBase):
    """File chỉ đọc trên HTTP, mỗi lần read là một request Range."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception as e:  # mạng chập chờn: chờ tăng dần rồi thử lại
                if attempt == 7:
                    raise
                print("  thử lại:", e, file=sys.stderr)
                time.sleep(2 ** attempt)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def fetch_small(url, dst):
    if not os.path.exists(dst):
        urllib.request.urlretrieve(url, dst)


def main():
    os.makedirs(OUT, exist_ok=True)
    fetch_small(f"{BASE}/{DATE}_calib.zip", os.path.join(OUT, f"{DATE}_calib.zip"))
    index = []
    for d in DRIVES:
        name = f"{DATE}_drive_{d}"
        ddir = os.path.join(OUT, name)
        os.makedirs(os.path.join(ddir, "image_02"), exist_ok=True)
        os.makedirs(os.path.join(ddir, "oxts"), exist_ok=True)
        fetch_small(f"{BASE}/{name}/{name}_tracklets.zip", os.path.join(ddir, "tracklets.zip"))
        src = f"{BASE}/{name}/{name}_sync.zip"
        z = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(src), buffer_size=1 << 20))
        imgs = sorted(n for n in z.namelist() if "/image_02/data/" in n and n.endswith(".png"))
        picked = imgs[::STRIDE]
        print(f"{name}: {len(imgs)} frame, lấy {len(picked)}", flush=True)
        for n in picked:
            frame = os.path.splitext(os.path.basename(n))[0]
            dst = os.path.join(ddir, "image_02", frame + ".png")
            if not os.path.exists(dst) or os.path.getsize(dst) == 0:
                with open(dst + ".part", "wb") as f:
                    f.write(z.read(n))
                os.replace(dst + ".part", dst)   # không để lại file dở nếu mất mạng
            oxts = n.replace("image_02/data", "oxts/data").replace(".png", ".txt")
            with open(os.path.join(ddir, "oxts", frame + ".txt"), "wb") as f:
                f.write(z.read(oxts))
            index.append({"drive": name, "frame": int(frame), "n_frames": len(imgs),
                          "source_item_id": n, "source_url": src})
    with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print("Tổng:", len(index), "ảnh")


if __name__ == "__main__":
    main()
