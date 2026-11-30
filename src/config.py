"""Cấu hình chốt trước khi chạy (không chỉnh theo kết quả)."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "kitti_raw")
WORK = os.path.join(ROOT, "work")          # đặc trưng trung gian (gitignored)
EVID = os.path.join(ROOT, "evidence")
FIG = os.path.join(ROOT, "figures")

K = 20              # ngân sách gán nhãn: 20 ảnh (đề C cho phép 15-25)
SEED = 3063         # seed chung cho random baseline và k-means
N_RANDOM_RUNS = 200  # số lần lặp random để báo trung bình (thử thách bổ sung)

# Lớp người dễ tổn thương trong tracklet KITTI; mẫu khó = có ít nhất một đối tượng
# thuộc các lớp này nằm trong ảnh (truncation 0/1) và bị che một phần trở lên (occlusion 1/2).
HARD_CLASSES = {"Pedestrian", "Person_sitting", "Cyclist"}

# Detector dùng để đo "không chắc chắn": số phát hiện có điểm trong [LOW, HIGH).
DET_LOW, DET_HIGH = 0.2, 0.5
# Lớp COCO liên quan giao thông: person, bicycle, car, motorcycle, bus, truck
DET_CLASSES = {1, 2, 3, 4, 6, 8}

# Hai frame được coi là cùng vị trí (gợi ý gần trùng) nếu cùng drive và
# xe cách nhau dưới GPS_NEAR_M mét theo OXTS. Kết luận cuối cùng vẫn kiểm bằng mắt.
GPS_NEAR_M = 15.0
