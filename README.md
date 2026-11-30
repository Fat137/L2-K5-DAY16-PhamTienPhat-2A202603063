# Day 16 · Đề C · Chọn mẫu đa dạng trong ngân sách gán nhãn

Nhóm **2A202603063**: Phạm Tiến Phát (2A202603063), Nguyễn Văn Quang (2A202603200), Lê Việt Long (2A202603043).

**Bài toán:** kho có 182 ảnh KITTI gồm nhiều frame gần trùng, nhưng ngân sách chỉ đủ gán nhãn **K = 20** ảnh. Hai cách chọn được so sánh trên cùng một kho:

- **baseline**: chọn ngẫu nhiên (seed 3063);
- **proposed**: phân k-means 20 cụm trên embedding ResNet18, rồi mỗi cụm lấy ảnh mà detector SSDlite kém chắc chắn nhất.

**Kết quả chính:**

| Chỉ số | Proposed | Baseline |
| --- | --- | --- |
| Số nhóm cảnh | **12/12** | 8/12 |
| Cặp gần trùng trên số cặp đã kiểm | 0/16 | 1/16 |
| Mẫu khó | 1/20 | 0/20 |

Về mẫu khó, proposed **không** hơn chọn ngẫu nhiên: trung bình 200 lần chọn ngẫu nhiên được 0,96/20. Chi tiết ở mục *Đối chứng và kết quả* và *Phân tích lỗi*.

| Tệp | Nội dung |
| --- | --- |
| `submission.json` | Cấu hình thử nghiệm |
| `data_manifest.csv` | 182 ảnh trong kho: nguồn, giấy phép, checksum, nhóm cảnh |
| `evidence/selected.csv` | 20 ảnh của mỗi cách, `verified` = mẫu khó theo nhãn tracklet |
| `evidence/pairs.csv` | Cặp đã kiểm bằng mắt (mẫu nộp) |
| `evidence/pairs_review.csv` | Bảng kiểm cặp đầy đủ: khoảng cách pHash, GPS, ghi chú, người kiểm |
| `evidence/results.json`, `evidence/extra_results.csv` | Tổng hợp số liệu, các cách phụ và 200 lần chọn ngẫu nhiên |
| `figures/` | Ảnh đã chọn của mỗi cách, ảnh ghép từng cặp, ca đúng/sai |
| `src/` | Mã chạy lại toàn bộ |

## Vấn đề và nghiên cứu

_Lê Việt Long bổ sung._

## Dữ liệu và quyền sử dụng

_Lê Việt Long bổ sung._

## Cài đặt và chạy lại

Đã chạy với Python 3.12 trên Windows 11, chỉ dùng CPU. Thư viện: torch 2.15.0+cpu, torchvision 0.29.2+cpu, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1, pillow 13.0.0, ImageHash 4.3.2.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

cd src
python kitti_fetch.py      # 1. tải 182 ảnh + OXTS + tracklet (~150 MB, đọc zip từ xa bằng HTTP Range)
python features.py         # 2. embedding ResNet18, pHash, độ không chắc chắn SSDlite, GPS (~1 phút CPU)
python select_samples.py   # 3. chọn K=20 ảnh: baseline, proposed, 2 cách phụ, 200 lần ngẫu nhiên
python evaluate.py         # 4. mở nhãn tracklet, ghi evidence/*.csv, data_manifest.csv, figures/
python finalize_pairs.py   # 5. sau khi người kiểm điền pairs_review.csv: ghi evidence/pairs.csv
python error_cases.py      # 6. hình ca đúng/sai
```

**Cấu hình** (`src/config.py`):

| Tham số | Giá trị |
| --- | --- |
| K | 20 |
| SEED | 3063 (random baseline và k-means `n_init=10`) |
| Khoảng điểm "không chắc chắn" | 0,2 ≤ score < 0,5, chỉ tính các lớp COCO person, bicycle, car, motorcycle, bus, truck |
| Ngưỡng gợi ý cùng vị trí | GPS < 15 m |

**Bước chạy lại khi demo:** `python select_samples.py && python evaluate.py`. Lệnh này cho đúng danh sách trong `evidence/selected.csv`, vì seed cố định và đặc trưng đã lưu trong `work/`.

## Đối chứng và kết quả

**Điều kiện so sánh.** Hai cách cùng chọn từ kho 182 ảnh, cùng K = 20, đơn vị đếm là **ảnh**. Ba chỉ số đều kiểm bằng thông tin độc lập với cách chọn:

| Chỉ số | Cách kiểm |
| --- | --- |
| Số nhóm cảnh | Số drive KITTI khác nhau trong 20 ảnh đã chọn (`scene_id` trong `selected.csv`) |
| Cặp gần trùng | Mỗi ảnh đã chọn ghép với ảnh có pHash gần nhất trong cùng danh sách, mỗi cặp ghi một lần, được 16 cặp cho mỗi cách. pHash khác với embedding ResNet18 mà proposed dùng. Người kiểm xem hai ảnh cạnh nhau (`figures/pairs/`) và quyết định |
| Mẫu khó | Ảnh có ≥ 1 Pedestrian, Person_sitting hoặc Cyclist nằm trong ảnh (truncation 0/1) và bị che một phần trở lên (occlusion 1/2) theo tracklet KITTI |

**Kết quả chính:**

| Cách | Nhóm cảnh | Cặp gần trùng / cặp đã kiểm | Mẫu khó | Tỷ lệ mẫu khó |
| --- | --- | --- | --- | --- |
| baseline: ngẫu nhiên (seed 3063) | 8/12 | 1/16 | 0/20 | 0% |
| **proposed**: k-means + không chắc chắn | **12/12** | **0/16** | 1/20 | 5% |
| *Tham chiếu:* cả kho | 12 | | 9/182 | 4,9% |

- **Nhóm cảnh:** proposed phủ đủ 12 drive, hơn baseline 4 nhóm.
- **Cặp gần trùng:** baseline có 1 cặp gần trùng thật, là 0036_000600 và 0036_000660: cùng đoạn đường có đường ray, cùng xe tải đỏ phía trước, cách nhau 6 giây. Proposed không có cặp nào.
- **Mẫu khó:** proposed 1/20 so với baseline 0/20, chênh **+5 điểm phần trăm**. Vì baseline bằng 0 nên chỉ báo chênh lệch tuyệt đối. Chênh lệch này **không có ý nghĩa**: tỷ lệ 5% bằng đúng tỷ lệ của cả kho, và 200 lần chọn ngẫu nhiên trung bình được 0,96/20 mẫu khó.

Bằng chứng:

- `evidence/selected.csv`, `evidence/pairs.csv`, `evidence/pairs_review.csv`.
- Ảnh đã chọn: `figures/selected_baseline.jpg` và `figures/selected_proposed.jpg`. Ảnh gắn chữ đỏ `KHO` là mẫu khó.

![proposed](figures/selected_proposed.jpg)
![baseline](figures/selected_baseline.jpg)

**Thử thách bổ sung: tách thành phần và chạy nhiều lần** (`evidence/extra_results.csv`):

| Cách | Nhóm cảnh | Mẫu khó | Cặp cùng drive và cách < 15 m (trên 190 cặp) |
| --- | --- | --- | --- |
| 200 lần ngẫu nhiên (seed 3064–3263), trung bình ± độ lệch chuẩn | 9,45 ± 1,10 (min 7, max 12) | 0,96 ± 0,91 (max 4) | 1,55 ± 1,62 (max 7) |
| chỉ đa dạng: k-means, mỗi cụm lấy ảnh gần tâm | 11 | 0 | 0 |
| chỉ không chắc chắn: 20 ảnh có điểm cao nhất | 8 | 0 | 0 |
| baseline | 8 | 0 | 0 |
| **proposed** | **12** | 1 | 0 |

- Lợi ích về độ phủ đến từ **phần đa dạng** (k-means): chỉ đa dạng đã được 11 nhóm.
- Chỉ dùng độ không chắc chắn thì 20 ảnh dồn vào 8 drive, kém như chọn ngẫu nhiên.
- Proposed cao hơn trung bình ngẫu nhiên khoảng 2,3 độ lệch chuẩn về số nhóm cảnh. Chỉ 5/200 lần chọn ngẫu nhiên (2,5%) đạt đủ 12 nhóm, và 33/200 lần đạt từ 11 nhóm trở lên.
- Về mẫu khó, cả hai thành phần đều không giúp được.

**Phân tích thêm, không chốt trước nên chỉ để tham khảo.** Nếu đếm ảnh có người đi bộ hoặc đi xe đạp trong khung, bất kể có bị che hay không:

| Cách | Số ảnh |
| --- | --- |
| proposed | 5/20 |
| chỉ không chắc chắn | 5/20 |
| baseline | 1/20 |
| cả kho | 27/182, tức 14,8% |

Có vẻ điểm không chắc chắn kéo được ảnh có người, nhưng không kéo được ảnh có người **bị che**. Cần kiểm chứng trên kho khác trước khi kết luận.

## Phân tích lỗi và bước tiếp theo

_Nguyễn Văn Quang bổ sung._

## Demo và đóng góp

_Bổ sung sau khi cả nhóm hoàn thành._

