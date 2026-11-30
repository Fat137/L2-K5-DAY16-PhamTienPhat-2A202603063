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

**Phạm vi.** Kho ảnh lái xe có nhiều frame liên tiếp trong cùng một chuyến, nên rất nhiều ảnh gần giống nhau. Ngân sách chỉ đủ gán nhãn 20 ảnh. Mục tiêu là chọn 20 ảnh:

1. trải ra nhiều cảnh (chuyến) khác nhau;
2. ít cặp gần trùng;
3. vẫn giữ được mẫu khó, cụ thể là người đi bộ hoặc người đi xe đạp bị che khuất.

Bài này đánh giá chất lượng **chọn dữ liệu** qua độ phủ nhóm cảnh, số cặp gần trùng và số mẫu khó. Các mô hình được giữ nguyên trọng số, nên thí nghiệm không đo mức thay đổi recall sau khi gán nhãn.

**Giả thuyết.** Trên cùng kho và cùng K = 20, phân cụm embedding rồi lấy mỗi cụm một ảnh sẽ:

- phủ nhiều nhóm cảnh hơn và có ít cặp gần trùng hơn chọn ngẫu nhiên;
- giữ được nhiều mẫu khó hơn, nhờ ưu tiên ảnh mà detector kém chắc chắn trong từng cụm.

**Tài liệu đã đọc.**

- Sener & Savarese (ICLR 2018) xem việc chọn mẫu là bài toán core-set. Một tập con đại diện giúp giảm khoảng cách lớn nhất từ mỗi ảnh trong kho đến ảnh đại diện gần nhất trong không gian đặc trưng. [Bài báo Core-Set](https://arxiv.org/abs/1708.00489)
- Ash và cộng sự (ICLR 2020) dùng nhãn dự đoán để tính embedding gradient cho từng mẫu. Độ lớn của embedding phản ánh độ không chắc chắn, còn bước chọn tâm theo k-means++ ưu tiên các embedding cách xa nhau. Đây là cách BADGE kết hợp hai tiêu chí trong cùng một bước chọn lô ảnh. [Bài báo BADGE](https://arxiv.org/abs/1906.03671)
- Wang & Zhao (CVPR 2025, slide R03) kết hợp độ không chắc chắn và độ đa dạng cho phát hiện vật thể 3D trong nhà. Tài liệu FiftyOne Brain (slide R10–R11) minh họa cách dùng độ tương đồng để tìm ảnh gần trùng và xếp hạng độ độc đáo của ảnh. [Bài báo CVPR](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Uncertainty_Meets_Diversity_A_Comprehensive_Active_Learning_Framework_for_Indoor_CVPR_2025_paper.html) · [Tài liệu FiftyOne Brain](https://docs.voxel51.com/brain.html)

**Lý do chọn phương pháp.**

- Chạy được trên CPU trong vài phút, không cần huấn luyện.
- ResNet18 cung cấp embedding để gom các ảnh có đặc trưng thị giác tương tự. Cách proposed chia kho thành 20 cụm bằng k-means và lấy một ảnh mỗi cụm.
- SSDlite320 là detector nhẹ có sẵn trong torchvision (slide R26). Trong từng cụm, nhóm ưu tiên ảnh có nhiều phát hiện thuộc các lớp giao thông với điểm từ 0,2 đến dưới 0,5. Khi bằng điểm, nhóm lấy ảnh gần tâm cụm hơn.

Nhóm tách hai thành phần (chỉ đa dạng, chỉ không chắc chắn) để xem thành phần nào đóng góp. Kết quả ở phần thử thách bổ sung.

## Dữ liệu và quyền sử dụng

**Nguồn.** KITTI raw data, ngày thu 2011_09_26, camera màu trái `image_02` của bản `*_sync`.

| Trang và giấy phép | Trích dẫn dữ liệu |
| --- | --- |
| [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php), giấy phép [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Nhóm dùng dữ liệu cho bài lab phi thương mại. Ảnh được chia sẻ cần ghi công và dẫn giấy phép. Khi chia sẻ bản phái sinh, ghi rõ thay đổi và áp dụng cùng giấy phép. | A. Geiger, P. Lenz, C. Stiller, R. Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013. [Trang trích dẫn KITTI](https://www.cvlibs.net/datasets/kitti/#citation) |

**Lý do chọn.**

- Mỗi drive là một chuyến thu liên tục ở 10 Hz, nên trong một drive có rất nhiều frame gần trùng, đúng tình huống của đề C.
- Có mã chuyến (drive) để kiểm số nhóm cảnh một cách độc lập.
- Có GPS/IMU (OXTS) để kiểm hai frame có cùng vị trí hay không.
- Có nhãn tracklet 3D kèm cờ che khuất (occlusion) và cắt mép (truncation), dùng để kiểm mẫu khó mà không phải tự gán nhãn.
- Giấy phép cho phép đưa ảnh minh họa lên repo.

Theo hướng dẫn của nhóm, dữ liệu cabin và dữ liệu dự án Day 12/Day 13 thuộc phạm vi cam kết bảo mật và không được công khai ảnh. Nhóm chọn KITTI Raw để có nguồn dữ liệu công khai kèm điều khoản chia sẻ ảnh minh họa.

**Kho ứng viên** (`role = pool`, chốt trước khi chạy bất kỳ cách chọn nào):

- **12 drive**, đủ ba loại cảnh của KITTI:

  | Loại cảnh | Drive |
  | --- | --- |
  | City | 0005, 0009, 0011, 0014, 0018, 0057 |
  | Residential | 0019, 0022, 0036, 0061 |
  | Road | 0015, 0028 |

- Mỗi drive lấy 1 frame mỗi 30 frame (khoảng 3 giây), được **182 ảnh**.
- Drive dài đóng góp nhiều ảnh hơn, từ 6 ảnh (0005) đến 27 ảnh (0022, 0036). Giống thực tế: chuyến dài chiếm phần lớn kho.
- Không có tập train/dev/test vì không huấn luyện. Mọi tham số được chốt trong `src/config.py` trước khi chạy.
- Các cách chọn chỉ thấy ảnh. Nhãn tracklet chỉ được mở trong `src/evaluate.py`, sau khi đã ghi danh sách chọn vào `work/selection.json`.

**Mô hình.** Trọng số torchvision: ResNet18 `IMAGENET1K_V1` và SSDlite320 MobileNetV3 `COCO_V1`. Mã torchvision theo giấy phép BSD-3-Clause. Trọng số huấn luyện trên ImageNet và COCO, chỉ dùng cho mục đích học tập trong lab.

**Ảnh trên repo.**

- Ảnh gốc **không** đưa lên repo (`data/` nằm trong `.gitignore`). Ai cũng tải lại được bằng `src/kitti_fetch.py`.
- Trong `figures/` chỉ có ảnh thu nhỏ và ảnh ghép từ KITTI, kèm trích dẫn ở trên, theo cùng giấy phép CC BY-NC-SA 3.0.

**Giới hạn.**

- Kho chỉ lấy các drive ở khu vực Karlsruhe (Đức) được ghi trong một ngày, nên phạm vi kiểm chứng về điều kiện ghi hình và bối cảnh giao thông còn hẹp.
- Tracklet chỉ gán cho vật trong vùng LiDAR thấy được. Có vật bị che hoàn toàn trong ảnh vẫn có nhãn (xem mục Phân tích lỗi).
- Mẫu khó rất hiếm trong kho: 9/182 ảnh, tức 4,9%.

`data_manifest.csv` có một dòng cho mỗi ảnh: URL tệp zip nguồn, đường dẫn ảnh trong zip (`source_item_id`), mã SHA-256 rút gọn, `group_id` = drive.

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

Ảnh minh họa: `figures/error_cases.jpg`.

![error cases](figures/error_cases.jpg)

1. **Bỏ sót mẫu khó vì mỗi cụm chỉ lấy một ảnh.**
   - 4 trong 9 mẫu khó nằm cùng drive 0019 và rơi vào cùng cụm 16; 2 mẫu khác của drive 0011 cùng cụm 12.
   - Proposed chỉ lấy một ảnh mỗi cụm, nên tối đa lấy được 2 trong 6 mẫu khó này. Thực tế chỉ lấy được 0019_000360.
   - Ở cụm 12, proposed chọn 0011_000060 (điểm không chắc chắn 4, chỉ có người đi bộ nhìn rõ), bỏ qua 0011_000090 và 0011_000120: đây là các ảnh có người đi xe đạp bị che, nhưng điểm không chắc chắn chỉ 0–1.
2. **Điểm không chắc chắn của SSDlite không phản ánh việc che khuất.**
   - SSDlite320 thu ảnh 1242×375 về 320×320, nên người ở xa chỉ còn vài pixel và detector không phát hiện gì: điểm bằng 0 chứ không phải "không chắc chắn".
   - 5/9 mẫu khó có điểm 0, ví dụ 0036_000150, 0019_000090, 0014_000300. Vì vậy cả bốn cách đều không chọn được chúng.
3. **Nhãn tracklet và mắt người không khớp.**
   - 0036_000150 được tính là mẫu khó (Pedestrian, occlusion 2), nhưng xem ảnh không thấy người: người bị ô tô đỗ che gần hết.
   - Quy tắc chỉ dựa vào nhãn tính cả ca mà người gán nhãn sẽ không vẽ box. Ngược lại, 0005_000150 có người đi xe đạp rõ ràng nhưng không bị che nên không tính là khó.
4. **Ảnh giống nhau nhưng khác nơi.**
   - 0015_000090 và 0036_000660 có pHash gần nhau (16) và trông giống nhau (đường có ray tàu điện bên trái, cỏ bên phải), nhưng GPS cách nhau 6,8 km.
   - Người kiểm ghi `false`. Cả kho không có cặp khác drive nào cách nhau dưới 15 m, nên dùng drive làm nhóm cảnh là hợp lệ.
   - Đổi lại, ngưỡng GPS 15 m bỏ sót cặp gần trùng thật 0036_000600 và 0036_000660, vì xe chạy được 81 m giữa hai frame. GPS chỉ nên dùng làm gợi ý, quyết định cuối vẫn phải kiểm bằng mắt.

**Bước tiếp theo:**

- Thay "mỗi cụm 1 ảnh" bằng phân bổ ngân sách theo cụm: cụm có nhiều ảnh không chắc chắn được lấy 2 ảnh.
- Đo độ không chắc chắn bằng detector chạy ở độ phân giải gốc, chia ảnh thành ô (tile) để thấy người nhỏ. Hoặc dùng bất đồng giữa hai detector.
- Định nghĩa mẫu khó theo cả nhãn và kiểm mắt (occlusion 1 trên ảnh, hoặc occlusion 2 nhưng còn thấy được).
- Chạy lại trên kho có nhiều mẫu khó hơn (KITTI tracking, hoặc thêm drive City đông người) để biết chênh lệch có ý nghĩa không.

## Demo và đóng góp

| Thành viên | Đã làm |
| --- | --- |
| Phạm Tiến Phát (2A202603063) | Pipeline `src/`: tải dữ liệu bằng HTTP Range, đặc trưng, chọn mẫu, đánh giá. Chạy thí nghiệm, viết mục Cài đặt và Kết quả. |
| Lê Việt Long (2A202603043) | Đọc tài liệu và viết mục Vấn đề và nghiên cứu. Kiểm giấy phép KITTI và trọng số mô hình, viết mục Dữ liệu và quyền sử dụng. |
| Nguyễn Văn Quang (2A202603200) | Kiểm bằng mắt 32 cặp ảnh (`evidence/pairs_review.csv`) và đối chiếu mẫu khó với nhãn. Viết mục Phân tích lỗi, làm `figures/error_cases.jpg`. |

**Bước demo:** chạy `python select_samples.py && python evaluate.py`, mở `figures/selected_proposed.jpg` và giải thích vì sao 0011_000090 (mẫu khó) bị bỏ sót.

