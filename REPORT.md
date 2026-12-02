# Báo cáo Day 18

Mã số: 2A202603092

Link fork GitHub: https://github.com/manhdepzai123/K5-L2L3-Lab-Day18-2A202603092-HODANGMANH-DomainGap-Augmentation

Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA Tesla T4.

## 1. Dữ liệu và rà nhãn

Tôi thực hiện rà nhãn 24 ảnh test và 30 ảnh train với hai lớp đối tượng `car` và `person`. Sau khi rà nhãn, tôi xuất hai file XML và chạy lệnh `python scripts/lab.py labels` để chuyển đổi sang định dạng YOLO.

| Hạng mục | Test Real | Real Train | Tổng |
|---|---:|---:|---:|
| Số ảnh | 24 | 30 | 54 |
| Box giữ nguyên | 131 | 140 | 271 |
| Box chỉnh sửa | 2 | 0 | 2 |
| Box thêm mới | 3 | 4 | 7 |
| Box xóa | 10 | 37 | 47 |
| Car sau khi rà | 101 | 130 | 231 |
| Person sau khi rà | 35 | 14 | 49 |
| Tổng số box sau khi rà | 136 | 144 | 280 |

Các lỗi của nhãn gán sẵn gồm box thừa, thiếu box và box chưa phù hợp với đối tượng. Sau khi rà soát, tổng số nhãn giảm từ 320 xuống 280.

Trong ảnh `r034.jpg`, người đi bộ và một số ô tô nằm trong vùng bóng tối hoặc ở xa camera, gây khó khăn khi xác định đối tượng và giới hạn bounding box. Trong ảnh `r028.jpg`, nhiều ô tô đỗ sát nhau, bị che khuất một phần và có phương tiện bị cắt tại biên ảnh.

Trường hợp khó quyết định là những vật thể ở xa có kích thước nhỏ và độ tương phản thấp. Tôi áp dụng quy tắc bỏ qua vật thể quá nhỏ, không đủ rõ để nhận diện và không gán nhãn cho xe buýt, xe máy hoặc người đang đi xe.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 56.8 | 63.9 | 49.8 | 84.9 |
| synth_only | 33.3 | 39.5 | 27.1 | 95.5 |

Domain gap được tính từ cấu hình `synth_only`:

**Domain gap = 95.5 - 33.3 = 62.2 điểm AP50.**

Mô hình `synth_only` được huấn luyện bằng 448 ảnh mô phỏng, đạt AP50 trên ảnh mô phỏng là 95.5 nhưng chỉ đạt 33.3 trên ảnh thật. Trong khi đó, `real_only` chỉ sử dụng 30 ảnh thật nhưng đạt AP50 thật là 56.8. Kết quả cho thấy sự khác biệt lớn giữa hai miền dữ liệu.

Trong ảnh `r028.jpg`, mô hình `synth_only` bỏ sót 15/15 đối tượng theo tiêu chí đánh giá, gồm 11 car và 4 person. Ảnh có ánh sáng không đồng đều, nhiều phương tiện đỗ sát nhau, người đi bộ ở xa và một số đối tượng bị che khuất hoặc cắt tại biên ảnh.

So với ảnh mô phỏng CARLA, ảnh thật có kết cấu vật thể, bóng đổ, ánh sáng và bố cục giao thông phức tạp hơn. Đây có thể là nguyên nhân khiến mô hình học tốt trên dữ liệu mô phỏng nhưng nhận diện kém trên ảnh thật.

Ảnh minh chứng: [synth_only_misses.jpg](results/synth_only_misses.jpg).

## 3. Quá trình thử nghiệm

Tôi sử dụng metadata trong `data/synth.csv` để lọc tự động 448 ảnh mô phỏng với hai điều kiện `min_car = 1` và `min_person = 1`. Kết quả có 231 ảnh đáp ứng đồng thời hai điều kiện và 217 ảnh không được đưa vào tập ứng viên. Tôi giữ lại sự đa dạng về điều kiện ngày, đêm, mưa và sương mù.

Các lượt thử nghiệm sử dụng YOLO26n, 400 bước huấn luyện mục tiêu, imgsz 480, freeze 10 và seed 0.

### Thử nghiệm 1 – thu1

- **Giả thuyết:** Bổ sung dữ liệu mô phỏng chứa cả người và ô tô có thể cải thiện khả năng nhận diện trên ảnh thật.
- **Thay đổi:** Kết hợp 30 ảnh thật với 200 ảnh synthetic đã lọc, không sử dụng augmentation.
- **Kết quả:** AP50 thật đạt 57.4, tăng 0.6 điểm so với `real_only`. AP50 car đạt 67.4 và AP50 person đạt 47.3.
- **Quyết định:** Giảm số ảnh synthetic xuống 100 để kiểm tra ảnh hưởng của tỷ lệ trộn dữ liệu.

### Thử nghiệm 2 – thu2

- **Giả thuyết:** Giảm tỷ lệ ảnh mô phỏng có thể giúp hạn chế ảnh hưởng của domain gap.
- **Thay đổi:** Kết hợp 30 ảnh thật với 100 ảnh synthetic, giữ nguyên điều kiện lọc và không sử dụng augmentation.
- **Kết quả:** AP50 thật đạt 61.6, tăng 4.2 điểm so với `thu1`. AP50 car đạt 67.0 và AP50 person đạt 56.2.
- **Quyết định:** Giữ nguyên tỷ lệ trộn dữ liệu của `thu2` và bổ sung augmentation đơn giản bằng lật ngang.

### Thử nghiệm 3 – thu3

- **Giả thuyết:** Lật ngang giúp tăng tính đa dạng về vị trí và hướng xuất hiện của đối tượng.
- **Thay đổi:** Giữ nguyên cấu hình `thu2`, bổ sung `fliplr = 0.5`.
- **Kết quả:** AP50 thật đạt 58.3, giảm 3.3 điểm so với `thu2`. AP50 car tăng lên 69.3 nhưng AP50 person giảm xuống 47.3.
- **Quyết định:** Thử bổ sung Mosaic để đánh giá hiệu quả của augmentation nâng cao.

Qua quan sát [thu3_batch.jpg](results/thu3_batch.jpg), các mẫu `train-s-03-0034.jpg`, `train-s-04-0024.jpg` và `r059.jpg` có bounding box nhìn chung vẫn nằm đúng vùng đối tượng. Không quan sát thấy biến dạng nghiêm trọng trong các mẫu này.

### Thử nghiệm 4 – thu4

- **Giả thuyết:** Mosaic giúp tăng tính đa dạng về bố cục, kích thước và mật độ đối tượng.
- **Thay đổi:** Giữ nguyên cấu hình `thu3`, bổ sung `mosaic = 0.5`.
- **Kết quả:** AP50 thật đạt 59.9, tăng 1.6 điểm so với `thu3`. AP50 car đạt 68.4 và AP50 person đạt 51.3. Tuy nhiên, kết quả vẫn thấp hơn `thu2` 1.7 điểm.
- **Quyết định:** Chọn `thu2` vì có AP50 thật cao nhất trong các cấu hình đã thử.

Qua quan sát [thu4_batch.jpg](results/thu4_batch.jpg), các ô ảnh `train-s-03-0034.jpg`, `train-s-02-0017.jpg` và `r046.jpg` thể hiện rõ phép ghép Mosaic. Các cảnh có điều kiện ánh sáng và bối cảnh khác nhau được kết hợp trong cùng một mẫu. Bounding box nhìn chung vẫn bám theo đối tượng, tuy nhiên một số vật thể bị cắt tại vùng ghép và bố cục ảnh trở nên kém tự nhiên hơn.

## 4. Kết quả và kết luận

Kết quả từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 56.8 | 63.9 | 49.8 | 52.2 | 78.9 | 84.9 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.3 | 39.5 | 27.1 | 25.7 | 83.3 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 61.6 | 67.0 | 56.2 | 55.9 | 80.9 | 97.4 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 59.9 | 68.4 | 51.3 | 53.7 | 80.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 58.3 | 69.3 | 47.3 | 53.7 | 81.1 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.4 | 67.4 | 47.3 | 49.3 | 76.1 | 99.5 |

Cấu hình được chọn: **thu2**.

Cấu hình `thu2` sử dụng 30 ảnh thật kết hợp 100 ảnh synthetic có ít nhất một car và một person, không sử dụng augmentation, với 400 bước huấn luyện mục tiêu, imgsz 480 và freeze 10.

Chênh lệch AP50 so với `real_only`:

**61.6 - 56.8 = +4.8 điểm AP50.**

Kết quả cho thấy kết hợp dữ liệu thật và dữ liệu mô phỏng đã qua chọn lọc giúp cải thiện khả năng nhận diện trên ảnh thật. Tuy nhiên, tăng số lượng synthetic hoặc bổ sung nhiều phép augmentation không phải lúc nào cũng mang lại kết quả tốt hơn.

Giới hạn của bài thử nghiệm là cùng một tập 24 ảnh thật được sử dụng để đánh giá và lựa chọn cấu hình tốt nhất. Điều này có thể khiến cấu hình được chọn phù hợp quá mức với tập ảnh hiện tại. Do đó, mức cải thiện 4.8 điểm AP50 chưa đảm bảo mô hình sẽ đạt mức cải thiện tương tự trên một tập dữ liệu độc lập hoặc tập chấm riêng của Coach.