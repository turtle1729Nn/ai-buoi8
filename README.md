# Buổi 8: AI hoạt động như thế nào? Báo cáo bài tập

Họ tên: Nguyễn Ngọc Khánh  |  MSSV: 26022889  |  Lớp: K71-AI3

## 1. Cách chạy
Cần Python 3. Chạy từ thư mục gốc:

    pip install numpy pandas scikit-learn matplotlib
    python code/15_iris_knn_vs_mlp.py

## 2. Hoạt động: phân loại hoa Iris bằng k-NN và MLP
Dữ liệu: 150 mẫu, 4 đặc trưng, 3 loài. Chia 105 mẫu huấn luyện và 45 mẫu kiểm tra (random_state=42, stratify). Cả hai mô hình đều được chuẩn hóa đặc trưng.

| Mô hình | Train | Test | Kiểm tra chéo 5 phần |
|---|---|---|---|
| k-NN (k=5) | 0.981 | 0.911 (41/45) | 0.960 ± 0.025 |
| MLP (16, 8) | 0.990 | 0.956 (43/45) | 0.967 ± 0.030 |

Nhận xét:
- Trên tập kiểm tra, MLP đúng nhiều hơn k-NN 2 mẫu. Lỗi của cả hai đều là nhầm virginica thành versicolor (k-NN: 4 mẫu, MLP: 2 mẫu).
- Kiểm tra chéo cho kết quả gần như nhau (chênh 0.007, nhỏ hơn độ lệch chuẩn), nên chưa thể kết luận MLP tốt hơn.
- k-NN viết từ đầu (`04_knn_scratch.py`, không chuẩn hóa) đạt 0.978 với cùng cách chia. Vậy chuẩn hóa không phải lúc nào cũng làm tăng độ chính xác, dù thường được khuyến nghị cho k-NN.

## 3. Câu hỏi thảo luận

### Khi nào nên dùng hệ chuyên gia thay vì học máy?
Khi tri thức rõ ràng, ổn định, phạm vi hẹp và viết được thành luật NẾU–THÌ; khi có ít hoặc không có dữ liệu; và khi cần giải thích vì sao ra kết luận. Ví dụ: tư vấn thuế theo quy định. Nếu quy luật khó viết thành luật (nhận dạng ảnh) hoặc luật quá nhiều, dễ mâu thuẫn, thì học máy phù hợp hơn.

### Vì sao học sâu cần nhiều dữ liệu và năng lực tính toán?
Mạng có hàng triệu đến hàng tỷ trọng số và phải tự học đặc trưng từ dữ liệu thô. Ít dữ liệu thì mạng dễ quá khớp: nhớ tập huấn luyện nhưng kém trên dữ liệu mới. Huấn luyện gồm rất nhiều phép nhân ma trận, lặp qua nhiều epoch, nên cần GPU/TPU để tính song song.

### Ba phương pháp khác nhau thế nào?
| Tiêu chí | Hệ chuyên gia | Học máy | Học sâu |
|---|---|---|---|
| Nguồn tri thức | Chuyên gia viết luật | Học từ dữ liệu | Tự học đặc trưng từ dữ liệu thô |
| Dữ liệu cần | Ít | Vừa phải | Thường rất nhiều |
| Giải thích | Rõ | Tùy mô hình | Khó |
| Cập nhật | Sửa luật | Huấn luyện lại | Huấn luyện lại, thường cần GPU |

Học sâu là một nhánh của học máy, học máy là một nhánh của AI.

## 4. Kiến trúc cơ bản của mạng nơ-ron (LLO16)
- Một nơ-ron tính z = w·x + b, rồi y = f(z), với f là hàm kích hoạt (sigmoid, tanh, ReLU).
- Mạng gồm lớp đầu vào, một hay nhiều lớp ẩn và lớp đầu ra.
- Huấn luyện lặp lại: lan truyền tới, tính mất mát, lan truyền ngược, cập nhật w ← w − η·∂L/∂w.
- Không có hàm phi tuyến thì nhiều lớp chỉ tương đương một phép biến đổi tuyến tính.

## 5. Kết quả chạy 14 chương trình mẫu
| File | Kết quả chính |
|---|---|
| 01 hồi quy tuyến tính | RMSE 0.71, R² 0.897 |
| 02 hạ gradient | MSE 30.053 → 0.652; w=0.873, b=0.915 |
| 03 logistic | accuracy 0.867 |
| 04 k-NN từ đầu | accuracy 0.978 |
| 05 cây quyết định | accuracy 0.933 |
| 06 k-means | hội tụ sau 8 vòng; cụm 50/60/40 |
| 07 Q-learning | chính sách tránh bẫy, đi tới đích |
| 08 perceptron | AND, OR: 1.00; XOR: 0.50 |
| 09 lan truyền | p=0.542, L=0.21 |
| 10 MLP giải XOR | loss 0.0006; dự đoán 0.02, 0.98, 0.98, 0.03 |
| 11 moons (test) | logistic 0.908; k-NN 0.950; cây 0.908; MLP 0.942 |
| 12 chữ số | train 1.0; test 0.976 |
| 13 tích chập | ảnh 8×8 → bản đồ đặc trưng 6×6 |
| 14 điều chuẩn (test) | không 0.850; weight decay 0.858; early stopping 0.800 |

Ở bài 14, early stopping cho kết quả thấp nhất, cho thấy hiệu quả điều chuẩn phụ thuộc dữ liệu và cấu hình.
