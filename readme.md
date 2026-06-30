# 🏥 Hệ Thống Trợ Lý Y Tế Định Tuyến Động Sâu (Deep Dynamic Routing)
 
*Hệ thống Trợ lý Y khoa Ứng dụng Trí tuệ Nhân tạo Đa phương thức (ANN, CNN, Stacked LSTM) kết hợp Bộ định tuyến thông minh để tự động nhận diện và phân loại luồng dữ liệu chẩn đoán theo thời gian thực.*
 
---
 
### **📦 1. Cài đặt Môi trường (Requirements)**
 
Để hệ thống chạy mượt mà toàn bộ quy trình (từ Train, Test đến chạy Web API), bạn cần mở Terminal/CMD và chạy 2 lệnh sau để cài đặt đầy đủ tất cả các thư viện:
 
**Lệnh 1: Cài đặt hệ sinh thái PyTorch (Hỗ trợ GPU)**
 
```bash
py -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```
 
**Lệnh 2: Cài đặt các thư viện lõi, xử lý dữ liệu và Web API**
 
```bash
py -m pip install pandas numpy matplotlib joblib tqdm scikit-learn Pillow opencv-python fastapi uvicorn python-multipart transformers accelerate bitsandbytes openpyxl
```
 
---
 
### **📂 2. Nguồn Dữ liệu (Datasets)**
 
- 🫀 **Bệnh Tim mạch:** [Heart Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- 🫁 **Viêm Phổi (Ảnh X-Quang):** [Chest X-Ray Pneumonia (Kaggle)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- 🧠 **Sóng Não (EEG):** [Epileptic Seizure Recognition (Kaggle)](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition)
---
 
### **🧠 3. Tổng quan Kiến trúc Mô hình**
 
| Loại Mạng | Loại Dữ liệu | Bệnh Lý | Tên Dataset (Kaggle) | Kết quả nổi bật |
|---|---|---|---|---|
| **ANN** | Dữ liệu Bảng (Tabular) | Bệnh Tim mạch (Nhồi máu cơ tim) | Heart Disease Dataset | Xử lý tốt các chỉ số y khoa tĩnh (Huyết áp, nhịp tim,...). |
| **CNN** | Dữ liệu Không gian (Images) | Viêm Phổi (X-Quang) | Chest X-Ray Images | Trích xuất đặc trưng hình ảnh mạnh mẽ, phân loại Normal/Pneumonia. |
| **LSTM** | Chuỗi thời gian (Time-series) | Động kinh (Sóng điện não - EEG) | Epileptic Seizure | Nhận diện xuất sắc mẫu sóng bất thường, Accuracy >76%, Recall nhãn bệnh >97%. |
 
#### 📌 Diễn giải nhãn dự đoán của mạng sóng não (LSTM)
 
Đầu ra của mô hình LSTM sẽ trả về các nhãn từ 1 đến 5 (dùng để dò theo số trên cột cuối cùng trong file Excel/CSV dữ liệu gốc):
 
- **Nhãn 5 (Mở mắt tĩnh):** Bệnh nhân đang ở trạng thái thức và mở mắt khi đo tín hiệu EEG.
- **Nhãn 4 (Nhắm mắt tĩnh):** Bệnh nhân đang ở trạng thái thức nhưng nhắm mắt khi đo tín hiệu EEG.
- **Nhãn 3 (Khỏe mạnh):** Ghi nhận tín hiệu EEG từ vùng não khỏe mạnh (trên bệnh nhân có khối u ở vùng khác).
- **Nhãn 2 (Khối u não):** Ghi nhận tín hiệu EEG trực tiếp từ vùng não có chứa khối u.
- **Nhãn 1 (Động kinh):** Đang ghi nhận hoạt động phát cơn co giật / động kinh (Seizure activity).
---
 
### **⚙️ 4. Quy trình Huấn luyện & Xử lý dữ liệu (Machine Learning Pipeline)**
 
Nếu bạn muốn huấn luyện lại từ đầu hoặc đánh giá mô hình, mở CMD tại thư mục gốc và chạy các lệnh sau:
 
**Bước 1: Huấn luyện mô hình (Training)**
 
Hệ thống sẽ học từ dữ liệu thô, tự động lưu trọng số tốt nhất vào thư mục `models_weights/` và xuất biểu đồ huấn luyện.
 
```bash
python train.py
```
 
**Bước 2: Đánh giá mô hình (Evaluation)**
 
Xuất báo cáo khoa học (Classification Report, Confusion Matrix) chi tiết của cả 3 mạng.
 
```bash
python evaluate.py
```
 
**Bước 3: Trích xuất dữ liệu Demo (Chuẩn bị cho test Web)**
 
Lệnh này tạo ra thư mục `Frontend_Test_Data_Full` chứa ảnh X-quang (đã chia thư mục) và file CSV để test thủ công trên Web đảm bảo khách quan 100%.
 
```bash
python extract_test_data.py
```
 
---
 
### **🚀 5. Hướng dẫn Khởi chạy Ứng dụng (Giao diện Web)**
 
Để trải nghiệm hệ thống Trợ lý ảo hoàn chỉnh, bạn cần chạy song song cả Backend và Frontend:
 
**Terminal 1: Khởi chạy Backend (Máy chủ AI)**
 
Mở CMD tại thư mục chứa file `main.py` và chạy lệnh:
 
```bash
py main.py
```
 
**Terminal 2: Khởi chạy Frontend (Giao diện người dùng)**
 
Mở CMD tại thư mục chứa code Frontend và chạy lệnh:
 
```bash
npm run dev
```
 
> **Lưu ý:** Sau khi code chạy xong, ấn vào đường link localhost (ví dụ: `http://localhost:3000`) hiện ra trên Terminal để sử dụng hệ thống!
 
