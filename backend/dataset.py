import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from PIL import Image
import joblib
# =====================================================================
# 1. ĐỌC VÀ TIỀN XỬ LÝ DỮ LIỆU BẢNG LÂM SÀNG (ANN - heart.csv)
# =====================================================================
def get_tabular_dataset(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ Không tìm thấy file dữ liệu tim mạch tại: {csv_path}")
        
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :-1].values  # Lấy đúng 13 cột thuộc tính lâm sàng
    y = df.iloc[:, -1].values   # Cột cuối cùng là nhãn target (0 hoặc 1)
    
    # Chuẩn hóa Z-score toàn bộ bảng dữ liệu thô để trị bệnh dự đoán ra 0%
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
# --- CẬP NHẬT: LƯU SCALER CỦA ANN ---
    os.makedirs(os.path.join("models_weights", "ANN"), exist_ok=True)
    joblib.dump(scaler, os.path.join("models_weights", "ANN", "ann_scaler.pkl"))

    # Đóng gói thành Custom Tensor Dataset để PyTorch có thể tự động băm cắt
    tensor_x = torch.tensor(X_scaled, dtype=torch.float32)
    tensor_y = torch.tensor(y, dtype=torch.long)
    return torch.utils.data.TensorDataset(tensor_x, tensor_y)

# =====================================================================
# 2. ĐỌC VÀ XỬ LÝ DỮ LIỆU HÌNH ẢNH X-QUANG (CNN - ALL_IMAGES)
# =====================================================================
class MedicalImageDataset(Dataset):
    """Dataset đọc ảnh trực tiếp từ thư mục ALL_IMAGES và gán nhãn tự động dạng ảnh xám 1 kênh"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.class_to_idx = {"NORMAL": 0, "PNEUMONIA": 1}
        
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"❌ Không tìm thấy thư mục ảnh tổng tại: {root_dir}")
            
        for class_name in ["NORMAL", "PNEUMONIA"]:
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.image_paths.append(os.path.join(class_dir, img_name))
                        self.labels.append(self.class_to_idx[class_name])
                        
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # SỬA LỖI ĐỊNH DẠNG: Đổi từ 'RGB' về 'L' (Grayscale - Ảnh xám 1 kênh) để khớp 100% với mô hình
        image = Image.open(img_path).convert('L')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

# =====================================================================
# 3. ĐỌC VÀ ĐỊNH HÌNH CHUỖI THỜI GIAN ĐIỆN NÃO ĐỒ (LSTM - eeg_data.csv) =====================================================================
# =====================================================================
# 3. ĐỌC VÀ ĐỊNH HÌNH CHUỖI THỜI GIAN ĐIỆN NÃO ĐỒ (LSTM - eeg_data.csv)
# =====================================================================
def get_sequence_dataset(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ Không tìm thấy file dữ liệu điện não đồ tại: {csv_path}")
        
    df = pd.read_csv(csv_path)
    X = df.iloc[:, 1:-1].values  
    y = df.iloc[:, -1].values - 1   
    
    # --- VŨ KHÍ MỚI: CHUẨN HÓA BIÊN ĐỘ SÓNG (STANDARD SCALER) ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # ------------------------------------------------------------
    
    # --- CẬP NHẬT: LƯU SCALER CỦA LSTM ---
    os.makedirs(os.path.join("models_weights", "LSTM"), exist_ok=True)
    joblib.dump(scaler, os.path.join("models_weights", "LSTM", "lstm_scaler.pkl"))

    # Dùng X_scaled thay vì X thô như lúc trước
    tensor_x = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(-1)
    tensor_y = torch.tensor(y, dtype=torch.long)
    return torch.utils.data.TensorDataset(tensor_x, tensor_y)
# =====================================================================
# HÀM ĐIỀU PHỐI CHUNG: PHÂN CHIA ĐỒNG BỘ THEO TỶ LỆ VÀNG 65/15/20
# =====================================================================
def get_medical_loaders(base_dir="datasets", batch_size=32):
    loaders = {}
    train_pct, val_pct, test_pct = 0.65, 0.15, 0.20
    generator = torch.Generator().manual_seed(42) # Cố định seed phân chia dữ liệu

    # --- 1. XỬ LÝ PHÂN CHIA CHO MẠNG TABULAR (ANN) ---
    try:
        ann_path = os.path.join(base_dir, "tabular", "heart.csv")
        full_ann_dataset = get_tabular_dataset(ann_path)
        total_ann = len(full_ann_dataset)
        
        ann_tr = int(total_ann * train_pct)
        ann_va = int(total_ann * val_pct)
        ann_te = total_ann - ann_tr - ann_va
        
        ann_train, ann_val, ann_test = random_split(full_ann_dataset, [ann_tr, ann_va, ann_te], generator=generator)
        loaders['ann'] = {
            'train': DataLoader(ann_train, batch_size=batch_size, shuffle=True),
            'val': DataLoader(ann_val, batch_size=batch_size, shuffle=False),
            'test': DataLoader(ann_test, batch_size=batch_size, shuffle=False)
        }
        print(f"📊 [ANN Data] Đọc file thực tế! Tổng: {total_ann} dòng | Train: {len(ann_train)} | Val: {len(ann_val)} | Test: {len(ann_test)}")
    except Exception as e:
        print(f"⚠️ Bỏ qua nạp dữ liệu ANN do: {e}")

    # --- 2. XỬ LÝ PHÂN CHIA CHO MẠNG HÌNH ẢNH (CNN) ---
    try:
        # Tách riêng biệt 2 bộ xử lý ảnh (Một bộ làm khó lúc Train, một bộ giữ nguyên lúc Test)
        
        # BỘ 1: Dùng cho tập Train (Kèm Data Augmentation chống Overfitting răng cưa)
        train_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5), # Tỷ lệ 50% bị lật ngang ảnh phổi
            transforms.RandomRotation(degrees=10),  # Xoay ngẫu nhiên từ -10 đến +10 độ
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])
        
        # BỘ 2: Dùng cho Val và Test (Tuyệt đối không xoay lật, chỉ resize và scale chuẩn)
        test_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])
        
        cnn_root_dir = os.path.join(base_dir, "images", "ALL_IMAGES")
        
        # Khởi tạo 2 dataset song song để gán đúng loại Transforms
        full_cnn_train_dataset = MedicalImageDataset(root_dir=cnn_root_dir, transform=train_transforms)
        full_cnn_test_dataset = MedicalImageDataset(root_dir=cnn_root_dir, transform=test_transforms)
        
        total_cnn = len(full_cnn_train_dataset)
        cnn_tr = int(total_cnn * train_pct)
        cnn_va = int(total_cnn * val_pct)
        cnn_te = total_cnn - cnn_tr - cnn_va
        
        # Cắt tập Train từ dataset có Augmentation
        cnn_train, _, _ = random_split(full_cnn_train_dataset, [cnn_tr, cnn_va, cnn_te], generator=generator)
        # Cắt tập Val và Test từ dataset giữ nguyên gốc
        _, cnn_val, cnn_test = random_split(full_cnn_test_dataset, [cnn_tr, cnn_va, cnn_te], generator=generator)
        
        loaders['cnn'] = {
            'train': DataLoader(cnn_train, batch_size=batch_size, shuffle=True),
            'val': DataLoader(cnn_val, batch_size=batch_size, shuffle=False),
            'test': DataLoader(cnn_test, batch_size=batch_size, shuffle=False)
        }
        print(f"🫁 [CNN Data] Đọc thư mục thực tế! Tổng: {total_cnn} ảnh | Train (Augmented): {len(cnn_train)} | Val: {len(cnn_val)} | Test: {len(cnn_test)}")
    except Exception as e:
        print(f"⚠️ Bỏ qua nạp dữ liệu CNN do: {e}")

    # --- 3. XỬ LÝ PHÂN CHIA CHO MẠNG CHUỖI THỜI GIAN (LSTM) ---
    try:
        lstm_path = os.path.join(base_dir, "timeseries", "eeg_data.csv")
        full_lstm_dataset = get_sequence_dataset(lstm_path)
        total_lstm = len(full_lstm_dataset)
        
        lstm_tr = int(total_lstm * train_pct)
        lstm_va = int(total_lstm * val_pct)
        lstm_te = total_lstm - lstm_tr - lstm_va
        
        lstm_train, lstm_val, lstm_test = random_split(full_lstm_dataset, [lstm_tr, lstm_va, lstm_te], generator=generator)
        loaders['lstm'] = {
            'train': DataLoader(lstm_train, batch_size=batch_size, shuffle=True),
            'val': DataLoader(lstm_val, batch_size=batch_size, shuffle=False),
            'test': DataLoader(lstm_test, batch_size=batch_size, shuffle=False)
        }
        print(f"🧠 [LSTM Data] Đọc file thực tế! Tổng: {total_lstm} chuỗi | Train: {len(lstm_train)} | Val: {len(lstm_val)} | Test: {len(lstm_test)}")
    except Exception as e:
        print(f"⚠️ Bỏ qua nạp dữ liệu LSTM do: {e}")

    return loaders