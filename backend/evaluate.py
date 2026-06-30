import os
import json
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score # Đã thêm roc_auc_score

# Nhúng bộ nạp dữ liệu và cấu hình mạng của bạn
from dataset import get_medical_loaders
from models import TabularANN, ImageCNN, TimeSeriesLSTM

# Cấu hình thiết bị tăng tốc (Ưu tiên GPU CUDA nếu có)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Đang cấu hình phần cứng đánh giá: {device} ---")

def evaluate_test_set(model_name, model, test_loader, weights_path):
    """
    Hàm gọi tập dữ liệu Test (20%) đã giấu kín ra để đánh giá mô hình
    """
    print(f"\n🔍 ĐANG TIẾN HÀNH ĐÁNH GIÁ MẠNG: [ {model_name.upper()} ] TRÊN TẬP TEST BÍ MẬT...")
    
    # 1. Tải bộ trọng số tốt nhất đã train trước đó vào mạng
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"✅ Đã nạp thành công trọng số gốc tại: {weights_path}")
    else:
        print(f"❌ Không tìm thấy file trọng số tại {weights_path}. Vui lòng train mô hình trước!")
        return

    model.to(device)
    model.eval() # Chuyển mạng sang chế độ đánh giá
    
    all_preds = []
    all_labels = []
    all_probs = [] # Mảng mới để lưu xác suất (phục vụ tính AUC-ROC)
    
    # 2. Quét qua tập dữ liệu Test không cập nhật Gradient
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc=f"Scanning Test {model_name.upper()}"):
            inputs, labels = inputs.to(device), labels.to(device)
            if model_name == 'ann':
                inputs = inputs.float()
                
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1) # Lấy xác suất
            _, predicted = torch.max(outputs, 1)
            
            # Đẩy dữ liệu từ GPU về CPU để làm thống kê bằng Sklearn
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    # 3. Tính toán các chỉ số y khoa nâng cao (Precision, Recall, F1-Score, AUC-ROC)
    print(f"\n📊 --- KẾT QUẢ ĐÁNH GIÁ CHUYÊN SÂU MẠNG {model_name.upper()} ---")
    
    # Định nghĩa nhãn tương ứng cho từng loại mạng
    if model_name == 'ann' or model_name == 'cnn':
        target_names = ['Bình thường', 'Có bệnh']
    else: 
        target_names = ['Động kinh', 'U não', 'Khỏe mạnh', 'Nhắm mắt tĩnh', 'Mở mắt tĩnh']
        
    # In bảng Classification Report
    report = classification_report(all_labels, all_preds, target_names=target_names, digits=4)
    print(report)
    
    # === TÍNH VÀ IN CHỈ SỐ AUC-ROC ===
    try:
        if len(target_names) == 2:
            # Nếu là nhị phân, chỉ cần xác suất của nhãn Positive (Cột index 1)
            auc = roc_auc_score(all_labels, np.array(all_probs)[:, 1])
        else:
            # Nếu là đa lớp (Multi-class), dùng chiến lược One-vs-Rest (ovr)
            auc = roc_auc_score(all_labels, all_probs, multi_class='ovr')
        print(f"🌟 Chỉ số AUC-ROC (Khả năng phân loại tổng quát): {auc:.4f}")
    except Exception as e:
        print(f"⚠️ Không thể tính AUC-ROC: {e}")
        
    # In Ma trận nhầm lẫn (Confusion Matrix) ra terminal
    cm = confusion_matrix(all_labels, all_preds)
    print("\n🧩 Ma trận nhầm lẫn (Confusion Matrix):")
    print(cm)
    print("-" * 60)

    # 4. LƯU MA TRẬN RA FILE JSON CHO FRONTEND REACT ĐỌC
    log_dir = os.path.join("models_weights", model_name.upper(), "log")
    os.makedirs(log_dir, exist_ok=True)
    json_path = os.path.join(log_dir, "confusion_matrix.json")
    
    matrix_data = {
        "labels": target_names,
        "matrix": cm.tolist() 
    }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(matrix_data, f, ensure_ascii=False, indent=4)
    print(f"💾 Đã lưu Ma trận nhầm lẫn cho Web tại: {json_path}\n")

if __name__ == '__main__':
    try:
        BASE_DIR = "datasets"
        loaders = get_medical_loaders(BASE_DIR, batch_size=32)
        
        if 'ann' in loaders:
            ann_model = TabularANN()
            weights = os.path.join("models_weights", "ANN", "ann_weights.pth")
            evaluate_test_set('ann', ann_model, loaders['ann']['test'], weights)
            
        if 'cnn' in loaders:
            cnn_model = ImageCNN()
            weights = os.path.join("models_weights", "CNN", "cnn_weights.pth")
            evaluate_test_set('cnn', cnn_model, loaders['cnn']['test'], weights)

        if 'lstm' in loaders:
            lstm_model = TimeSeriesLSTM()
            weights = os.path.join("models_weights", "LSTM", "lstm_weights.pth")
            evaluate_test_set('lstm', lstm_model, loaders['lstm']['test'], weights)
            
    except Exception as e:
        print(f"\n❌ Gặp lỗi trong quá trình đánh giá: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        input("\nNhấn phím Enter để đóng cửa sổ đánh giá an toàn...")