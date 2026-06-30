import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt  # Thư viện vẽ đồ họa
import os
import joblib
import time
from tqdm import tqdm

# Nhúng dữ liệu và các khối mạng từ 2 file
from dataset import get_medical_loaders
from models import TabularANN, ImageCNN, TimeSeriesLSTM

# Tự cấu hình Card đồ họa tăng tốc nếu máy tính hỗ trợ
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Đang cấu hình phần cứng: {device} ---")

def train_single_model(model_name, model, dataloader_dict, criterion, optimizer, num_epochs):
    model.to(device)
    print(f"\n-> Thiết bị đang trực tiếp xử lý tính toán: {device}")
    
    train_loader = dataloader_dict['train']
    val_loader = dataloader_dict['val']
    
    # Thiết lập cơ chế tự nhận diện và sinh thư mục lưu trữ
    folder_name = model_name.upper()
    model_base_dir = os.path.join("models_weights", folder_name)
    log_dir = os.path.join(model_base_dir, "log")
    save_path = os.path.join(model_base_dir, f"{model_name}_weights.pth")
    
    # Tự động dựng hệ thống cây thư mục nếu chưa có
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    log_file = os.path.join(log_dir, f"training_logs_{model_name}.xlsx")
    if os.path.exists(log_file):
        os.remove(log_file)
        
    print(f"\n🚀 Khởi động tiến trình học tập cho mạng: [ {folder_name} ]")
    
    history_logs = []
    
    # =========================================================================
    # KHỞI TẠO CÁC "CALLBACKS" CHỐNG OVERFITTING THEO CHUẨN PYTORCH
    # =========================================================================
    
    # 1. ReduceLROnPlateau: Nếu val_loss không giảm sau 2 epoch (patience=2), 
    # nhân Learning Rate với 0.3 (factor) để AI học chậm lại và soi kỹ hơn, min LR là 1e-6.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.3, patience=2, min_lr=1e-6)
    
    # 2. EarlyStopping & ModelCheckpoint Tracking:
    best_val_loss = float('inf') # Khởi tạo mức Loss tốt nhất là vô cực
    early_stop_patience = 5      # Sức chịu đựng: 5 epoch liên tiếp không cải thiện thì dừng
    epochs_no_improve = 0        # Bộ đếm số epoch không cải thiện

    # =========================================================================
    
    for epoch in range(1, num_epochs + 1):
        # ---- GIAI ĐOẠN HUẤN LUYỆN (TRAIN) ----
        model.train() # Bật chế độ Train (Kích hoạt Dropout và BatchNorm)
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        start_time = time.time()
        train_bar = tqdm(train_loader, desc=f"🎬 {folder_name} - Epoch [{epoch}/{num_epochs}] Train")
        
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            if model_name == 'ann': 
                inputs = inputs.float()
            
            optimizer.zero_grad() # Xóa rác gradient của bước trước
            outputs = model(inputs) # Lan truyền tiến (Forward)
            loss = criterion(outputs, labels) # Tính sai số
            loss.backward() # Lan truyền ngược (Backward)
            optimizer.step() # Cập nhật trọng số
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
            current_loss = running_loss / (train_bar.n + 1)
            train_bar.set_postfix(Loss=f"{current_loss:.4f}")
            
        train_acc = 100 * correct_train / total_train
        train_loss = running_loss / len(train_loader)
        
        # ---- GIAI ĐOẠN KIỂM ĐỊNH (VALIDATION) ----
        model.eval() # Bật chế độ Eval (Khóa cập nhật trọng số, tắt Dropout)
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        val_bar = tqdm(val_loader, desc=f"🔍 {folder_name} - Epoch [{epoch}/{num_epochs}] Val")
        
        with torch.no_grad(): # Tắt theo dõi gradient để tiết kiệm RAM
            for inputs, labels in val_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                if model_name == 'ann': 
                    inputs = inputs.float()
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
                current_val_loss = val_loss / (val_bar.n + 1)
                val_bar.set_postfix(Loss=f"{current_val_loss:.4f}")
                
        val_acc = 100 * correct_val / total_val
        val_loss = val_loss / len(val_loader)
        epoch_time = time.time() - start_time
        
        print(f"📌 KẾT QUẢ EPOCH {epoch}: Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}% | Thời gian: {epoch_time:.1f}s")
        
        # =========================================================================
        # KÍCH HOẠT LOGIC KIỂM TRA ĐIỀU KIỆN CALLBACKS
        # =========================================================================
        
        # 1. Gọi ReduceLROnPlateau đánh giá Val Loss để quyết định có giảm LR không
        scheduler.step(val_loss)
        
        # 2. Logic của ModelCheckpoint (Lưu mô hình tốt nhất)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path) # Chỉ lưu nếu nó xịn hơn cái cũ
            epochs_no_improve = 0 # Reset bộ đếm sự lười biếng về 0
            print(f"   🌟 Val loss giảm kỷ lục! Đã lưu đè trọng số (Best weights) vào ổ cứng.")
        else:
            epochs_no_improve += 1
            print(f"   ⚠️ Val loss không giảm. Cảnh báo Early stopping: {epochs_no_improve}/{early_stop_patience}")
            
        # Ghi log chuẩn bị vẽ biểu đồ
        history_logs.append({
            "Model": folder_name,
            "Epoch": epoch,
            "Train_Loss": round(train_loss, 4),
            "Train_Accuracy": round(train_acc / 100.0, 4),
            "Val_Loss": round(val_loss, 4),
            "Val_Accuracy": round(val_acc / 100.0, 4)
        })

        # 3. Logic của EarlyStopping (Cắt đứt khóa huấn luyện)
        if epochs_no_improve >= early_stop_patience:
            print(f"🛑 [EARLY STOPPING KÍCH HOẠT] Đã 5 Epoch liên tiếp AI không tiến bộ. Dừng sớm để chống học vẹt (Overfitting)!")
            break # Ngắt vòng lặp FOR epoch, chuyển sang vẽ biểu đồ luôn
            
    # =========================================================================

    # Sau khi kết thúc (dù chạy hết Epoch hay bị Dừng sớm), nạp lại bộ trọng số TỐT NHẤT 
    # vừa lưu trên ổ đĩa vào biến `model` thay vì dùng cái mô hình ở Epoch bị Overfit cuối cùng
    model.load_state_dict(torch.load(save_path))
    print(f"✅ Hoàn thành chu kỳ! Đã nạp lại bộ trọng số xịn nhất của {folder_name}.")

    df_logs = pd.DataFrame(history_logs)
    df_logs.to_excel(log_file, index=False, sheet_name="Training_Logs")
    print(f"📊 Báo cáo Excel cất tại: {log_file}")

    # =====================================================================
    # VẼ BIỂU ĐỒ (Dùng đúng số lượng Epoch thực tế đã chạy, kể cả khi bị cắt sớm)
    # =====================================================================
    epochs_list = df_logs['Epoch'].tolist()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(epochs_list, df_logs['Train_Loss'].tolist(), label='Training Loss')
    ax1.plot(epochs_list, df_logs['Val_Loss'].tolist(), label='Validation Loss', marker='o')
    ax1.set_title(f'{folder_name} Loss (Có tích hợp Early Stopping)')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(epochs_list, df_logs['Train_Accuracy'].tolist(), label='Training Accuracy')
    ax2.plot(epochs_list, df_logs['Val_Accuracy'].tolist(), label='Validation Accuracy', marker='o')
    ax2.set_title(f'{folder_name} Accuracy (Đã lưu ModelCheckpoint)')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    chart_path = os.path.join(log_dir, f"chart_{model_name.lower()}.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    
    print(f"📈 Đã vẽ và lưu đồ thị thực tế tại: {chart_path}\n" + "-"*60)

if __name__ == '__main__':
    try:
        BASE_DIR = "datasets" 
        loaders = get_medical_loaders(BASE_DIR, batch_size=32)
        
        # 1. MẠNG ANN (Tabular) - Cho chạy Max 25 Epochs
        #if 'ann' in loaders:
        #    ann_model = TabularANN()
        #    criterion = nn.CrossEntropyLoss()
        #    optimizer = optim.Adam(ann_model.parameters(), lr=0.001)
        #    train_single_model('ann', ann_model, loaders['ann'], criterion, optimizer, num_epochs=100)
            
        # 2. MẠNG CNN (Hình ảnh) - Mở khóa chạy lại với 20 Epochs
        #if 'cnn' in loaders:
        #    cnn_model = ImageCNN()
        #    criterion = nn.CrossEntropyLoss()
        #    # Giảm Learning Rate thô từ đầu (0.0001 -> 0.00005) vì mô hình ảnh khá nhảy cảm
        #    optimizer = optim.Adam(cnn_model.parameters(), lr=0.00005)
        #    train_single_model('cnn', cnn_model, loaders['cnn'], criterion, optimizer, num_epochs=50)

        # 3. MẠNG LSTM (Sóng Não) - Cho max 120 Epochs, nó sẽ tự ngắt khi cần
        if 'lstm' in loaders:
            lstm_model = TimeSeriesLSTM()
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(lstm_model.parameters(), lr=0.0005)
            train_single_model('lstm', lstm_model, loaders['lstm'], criterion, optimizer, num_epochs=120)
            
    except Exception as e:
        print("\n❌ HỆ THỐNG GẶP LỖI (BUG) KHI CHẠY:")
        import traceback
        traceback.print_exc()
        
    finally:
        print("\n---------------------------------------------")
        input("Nhấn phím Enter để đóng cửa sổ này an toàn...")