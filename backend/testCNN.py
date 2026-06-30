import os
import torch
from torchvision import transforms
from PIL import Image
from tkinter import Tk, filedialog
from tqdm import tqdm

from models import ImageCNN

# =========================================================
# CẤU HÌNH THIẾT BỊ
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n🚀 Thiết bị đang sử dụng: {device}")

# =========================================================
# LOAD MODEL
# =========================================================
model = ImageCNN()

weights_path = os.path.join(
    "models_weights",
    "CNN",
    "cnn_weights.pth"
)

model.load_state_dict(
    torch.load(weights_path, map_location=device)
)

model.to(device)
model.eval()

print("✅ Đã nạp trọng số CNN thành công!")

# =========================================================
# TRANSFORM PHẢI GIỐNG HỆT KHI TRAIN
# =========================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485],
        std=[0.229]
    )
])

# =========================================================
# CHỌN NHIỀU ẢNH
# =========================================================
Tk().withdraw()

file_paths = filedialog.askopenfilenames(
    title="Chọn ảnh X-Quang",
    filetypes=[
        ("Image Files", "*.png *.jpg *.jpeg")
    ]
)

if not file_paths:
    print("❌ Không có ảnh nào được chọn.")
    exit()

# =========================================================
# THỐNG KÊ
# =========================================================
normal_count = 0
pneumonia_count = 0
error_count = 0

print("\n🧠 BẮT ĐẦU PHÂN TÍCH AI...\n")

# =========================================================
# XỬ LÝ TỪNG ẢNH
# =========================================================
for img_path in tqdm(file_paths):

    try:
        # =================================================
        # ĐỌC ẢNH PHẢI GIỐNG DATASET.PY
        # =================================================
        image = Image.open(img_path).convert('L')

        image = transform(image)

        image = image.unsqueeze(0).to(device)

        # =================================================
        # DỰ ĐOÁN
        # =================================================
        with torch.no_grad():
            outputs = model(image)

            probs = torch.softmax(outputs, dim=1)

            pred = torch.argmax(probs, dim=1).item()

            confidence = probs[0][pred].item() * 100

        # =================================================
        # LABEL
        # =================================================
        if pred == 0:
            label = "NORMAL"
            normal_count += 1
        else:
            label = "PNEUMONIA"
            pneumonia_count += 1

        # =================================================
        # IN KẾT QUẢ
        # =================================================
        print(f"\n📷 Ảnh: {os.path.basename(img_path)}")
        print(f"🩺 Kết quả: {label}")
        print(f"🎯 Độ tin cậy: {confidence:.2f}%")

    except Exception as e:
        error_count += 1

        print(f"\n❌ Lỗi ảnh: {img_path}")
        print(e)

# =========================================================
# TỔNG KẾT
# =========================================================
print("\n" + "="*70)
print("📊 TỔNG KẾT KẾT QUẢ AI")
print("="*70)

print(f"\n📸 Tổng ảnh xử lý: {len(file_paths)}")
print(f"✅ NORMAL: {normal_count}")
print(f"⚠️ PNEUMONIA: {pneumonia_count}")
print(f"❌ Lỗi: {error_count}")

print("\n" + "="*70)

input("\nNhấn Enter để thoát...")