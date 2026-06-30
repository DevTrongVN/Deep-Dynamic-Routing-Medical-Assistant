import os
import shutil
import pandas as pd
from dataset import get_medical_loaders

def export_frontend_test_data():
    print("🔍 Đang trích xuất TOÀN BỘ dữ liệu TEST khách quan cho Frontend...")

    # ==========================================================
    # Tạo thư mục export chính
    # ==========================================================
    base_export_dir = "Frontend_Test_Data"
    os.makedirs(base_export_dir, exist_ok=True)

    # ==========================================================
    # Load datasets
    # ==========================================================
    loaders = get_medical_loaders("datasets", batch_size=1)

    # ==========================================================
    # 1. EXPORT CNN TEST IMAGES
    # ==========================================================
    if 'cnn' in loaders:
        print("\n📸 Đang export toàn bộ ảnh X-Quang TEST...")

        cnn_out = os.path.join(base_export_dir, "CNN_Images")

        # Tạo 2 folder riêng
        normal_dir = os.path.join(cnn_out, "NORMAL")
        pneumonia_dir = os.path.join(cnn_out, "PNEUMONIA")

        os.makedirs(normal_dir, exist_ok=True)
        os.makedirs(pneumonia_dir, exist_ok=True)

        test_subset = loaders['cnn']['test'].dataset
        original_dataset = test_subset.dataset
        test_indices = test_subset.indices

        class_names = ['NORMAL', 'PNEUMONIA']

        # ======================================================
        # Tự dò biến đường dẫn ảnh
        # ======================================================
        paths = None

        if hasattr(original_dataset, 'samples'):
            paths = [x[0] for x in original_dataset.samples]

        elif hasattr(original_dataset, 'image_paths'):
            paths = original_dataset.image_paths

        elif hasattr(original_dataset, 'filepaths'):
            paths = original_dataset.filepaths

        elif hasattr(original_dataset, 'paths'):
            paths = original_dataset.paths

        elif hasattr(original_dataset, 'data'):
            paths = original_dataset.data

        if paths is None:
            print("❌ Không tìm thấy biến đường dẫn ảnh!")
            return

        # ======================================================
        # LẤY TOÀN BỘ TEST
        # ======================================================
        selected_indices = test_indices

        copied_count = 0

        for idx in selected_indices:

            img_path = paths[idx]

            # ==================================================
            # Tự dò label
            # ==================================================
            if hasattr(original_dataset, 'samples'):
                label_idx = original_dataset.samples[idx][1]

            elif hasattr(original_dataset, 'labels'):
                label_idx = original_dataset.labels[idx]

            elif hasattr(original_dataset, 'targets'):
                label_idx = original_dataset.targets[idx]

            else:
                label_idx = 1

            class_name = class_names[int(label_idx)]
            img_name = os.path.basename(img_path)

            new_name = f"TEST_{class_name}_{img_name}"

            # ==================================================
            # Copy vào đúng folder
            # ==================================================
            if class_name == "NORMAL":
                save_path = os.path.join(normal_dir, new_name)
            else:
                save_path = os.path.join(pneumonia_dir, new_name)

            shutil.copy(img_path, save_path)

            copied_count += 1

        print(f"✅ Đã copy toàn bộ {copied_count} ảnh TEST thành công!")

    # ==========================================================
    # 2. EXPORT ANN TEST CSV
    # ==========================================================
    if 'ann' in loaders:

        print("\n📊 Đang export toàn bộ dữ liệu Tim mạch TEST...")

        ann_out = os.path.join(base_export_dir, "ANN_Heart_Test.csv")

        df_ann = pd.read_csv(
            os.path.join("datasets", "tabular", "heart.csv")
        )

        test_subset = loaders['ann']['test'].dataset
        test_indices = test_subset.indices

        # ======================================================
        # Lấy toàn bộ test
        # ======================================================
        df_test_ann = df_ann.iloc[test_indices]

        df_test_ann.to_csv(ann_out, index=False)

        print(f"✅ Đã lưu {len(df_test_ann)} dòng TEST vào: {ann_out}")

    # ==========================================================
    # 3. EXPORT LSTM TEST CSV
    # ==========================================================
    if 'lstm' in loaders:

        print("\n🧠 Đang export toàn bộ chuỗi EEG TEST...")

        lstm_out = os.path.join(base_export_dir, "LSTM_EEG_Test.csv")

        df_lstm = pd.read_csv(
            os.path.join("datasets", "timeseries", "eeg_data.csv")
        )

        test_subset = loaders['lstm']['test'].dataset
        test_indices = test_subset.indices

        # ======================================================
        # Lấy toàn bộ test
        # ======================================================
        df_test_lstm = df_lstm.iloc[test_indices]

        df_test_lstm.to_csv(lstm_out, index=False)

        print(f"✅ Đã lưu {len(df_test_lstm)} chuỗi TEST vào: {lstm_out}")


if __name__ == '__main__':

    try:
        export_frontend_test_data()

        print("\n🎉 HOÀN TẤT!")
        print("👉 Mở thư mục 'Frontend_Test_Data' để lấy dữ liệu test.")

    except Exception as e:
        print(f"❌ Lỗi: {e}")