import os
import re
import torch
import numpy as np
import pandas as pd
import cv2
import joblib
import json
import time
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from models import TabularANN, ImageCNN, TimeSeriesLSTM

app = FastAPI(title="Hệ thống Trợ lý Y tế Định tuyến Động Sâu")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------------------
# 1. KHỞI TẠO MÔ HÌNH VÀ QWEN VỚI CHẾ ĐỘ OFFLOAD
# ----------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Chatbot Backend đang khởi động trên thiết bị: {device} ---")

ann_net = TabularANN()
cnn_net = ImageCNN()
lstm_net = TimeSeriesLSTM()

ANN_PATH = os.path.join("models_weights", "ANN", "ann_weights.pth")
CNN_PATH = os.path.join("models_weights", "CNN", "cnn_weights.pth")
LSTM_PATH = os.path.join("models_weights", "LSTM", "lstm_weights.pth")

if os.path.exists(ANN_PATH): ann_net.load_state_dict(torch.load(ANN_PATH, map_location="cpu"))
if os.path.exists(CNN_PATH): cnn_net.load_state_dict(torch.load(CNN_PATH, map_location="cpu"))
if os.path.exists(LSTM_PATH): lstm_net.load_state_dict(torch.load(LSTM_PATH, map_location="cpu"))

ann_net.to("cpu").eval()
cnn_net.to("cpu").eval()
lstm_net.to("cpu").eval()
print("🛌 Đã chuyển 3 mạng y tế (ANN, CNN, LSTM) vào trạng thái ngủ đông trên CPU.")

print("⏳ Đang nạp Qwen Router lên GPU...")
torch.cuda.empty_cache() 
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    llm_int8_enable_fp32_cpu_offload=True 
)

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
qwen_tokenizer = AutoTokenizer.from_pretrained(model_id)
qwen_model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    quantization_config=quantization_config, 
    device_map={"": 0} 
)
print("✅ Nạp thành công Qwen Router!")

try:
    ann_scaler = joblib.load(os.path.join("models_weights", "ANN", "ann_scaler.pkl"))
    lstm_scaler = joblib.load(os.path.join("models_weights", "LSTM", "lstm_scaler.pkl"))
    print("⚖️ -> Đã nạp thành công bộ chuẩn hóa (StandardScaler)")
except Exception as e:
    print(f"⚠️ Thiếu file scaler: {e}")
    ann_scaler, lstm_scaler = None, None

# ----------------------------------------------------
# 2. KHỐI TIỀN XỬ LÝ VÀ BÓC TÁCH DỮ LIỆU
# ----------------------------------------------------
def process_chat_image(file_bytes):
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img = cv2.resize(img, (224, 224))
    img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    img_tensor = (img_tensor / 255.0 - 0.485) / 0.229
    return img_tensor

EEG_REGEX = r'X\d+\.V[\d\.]+(?:,\s*-?\d+(?:\.\d+)?)*'

def extract_metrics_from_text(text: str):
    text_clean = re.sub(EEG_REGEX, ' ', text, flags=re.IGNORECASE)
    numbers = [float(s) for s in re.findall(r'-?\d+\.?\d*', text_clean)]
    
    tabular_list = []
    
    # 1. TRƯỜNG HỢP CƠ BẢN: Bác sĩ nhập sẵn mảng 13 số
    if len(numbers) >= 13:
        tabular_list = numbers[:13] 
        
    # 2. TRƯỜNG HỢP NÂNG CẤP: Ép Qwen xuất JSON chuẩn (Chống nhiễu số thứ tự)
    elif len(text) > 20 and any(kw in text.lower() for kw in ['huyết áp', 'tuổi', 'cholesterol', 'nhịp tim', 'đau ngực']):
        print("🧠 Qwen đang phân tích bệnh án lâm sàng thành đối tượng JSON...")
        
        system_prompt = """Bạn là trợ lý trích xuất dữ liệu y khoa. Đọc bệnh án và xuất ra DUY NHẤT một đối tượng JSON (Không giải thích, không dùng danh sách liệt kê).
Định dạng JSON bắt buộc:
{"age": <Tuổi>, "sex": <Nam=1, Nữ=0>, "cp": <Đau ngực: Không=0, Nhẹ=1, Vừa=2, Nặng=3>, "trestbps": <Huyết áp nghỉ>, "chol": <Cholesterol>, "fbs": <Đường huyết cao: Có=1, Không=0>, "restecg": <Điện tâm đồ nghỉ: Bất thường=1, Bình thường=0>, "thalach": <Nhịp tim tối đa>, "exang": <Đau khi vận động: Có=1, Không=0>, "oldpeak": <ST chênh>, "slope": <Độ dốc ST: mặc định=1>, "ca": <Số mạch tắc: mặc định=0>, "thal": <Thalassemia: Bất thường=3, Bình thường=2>}"""

        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Bệnh án: {text}"}]
        text_prompt = qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = qwen_tokenizer([text_prompt], return_tensors="pt").to(device)
        
        # Cho phép sinh nhiều token hơn (150) để đủ chỗ chứa chuỗi JSON
        generated_ids = qwen_model.generate(**model_inputs, max_new_tokens=150, temperature=0.01)
        response = qwen_tokenizer.batch_decode([out[len(inp):] for inp, out in zip(model_inputs.input_ids, generated_ids)], skip_special_tokens=True)[0].strip()
        
        try:
            # 🌟 Cắt chính xác phần tử JSON ra khỏi câu trả lời (bỏ qua mọi chữ thừa nếu có)
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                data_dict = json.loads(json_str)
                
                # Gọi đích danh tên key để nhặt số ra, không bao giờ sợ lộn xộn nữa!
                keys = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
                
                # Lấy giá trị ra, nếu AI quên sinh key nào thì mặc định lấy 0.0
                extracted_nums = [float(data_dict.get(k, 0.0)) for k in keys]
                tabular_list = extracted_nums
                print(f"✅ Qwen trích xuất JSON thành công: {tabular_list}")
            else:
                print(f"⚠️ Qwen không xuất ra JSON hợp lệ: {response}")
        except Exception as e:
            print(f"⚠️ Lỗi Parse JSON: {e} | Raw Qwen: {response}")
            
    # 3. KÍCH HOẠT MẠNG ANN (Trả về kèm mảng thô để hiển thị Web)
    if len(tabular_list) == 13:
        raw_metrics = list(tabular_list)
        X_arr = np.array([tabular_list])
        if ann_scaler is not None: X_arr = ann_scaler.transform(X_arr)
        return torch.tensor(X_arr, dtype=torch.float32).to(device), raw_metrics
        
    return None, None

def extract_eeg_from_text(text: str):
    match = re.search(EEG_REGEX, text, flags=re.IGNORECASE)
    if match:
        eeg_raw = match.group(0)
        clean_text = re.sub(r'X\d+\.V\d+(\.\d+)?', '', eeg_raw, flags=re.IGNORECASE)
        numbers = [float(s) for s in re.findall(r'-?\d+\.?\d*', clean_text)]
        if len(numbers) >= 10: 
            target_length = lstm_scaler.n_features_in_ if lstm_scaler is not None else 178
            eeg_list = numbers[:target_length] if len(numbers) >= target_length else numbers + [0.0] * (target_length - len(numbers))
            X_arr = np.array([eeg_list])
            if lstm_scaler is not None: X_arr = lstm_scaler.transform(X_arr)
            return torch.tensor(X_arr, dtype=torch.float32).unsqueeze(-1).to(device)
    return None

def clean_raw_data_for_qwen(text: str):
    text = re.sub(EEG_REGEX, '', text, flags=re.IGNORECASE)
    text = re.sub(r'(-?\d+\.?\d*(\s*,\s*)){5,}-?\d+\.?\d*', '', text)
    text = re.sub(r'^\s*\.\s*', '', text) 
    return text.strip()

# ----------------------------------------------------
# 3. KHỐI LUỒNG TÁC VỤ AI (AGENTIC WORKFLOW)
# ----------------------------------------------------
def run_model_lazy(model, input_tensor):
    model.to(device)
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        output = model(input_tensor)
    model.to("cpu") 
    torch.cuda.empty_cache()
    return output

def ask_qwen_router(clean_message: str, has_image: bool):
    if not clean_message and not has_image: return ["CHAT"]
    img_note = "Có ảnh." if has_image else "Không ảnh."
    system_prompt = f"Bạn là hệ thống định tuyến y tế. Chỉ trả về MỘT TỪ DUY NHẤT: 'CNN' nếu user hỏi về hình ảnh ({img_note}), hoặc 'CHAT' nếu chỉ là câu hỏi/chào hỏi."
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": clean_message if clean_message else "Tôi vừa gửi dữ liệu."}]
    text = qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = qwen_tokenizer([text], return_tensors="pt").to(device)
    generated_ids = qwen_model.generate(**model_inputs, max_new_tokens=10, temperature=0.1)
    response = qwen_tokenizer.batch_decode([out[len(inp):] for inp, out in zip(model_inputs.input_ids, generated_ids)], skip_special_tokens=True)[0].strip().upper()
    routes = []
    if "CNN" in response: routes.append("CNN")
    if "CHAT" in response: routes.append("CHAT")
    return routes

def ask_qwen_explainer(clean_message: str, medical_results: dict):
    # Python phân loại bệnh
    nguy_hiem = []
    an_toan = []
    
    for k, v in medical_results.items():
        if "NGUY HIỂM" in v.upper():
            nguy_hiem.append(f"Cơ quan {k}: {v}")
        else:
            an_toan.append(f"Cơ quan {k}: {v}")
            
    # Tóm tắt dữ liệu cho AI dễ đọc
    scan_report = ""
    if nguy_hiem:
        scan_report += f"[CÁC CHỈ SỐ NGUY HIỂM]:\n" + "\n".join([f"- {x}" for x in nguy_hiem]) + "\n\n"
    if an_toan:
        scan_report += f"[CÁC CHỈ SỐ KHỎE MẠNH]:\n" + "\n".join([f"- {x}" for x in an_toan])

    # Prompt ép buộc viết thành 1 ĐOẠN VĂN duy nhất, cấm liệt kê, cấm xin lỗi
    system_prompt = """Bạn là Bác sĩ AI tận tâm. Dựa vào [CÁC CHỈ SỐ NGUY HIỂM] và [CÁC CHỈ SỐ KHỎE MẠNH] bên dưới, hãy viết MỘT ĐOẠN VĂN TƯ VẤN NGẮN GỌN.
QUY TẮC BẮT BUỘC:
1. TRẢ LỜI BẰNG 1 ĐOẠN VĂN TỰ NHIÊN. Tuyệt đối không dùng gạch đầu dòng, không đánh số 1, 2, 3.
2. Không lặp lại từ ngữ. Không xin lỗi bệnh nhân.
3. Nếu có chỉ số NGUY HIỂM (ví dụ Viêm phổi): Khuyên bệnh nhân bình tĩnh và đi khám bác sĩ chuyên khoa ngay lập tức.
4. Nếu chỉ có chỉ số KHỎE MẠNH: Chúc mừng và khuyên duy trì lối sống tốt.
5. Không nhắc lại các cụm từ "Chỉ số nguy hiểm" hay "Chỉ số khỏe mạnh" trong câu trả lời."""

    user_prompt = f"[Lời nhắn]: '{clean_message if clean_message else 'Tôi cần tư vấn kết quả'}'\n\n{scan_report}\n\nHãy viết đoạn văn tư vấn:"
    
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    text = qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = qwen_tokenizer([text], return_tensors="pt").to(device)
    
    # 🌟 VŨ KHÍ MỚI: Thêm repetition_penalty=1.2 để trị dứt điểm bệnh lặp từ (looping)
    generated_ids = qwen_model.generate(
        **model_inputs, 
        max_new_tokens=150, 
        temperature=0.3, 
        repetition_penalty=1.2 # <--- ĐIỂM CHỐT HẠ LÀ ĐÂY
    )
    return qwen_tokenizer.batch_decode([out[len(inp):] for inp, out in zip(model_inputs.input_ids, generated_ids)], skip_special_tokens=True)[0].strip()
# ----------------------------------------------------
# 4. API CHÍNH: LUỒNG ĐIỀU PHỐI (ORCHESTRATOR)
# ----------------------------------------------------
@app.post("/api/chat")
async def medical_chatbot(message: str = Form(""), file: UploadFile = File(None)):
    try:
        has_image = bool(file and file.content_type.startswith("image/"))
        
        clean_msg = clean_raw_data_for_qwen(message)
        eeg_tensor = extract_eeg_from_text(message)
        
        # Nhận cả Tensor và Mảng số thô đã được xử lý/bù trích xuất
        tabular_tensor, ann_raw_metrics = extract_metrics_from_text(message)
        
        routes = ask_qwen_router(clean_msg, has_image)
        if has_image and "CNN" not in routes: routes.append("CNN")
        if eeg_tensor is not None and "LSTM" not in routes: routes.append("LSTM")
        if tabular_tensor is not None and "ANN" not in routes: routes.append("ANN")
        if not routes: routes.append("CHAT")
            
        medical_results_for_qwen = {}
        ai_response = "🩺 **[HỆ THỐNG PHÂN TÍCH ĐA PHƯƠNG THỨC] KẾT QUẢ CHI TIẾT:**\n\n"
        activated_networks = []
        
        # --- 1. MẠNG CNN ---
        if "CNN" in routes and has_image:
            file_bytes = await file.read()
            img_tensor = process_chat_image(file_bytes)
            if img_tensor is not None:
                prob = torch.softmax(run_model_lazy(cnn_net, img_tensor), dim=1)[0][1].item() * 100
                ai_response += f"🔸 **Mạng CNN (X-Quang):** Nguy cơ Viêm phổi: **{prob:.2f}%**\n"
                
                status = "AN TOÀN" if prob < 50 else "NGUY HIỂM"
                medical_results_for_qwen["Phổi"] = f"Nguy cơ viêm phổi {prob:.1f}% -> Trạng thái: {status}"
                activated_networks.append("CNN")
                
        # --- 2. MẠNG LSTM ---
        if "LSTM" in routes and eeg_tensor is not None:
            outputs = torch.softmax(run_model_lazy(lstm_net, eeg_tensor), dim=1)
            pred_class = torch.argmax(outputs, dim=1).item()
            classes_map = {0: "Động kinh (C1)", 1: "Khối U (C2)", 2: "Khỏe mạnh (C3)", 3: "Nhắm mắt tĩnh (C4)", 4: "Mở mắt tĩnh (C5)"}
            
            ai_response += f"🔸 **Mạng LSTM (EEG):** Trạng thái não bộ: **{classes_map.get(pred_class, 'Không rõ')}**\n"
            ai_response += "   *Bảng phân bổ xác suất chi tiết:*\n"
            for class_idx, class_label in classes_map.items():
                raw_prob = outputs[0][class_idx].item() * 100
                prefix = "   🔥 " if class_idx == pred_class else "   • "
                ai_response += f"{prefix}{class_label}: **{raw_prob:.2f}%**\n"
                
            status = "AN TOÀN" if pred_class in [2, 3, 4] else "NGUY HIỂM"
            medical_results_for_qwen["Sóng Não"] = f"{classes_map.get(pred_class)} -> Trạng thái: {status}"
            activated_networks.append("LSTM")
                
        # --- 3. MẠNG ANN (Đã thêm phần xuất cấu trúc 13 tham số theo yêu cầu) ---
        if "ANN" in routes and tabular_tensor is not None:
            prob = torch.softmax(run_model_lazy(ann_net, tabular_tensor), dim=1)[0][1].item() * 100
            ai_response += f"🔸 **Mạng ANN (Tim mạch):** Nguy cơ rủi ro tim mạch: **{prob:.2f}%**\n"
            
            # Khởi tạo nhãn để mapping lên Web
            if ann_raw_metrics:
                labels = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
                # Định dạng chuỗi ghép nối dạng key=value cách nhau bằng dấu phẩy
                formatted_metrics = ", ".join([f"{lbl}={val}" for lbl, val in zip(labels, ann_raw_metrics)])
                ai_response += f"   *Mảng dữ liệu trích xuất đầu vào (ANN Input):*\n"
                ai_response += f"   ➔ `{formatted_metrics}`\n"
            
            status = "AN TOÀN" if prob < 50 else "NGUY HIỂM"
            medical_results_for_qwen["Tim mạch"] = f"Nguy cơ bệnh tim mạch {prob:.1f}% -> Trạng thái: {status}"
            activated_networks.append("ANN")

        ai_response += "\n---\n"

        if not activated_networks:
            ai_response = "Chào bạn, tôi là hệ thống Trợ lý Y tế Định Tuyến Động Sâu. Hãy cung cấp số liệu, ảnh x-quang hoặc chuỗi điện não để tôi quét nhé."
        else:
            ai_response += "👨‍⚕️ **[BÁC SĨ AI TƯ VẤN LÂM SÀNG]:**\n"
            doctor_report = ask_qwen_explainer(clean_msg, medical_results_for_qwen)
            ai_response += doctor_report

        ai_response += f"\n\n🔄 *[Các trạm đã kích hoạt: {', '.join(activated_networks) if activated_networks else 'Giao tiếp'}]*"
        return {"reply": ai_response, "routing_decision": activated_networks}
        
    except Exception as e:
        return {"reply": f"⚠️ Lỗi hệ thống: {str(e)}", "routing_decision": []}

@app.get("/api/logs/{model_name}")
def get_training_logs(model_name: str):
    folder_name = model_name.upper()
    log_file = os.path.join("models_weights", folder_name, "log", f"training_logs_{model_name.lower()}.xlsx")
    if not os.path.exists(log_file): return {"status": "error", "message": "No data"}
    df = pd.read_excel(log_file)
    return {"status": "success", "model": folder_name, "epochs": df["Epoch"].tolist(), "train_loss": df["Train_Loss"].tolist(), "train_acc": df["Train_Accuracy"].tolist(), "val_loss": df["Val_Loss"].tolist(), "val_acc": df["Val_Accuracy"].tolist()}

@app.get("/api/matrix/{model_name}")
def get_confusion_matrix(model_name: str):
    folder_name = model_name.upper()
    json_file = os.path.join("models_weights", folder_name, "log", "confusion_matrix.json")
    if not os.path.exists(json_file): return {"status": "error"}
    with open(json_file, 'r', encoding='utf-8') as f: return {"status": "success", "data": json.load(f)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000)