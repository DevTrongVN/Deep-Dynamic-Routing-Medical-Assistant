import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import time

# 1. Cấu hình nén 4-bit cho RTX 3050 4GB
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Sử dụng bản 1.5B (Đủ thông minh, cực nhẹ)
model_id = "Qwen/Qwen2.5-1.5B-Instruct"

print("⏳ Đang nạp Qwen lên GPU... (Sẽ tốn vài phút tải về nếu là lần đầu)")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)
print("✅ Nạp thành công! Sẵn sàng định tuyến.")

# 2. Hàm test giả lập luồng Lazy Loading
def test_routing(user_input):
    print(f"\nUser: {user_input}")
    
    # Prompt yêu cầu Qwen trả về một mảng JSON các mạng cần gọi
    system_prompt = """Bạn là bộ não định tuyến cho một hệ thống y tế đa phương thức. 
Nhiệm vụ: Đọc yêu cầu của người dùng và trả về MỘT MẢNG JSON chứa tên các mô hình AI cần kích hoạt.
- "ANN": Nếu dữ liệu có chứa chuỗi chỉ số tim mạch/huyết áp (mảng số ngắn).
- "LSTM": Nếu dữ liệu chứa chuỗi sóng não EEG (mã X...V... hoặc chuỗi số rất dài).
- "CNN": Nếu người dùng yêu cầu phân tích hình ảnh, X-quang.
- "CHAT": Nếu chỉ là chào hỏi bình thường.
Chỉ trả về đúng chuỗi JSON, tuyệt đối không giải thích.
Ví dụ: {"routes": ["CNN", "ANN"]}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    start_time = time.time()
    
    # Ép AI sinh text
    generated_ids = model.generate(
        **model_inputs, 
        max_new_tokens=30, # JSON ngắn nên không cần sinh nhiều token
        temperature=0.1    # Nhiệt độ thấp = Độ chính xác cao, ít ảo giác
    )
    
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(f"🧠 Kết quả Router: {response.strip()} | ⏱️ {time.time() - start_time:.2f}s")

# 3. Chạy thử nghiệm các Case khó
if __name__ == "__main__":
    test_routing("Chào bác sĩ, nhờ bác sĩ xem giúp ảnh x-quang này và các chỉ số đo tim mạch: 55, 1, 0, 140, 211, 0, 1, 168")
    test_routing("Phân tích khẩn cấp chuỗi điện não đồ sau: X102.V1 45.2 32.1 -12.5 10.4 55.6")
    test_routing("Chào hệ thống, hôm nay bạn khỏe không?")