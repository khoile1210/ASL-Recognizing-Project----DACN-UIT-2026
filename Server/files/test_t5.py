import os
import sys
import torch
from transformers import T5TokenizerFast, T5ForConditionalGeneration

# Định nghĩa đường dẫn tới mô hình đã được huấn luyện thành công
MODEL_DIR = "./asl_t5_model"

# Kiểm tra xem thư mục mô hình có tồn tại không trước khi nạp
if not os.path.exists(MODEL_DIR):
    print(f"❌ LỖI: Không tìm thấy thư mục mô hình tại '{MODEL_DIR}'.")
    print("Vui lòng đảm bảo bạn đã chạy file train_t5.py thành công trước.")
    sys.exit(1)

print(">>>> [1/2] Đang nạp mô hình T5-Small và Tokenizer từ đĩa...")
tokenizer = T5TokenizerFast.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR)

# Cấu hình thiết bị chạy (Ưu tiên GPU nếu có, nếu không tự động dùng CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()  # Chuyển mô hình sang chế độ Evaluation (đánh giá/kiểm thử)

print(f">>>> [2/2] Nạp mô hình thành công trên thiết bị: {device.type.upper()}")
print("=" * 60)
print("   HỆ THỐNG DỊCH NGÔN NGỮ KÝ HIỆU (GLOSS-TO-TEXT) SẴN SÀNG")
print("   Hướng dẫn: Nhập chuỗi Gloss của bạn và nhấn Enter.")
print("   Để THOÁT chương trình, hãy nhấn tổ hợp phím: Ctrl + C")
print("=" * 60)

try:
    while True:
        # 1. Nhận chuỗi nhập vào từ bàn phím
        gloss_input = input("\n📝 Nhập chuỗi Gloss: ").strip()
        
        # Nếu người dùng nhấn Enter mà không nhập gì, bỏ qua và tiếp tục vòng lặp
        if not gloss_input:
            print("⚠️ Bạn chưa nhập chuỗi nào. Hãy thử lại!")
            continue
        
        # 2. Tiền xử lý chuỗi giống hệt như lúc huấn luyện (huấn luyện dùng chữ thường)
        processed_input = "translate Gloss to English: " + gloss_input.lower()
        
        # 3. Mã hóa chuỗi đầu vào (Tokenization) và đẩy lên thiết bị tính toán (CPU/GPU)
        inputs = tokenizer(processed_input, return_tensors="pt", max_length=64, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 4. Ép mô hình sinh câu dịch (Generation) với các thuật toán tối ưu (Beam Search)
        with torch.no_grad(): # Tắt tính toán gradient để tăng tốc độ và tiết kiệm RAM
            outputs = model.generate(
                **inputs,
                max_length=64,       # Độ dài tối đa câu tiếng Anh đầu ra
                num_beams=4,         # Sử dụng Beam Search với kích thước bằng 4 để câu mượt hơn
                early_stopping=True  # Dừng sớm khi mô hình đã sinh xong dấu kết thúc câu
            )
        
        # 5. Giải mã mảng số (Token IDs) về lại chuỗi văn bản Tiếng Anh thông thường
        english_translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 6. In kết quả ra màn hình
        print(f"✨ Câu dịch AI : {english_translation}")
        print("-" * 50)

except KeyboardInterrupt:
    # Bắt sự kiện người dùng bấm Ctrl + C để thoát chương trình mượt mà
    print("\n\n👋 Đã nhận tín hiệu tắt chương trình (Ctrl + C). Hẹn gặp lại!")
    try:
        sys.exit(0)
    except SystemExit:
        os._exit(0)