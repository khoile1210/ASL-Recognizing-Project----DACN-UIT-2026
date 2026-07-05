import os
import json
import time
import subprocess

# Cấu hình đường dẫn hệ thống của bạn
VAL_JSON_PATH = "MS-ASL/MSASL_val.json"
TRAIN_JSON_PATH = "MS-ASL/MSASL_train.json"
TEST_JSON_PATH = "MS-ASL/MSASL_test.json"
OUTPUT_DIR = "gloss_video"
COOKIES_PATH = "/home/ubuntu/Server/cookies.txt"
DENO_PATH = "/home/ubuntu/.deno/bin/deno"

#nohup python3 -u download_video.py > log_download_video.txt 2>&1 &
# Tạo thư mục lưu trữ nếu chưa tồn tại
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_dataset_by_gloss(json_path):
    """Đọc file json và nhóm các video theo từng gloss (clean_text)"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    gloss_dict = {}
    for entry in data:
        gloss_name = entry.get("clean_text")
        if not gloss_name:
            continue
        if gloss_name not in gloss_dict:
            gloss_dict[gloss_name] = []
        gloss_dict[gloss_name].append(entry)
    return gloss_dict

def download_video_optimized(url, start_time, end_time, output_path):
    """
    Sử dụng lệnh yt-dlp cấu hình mạnh của bạn kết hợp với:
    1. Giới hạn format <= 480p để giảm 70% dung lượng.
    2. Sử dụng --download-sections để ép FFmpeg nhảy mốc và chỉ tải đúng phân đoạn giây chỉ định.
    """
    # Ép định dạng video tối đa 480p để file siêu nhẹ và tải nhanh
    #format_spec = 'bestvideo+bestaudio/best'
    format_spec = 'bestvideo[height<=480]+bestaudio/best[height<=480]/best'
    # Cấu hình cú pháp cắt phân đoạn chuẩn của yt-dlp (Sử dụng dấu ngoặc nhọn kèm mốc thời gian)
    section_spec = f"*{start_time}-{end_time}"
    
    cmd = [
        'yt-dlp', 
        '--cookies', COOKIES_PATH, 
        '--no-check-certificate',
        '--js-runtimes', f'deno:{DENO_PATH}', 
        '--format', format_spec,
        '--remote-components', 'ejs:github',
        '--merge-output-format', 'mp4',
        '--external-downloader', 'ffmpeg',
        '--download-sections', section_spec,
        '--output', output_path, 
        url
    ]
    
    try:
        # Giữ nguyên khoảng nghỉ 2 giây bảo vệ hệ thống của bạn
        time.sleep(2) 
        # Thực thi lệnh và ẩn log rác màn hình
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    print(">>>> [1/2] Đang nạp và phân tích dữ liệu MSASL JSON...", flush=True)
    val_glosses = load_dataset_by_gloss(VAL_JSON_PATH)
    train_glosses = load_dataset_by_gloss(TRAIN_JSON_PATH)
    test_glosses = load_dataset_by_gloss(TEST_JSON_PATH)

    # Lấy danh sách tất cả các Gloss độc nhất từ cả 2 tập dữ liệu
    all_gloss_names = set(list(val_glosses.keys()) + list(train_glosses.keys()))
    print(f"Tổng số lượng từ khóa (Gloss) độc nhất tìm thấy: {len(all_gloss_names)}", flush=True)
    print("=" * 70, flush=True)
    print("KÍCH HOẠT TIẾN TRÌNH TẢI VIDEO TỐI ƯU BĂNG THÔNG + BYPASS...", flush=True)
    print("=" * 70)
    
    failed_glosses = []
    success_count = 0
    
    for i, gloss in enumerate(sorted(all_gloss_names), 1):
        output_filename = f"{gloss}.mp4"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        # Nếu video của gloss này đã được tải thành công trước đó, bỏ qua để tiết kiệm thời gian
        if os.path.exists(output_path):
            print(f"[{i}] Gloss '{gloss}': Đã tồn tại file lưu trữ. Bỏ qua.", flush=True)
            success_count += 1
            continue
            
        # Thu thập tất cả các lượt xuất hiện của gloss, ưu tiên VAL rồi đến TRAIN
        video_entries = val_glosses.get(gloss, []) + train_glosses.get(gloss, []) + test_glosses.get(gloss, [])
        
        download_success = False
        
        for entry in video_entries:
            url = entry.get("url")
            start_time = entry.get("start_time", 0.0)
            end_time = entry.get("end_time", 0.0)
            
            if end_time <= start_time:
                continue
                
            # Tiến hành chạy cấu hình cmd tối ưu
            if download_video_optimized(url, start_time, end_time, output_path):
                print(f"✅ [{i}] Tải THÀNH CÔNG Gloss: '{gloss}' | Nguồn: {url} ({start_time}s -> {end_time}s)", flush=True)
                download_success = True
                success_count += 1
                break # Đã đạt mục tiêu 1 video cho 1 gloss, dừng duyệt các link sau của từ này
                
        if not download_success:
            print(f"\n❌ [{i}] THẤT BẠI: Không thể tải bất kỳ video nào cho Gloss: '{gloss}'\n", flush=True)
            failed_glosses.append(gloss)

    # --- BÁO CÁO KẾT THÚC ---
    print("\n" + "=" * 70)
    print("   TIẾN TRÌNH HOÀN TẤT - BÁO CÁO THỐNG KÊ")
    print("=" * 70)
    print(f"🔹 Tổng số Gloss đã xử lý thành công: {success_count}/{len(all_gloss_names)}", flush=True)
    print(f"🔹 Tổng số Gloss không tìm thấy video hoạt động: {len(failed_glosses)}", flush=True)
    
    if failed_glosses:
        print("\n📝 DANH SÁCH CÁC GLOSS KHÔNG TẢI ĐƯỢC VIDEO ĐỂ BẠN THEO DÕI:", flush=True)
        for fg in failed_glosses:
            print(f"   - {fg}", flush=True)

if __name__ == "__main__":
    main()