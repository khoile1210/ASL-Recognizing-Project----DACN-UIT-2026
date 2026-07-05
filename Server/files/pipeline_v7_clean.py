import os
import warnings

# --- 1. TẮT LOG GÂY NHIỄU ---
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "loglevel;quiet" 
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'      # Tắt log TensorFlow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'     # Tắt thông báo oneDNN
os.environ['ABSL_LOGGING_VERBOSITY'] = '-1'   # Tắt log từ thư viện absl (MediaPipe dùng cái này)
os.environ['GLOG_minloglevel'] = '3'          # Tắt log từ Google Log (C++ backend)
import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
warnings.filterwarnings('ignore')

import json
import cv2
import numpy as np
import mediapipe as mp
import subprocess
import shutil
import pandas as pd
import time
import random
from concurrent.futures import ProcessPoolExecutor
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.signal import savgol_filter

# --- 2. CẤU HÌNH PIPELINE ---
GLOSS_FILE = 'gloss.json'
JSON_FILES = {'train': 'MS-ASL/MSASL_train.json', 'val': 'MS-ASL/MSASL_val.json', 'test': 'MS-ASL/MSASL_test.json'}
TEMP_VIDEO_DIR = 'temp_videos'
DATA_NPY_DIR = 'data_npy'
MODEL_PATH = 'models/' 
TARGET_FPS = 30
SEQUENCE_LENGTH = 30 
NUM_BASE_FEATURES = 227 # 225 Landmarks + 2 Confidence (Left/Right)
NUM_WORKERS = 1

# --- 3. CÁC HÀM XỬ LÝ HÌNH ẢNH ---

def enhance_image(frame):
    """
    CÔNG DỤNG: Tăng tương phản CLAHE để MediaPipe nhìn rõ khớp ngón tay.
    INPUT: frame (BGR image).
    OUTPUT: enhanced image.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

def get_hand_roi(frame, center_pt, size_factor=0.25):
    """
    CÔNG DỤNG: Cắt vùng ROI quanh một điểm cụ thể để soi chi tiết (Deep Zoom).
    INPUT: frame, center_pt (x, y normalized), size_factor (tỉ lệ so với ảnh).
    OUTPUT: roi_img, box (tọa độ pixel 4 góc).
    """
    h, w, _ = frame.shape
    cx, cy = int(center_pt[0] * w), int(center_pt[1] * h)
    side = int(max(h, w) * size_factor)
    x0, y0 = max(0, cx - side//2), max(0, cy - side//2)
    x1, y1 = min(w, cx + side//2), min(h, cy + side//2)
    return frame[y0:y1, x0:x1], (x0, y0, x1, y1)

def sharpen_roi(img):
    """
    CÔNG DỤNG: Làm sắc nét vùng ROI để tách biệt các ngón tay khi bị foreshortening.
    """
    gaussian_1 = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.5, gaussian_1, -0.5, 0)

def map_back_to_original(hand_landmarks, roi_box, original_size):
    """
    CÔNG DỤNG: Đưa tọa độ từ ảnh Zoom về hệ quy chiếu [0, 1] của ảnh gốc.
    INPUT: landmarks từ zoom, roi_box pixel, original_size (W, H).
    OUTPUT: Numpy array tọa độ thực tế.
    """
    ow, oh = original_size
    rx0, ry0, rx1, ry1 = roi_box
    rw, rh = rx1 - rx0, ry1 - ry0
    return np.array([[(rx0 + (lm.x * rw)) / ow, (ry0 + (lm.y * rh)) / oh, lm.z] for lm in hand_landmarks])

# --- 4. HÀM XỬ LÝ ĐẶC TRƯNG NÂNG CAO ---

def apply_savgol_smoothing(sequence_np):
    try:
        # Làm mượt 225 cột tọa độ, bỏ qua 2 cột confidence cuối
        coords = sequence_np[:, :225]
        smoothed = savgol_filter(coords, window_length=7, polyorder=2, axis=0)
        return np.concatenate([smoothed, sequence_np[:, 225:]], axis=1)
    except: return sequence_np

def add_dynamic_features(sequence):
    velocity = np.diff(sequence, axis=0, prepend=sequence[:1])
    acceleration = np.diff(velocity, axis=0, prepend=velocity[:1])
    return np.concatenate([sequence, velocity, acceleration], axis=1)

def augment_skeleton(sequence):
    """
    CÔNG DỤNG: Tăng cường dữ liệu bằng cách thêm nhiễu nhẹ.
    INPUT: sequence (30, 227).
    """
    noise = np.random.normal(0, 0.0015, sequence.shape)
    noise[:, 225:] = 0 # Không thêm nhiễu vào cột Confidence
    return sequence + noise

# --- 5. HÀM TRÍCH XUẤT CHÍNH (THE CORE) ---

def sharpen_roi(img):
    """
    CÔNG DỤNG: Làm sắc nét vùng ROI để tách biệt các ngón tay khi bị foreshortening.
    INPUT: Mảng pixel vùng ROI.
    OUTPUT: Ảnh ROI đã được làm nét.
    """
    if img.size == 0: return img
    # Sử dụng Unsharp Masking để tăng độ tương phản các đường viền ngón tay
    gaussian = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)

def extract_features(p_res, h_res, hand_landmarker, frame, prev_hand_data):
    h_orig, w_orig, _ = frame.shape
    pose_raw = np.array([[lm.x, lm.y, lm.z] for lm in p_res.pose_landmarks[0]]) if p_res.pose_landmarks else np.zeros((33, 3))
    hand_data = {'Left': np.zeros((21, 3)), 'Right': np.zeros((21, 3))}
    confidences = {'Left': 0.0, 'Right': 0.0}
    current_full_hands = {'Left': None, 'Right': None}

    for side, wrist_idx in [('Left', 15), ('Right', 16)]:
        found = False
        coords = np.zeros((21, 3))
        
        if h_res.hand_landmarks:
            for i, hnd in enumerate(h_res.handedness):
                if hnd[0].category_name == side:
                    coords = np.array([[lm.x, lm.y, lm.z] for lm in h_res.hand_landmarks[i]])
                    found = True; confidences[side] = 1.0; break
        
        # --- BƯỚC B: ROI PREDICTION + SHARPENING (Cứu khi tay di chuyển nhanh/mờ) ---
        if not found and prev_hand_data[side] is not None:
            # Lấy tâm là cổ tay (điểm 0) của bàn tay frame trước
            prev_wrist_center = prev_hand_data[side][0][:2]
            roi, box = get_hand_roi(frame, prev_wrist_center)
            if roi.size > 0:
                # NÂNG CẤP: Làm nét ảnh trước khi đưa vào MediaPipe
                roi_sharp = sharpen_roi(cv2.resize(roi, (256, 256)))
                res = hand_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_sharp))
                if res.hand_landmarks and res.handedness[0][0].category_name == side:
                    coords = map_back_to_original(res.hand_landmarks[0], box, (w_orig, h_orig))
                    found = True; confidences[side] = 0.8
        
        # --- BƯỚC C: POSE ANCHOR (Cứu khi mất dấu hoàn toàn) ---
        if not found and not np.all(pose_raw[wrist_idx] == 0):
            roi, box = get_hand_roi(frame, pose_raw[wrist_idx][:2])
            if roi.size > 0:
                roi_sharp = sharpen_roi(cv2.resize(roi, (256, 256)))
                res = hand_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_sharp))
                if res.hand_landmarks and res.handedness[0][0].category_name == side:
                    coords = map_back_to_original(res.hand_landmarks[0], box, (w_orig, h_orig))
                    found = True; confidences[side] = 0.6

        # --- BƯỚC D: MORPHOLOGICAL GHOSTING (CỨU KHI BỊ FORESHORTENING) ---
        # Nếu ngón tay chỉ thẳng làm MediaPipe 'mù', ta dùng lại hình dáng frame trước 
        # và dịch chuyển nó theo vị trí cổ tay mới của Pose.
        if not found and prev_hand_data[side] is not None and not np.all(pose_raw[wrist_idx] == 0):
            # Tính độ lệch giữa cổ tay Pose hiện tại và cổ tay bàn tay frame trước
            current_wrist_pose = pose_raw[wrist_idx]
            prev_hand_wrist = prev_hand_data[side][0]
            delta = current_wrist_pose - prev_hand_wrist
            
            # Tịnh tiến toàn bộ 21 điểm theo delta
            coords = prev_hand_data[side] + delta
            found = True; confidences[side] = 0.3 # Đánh dấu đây là dữ liệu suy luận hình dáng

        # --- BƯỚC E: PROXY (CÙNG ĐƯỜNG) ---
        if not found and not np.all(pose_raw[wrist_idx] == 0):
            coords = np.tile(pose_raw[wrist_idx], (21, 1))
            confidences[side] = 0.1 

        hand_data[side] = coords
        if found: current_full_hands[side] = coords # Lưu lại full 21 điểm cho frame sau

    # --- CHUẨN HÓA KHÔNG GIAN (SPATIAL NORMALIZATION) ---
    mid_sh = (pose_raw[11] + pose_raw[12]) / 2
    dist_sh = np.linalg.norm(pose_raw[11] - pose_raw[12])
    
    if dist_sh > 0.01:
        p_n = (pose_raw - mid_sh) / dist_sh
        l_n = (hand_data['Left'] - mid_sh) / dist_sh
        r_n = (hand_data['Right'] - mid_sh) / dist_sh
    else:
        p_n, l_n, r_n = pose_raw, hand_data['Left'], hand_data['Right']
    final_vec = np.concatenate([
        p_n.flatten(), 
        l_n.flatten(), 
        r_n.flatten(), 
        [confidences['Left'], confidences['Right']]
    ])
    
    return final_vec, current_full_hands

def download_and_trim(url, start, end, output_path, gloss, split):
        #        '--external-downloader', 'ffmpeg',
        #    '--external-downloader-args', f"ffmpeg_i:-ss {start} -to {end}", 
    cmd = ['yt-dlp', 
           '--cookies', '/home/ubuntu/Server/cookies.txt', 
           '--no-check-certificate',
           '--js-runtimes', 'deno:/home/ubuntu/.deno/bin/deno', 
           '--format', 'bestvideo+bestaudio/best',
           '--extractor-arg', 'youtube:player_client=web_safari,android',
           '--remote-components', 'ejs:github',
           '--merge-output-format', 'mp4', 
           '--download-sections', f"*{start}-{end}",
           '--output', output_path, url]
    try:
        time.sleep(random.uniform(3, 10))
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        # In ra mã lỗi và nội dung lỗi từ yt-dlp/ffmpeg
        print(f"{'='*50}")
        print(f"\n[X] Lỗi tải Video {split}/{gloss}/{output_path}: {url}")
        print(f"    Chi tiết lỗi: {e.stderr}") 
        print(f"{'='*50}")

        err_msg = e.stderr.lower()
        if any(x in err_msg for x in ["rate-limited", "sign in to confirm", "bot"]):
            return False 
        elif any(x in err_msg for x in ["video unavailable", "private video", "removed", "403 forbidden"]):
            return "ADD_TO_BLACKLIST"
        return False
    except Exception as e:
        print(f"{'='*50}")
        print(f" [!] Lỗi hệ thống khi tải video {split}/{gloss}/{output_path}: {str(e)}")
        print(f"{'='*50}")
        return False

# --- 6. HÀM TIẾN TRÌNH (WORKER) ---

def process_single_gloss(gloss_name, split_data_map):

    p_opts = python.BaseOptions(model_asset_path=os.path.join(MODEL_PATH, 'pose_landmarker_full.task'))
    p_detect = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(base_options=p_opts, 
                                     running_mode=vision.RunningMode.IMAGE))
    h_opts = python.BaseOptions(model_asset_path=os.path.join(MODEL_PATH, 'hand_landmarker.task'))
    h_detect = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(base_options=h_opts, 
                                     num_hands=2, 
                                     running_mode=vision.RunningMode.IMAGE, 
                                     min_hand_detection_confidence=0.15, 
                                     min_hand_presence_confidence=0.15))

    # Cấu hình cửa sổ trượt
    WINDOW_SIZE = 30 
    STRIDE = 15      # Bước nhảy 15 frame (Overlap 50%)

    SKIPPED_FILE = 'skipped_videos.txt'
    skipped_videos = set()
    if os.path.exists(SKIPPED_FILE):
        with open(SKIPPED_FILE, 'r') as f:
            skipped_videos = set(f.read().splitlines())

    print(f"\n[START SLIDING WINDOW] Gloss: {gloss_name.upper()}")
    for split, data in split_data_map.items():
        instances = [item for item in data if item['text'].lower() == gloss_name]
        for idx, item in enumerate(instances):
            video_id = f"{item['label']}_{idx}_{split}"
            # Lưu ý: Chúng ta không kiểm tra npy_path ở đây vì một video sẽ ra nhiều file .npy
            
            if video_id in skipped_videos:
                print(f" [!] Bỏ qua video (nằm trong Blacklist lỗi): {video_id}")
                continue

            word_dir = os.path.join(DATA_NPY_DIR, split, gloss_name)
            os.makedirs(word_dir, exist_ok=True)

            processed_files = []
            processed_files = [f for f in os.listdir(word_dir) if f.startswith(video_id)]
            if len(processed_files) > 0:
                print(f"[!] Video_ID Exists: {word_dir}/{video_id} - {len(processed_files)}")
                # Nếu đã có ít nhất 1 phân đoạn window, ta coi như video này đã xong
                continue

            video_path = os.path.join(TEMP_VIDEO_DIR, f"temp_{video_id}.mp4")
            
            dl_status = download_and_trim(item['url'], item['start_time'], item['end_time'], video_path, gloss_name, split)
            if dl_status == "ADD_TO_BLACKLIST":
                with open(SKIPPED_FILE, 'a') as f:
                    f.write(video_id + '\n')
                skipped_videos.add(video_id)
                print(f"[BLACKLIST] Add {video_id}")
                continue
            if dl_status == True:
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    print(f" [!] Video {split}/{video_id} is corrupted!")
                    continue
                fps = cap.get(cv2.CAP_PROP_FPS)
                skip = (fps / TARGET_FPS) if fps > 0 else 1
                
                # --- BƯỚC 1: TRÍCH XUẤT TOÀN BỘ LANDMARKS CỦA VIDEO ---
                full_video_sequence = []
                prev_centers = {'Left': None, 'Right': None}
                
                frame_count = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    if cap.get(cv2.CAP_PROP_POS_FRAMES) >= len(full_video_sequence) * skip:
                        h, w = frame.shape[:2]
                        y0, x0, y1, x1 = item.get('box', [0,0,1,1]) 
                        crop = frame[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
                        if crop.size == 0: crop = frame
                        
                        enhanced = enhance_image(crop)
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
                        
                        feat, centers = extract_features(p_detect.detect(mp_img), h_detect.detect(mp_img), h_detect, frame, prev_centers)
                        full_video_sequence.append(feat)
                        prev_centers = centers
                cap.release()

                num_extracted = len(full_video_sequence)
                
                if num_extracted > 15:

                    print(f" [+] Processing {split}/{gloss_name}/{video_id}: {num_extracted} frames extracted.")

                    for start in range(0, max(1, num_extracted - WINDOW_SIZE + 1), STRIDE):
                        end = start + WINDOW_SIZE
                        window_slice = full_video_sequence[start:end]
                        
                        # Điền đủ (Padding) nếu đoạn cuối không đủ 30 frame
                        while len(window_slice) < WINDOW_SIZE:
                            window_slice.append(window_slice[-1])
                        
                        # Chuyển thành numpy để hậu xử lý
                        window_np = np.array(window_slice)
                        
                        # Nội suy dữ liệu thiếu trong cửa sổ
                        window_np = pd.DataFrame(window_np).replace(0, np.nan).interpolate(limit_direction='both').fillna(0).to_numpy()
                        
                        # Làm mượt Savitzky-Golay cho cửa sổ này
                        stable_window = apply_savgol_smoothing(window_np)
                        
                        # Tính đặc trưng động (Vel/Acc) -> 681 features
                        final_features = add_dynamic_features(stable_window)
                        
                        # Lưu file kèm vị trí bắt đầu (start)
                        window_filename = f"{video_id}_s{start}.npy"
                        save_path = os.path.join(word_dir, window_filename)
                        np.save(save_path, final_features)
                        
                        # Tạo và lưu bản Augmentation cho phân đoạn này
                        aug_window = add_dynamic_features(apply_savgol_smoothing(augment_skeleton(window_np)))
                        np.save(save_path.replace(".npy", "_aug.npy"), aug_window)
                #else: print(f" [!] {split}/{video_id} dropped: Only {num_extracted} frames (too short).")
                if os.path.exists(video_path): os.remove(video_path)
            #else: print(f"[Error]: Video {split}/{video_id}: Unable to download!")
                
    return f"[DONE SLIDING WINDOW] {gloss_name}"
# --- 7. KHỞI CHẠY ĐA TIẾN TRÌNH ---

def main_parallel():
    os.makedirs(TEMP_VIDEO_DIR, exist_ok=True)
    with open(GLOSS_FILE, 'r') as f:
        target_glosses = [g.lower() for g in json.load(f)['gloss']]
    
    msasl_data = {}
    for split, filename in JSON_FILES.items():
        if os.path.exists(filename):
            with open(filename, 'r') as f: msasl_data[split] = json.load(f)

    print(f"BẮT ĐẦU TRÍCH XUẤT SONG SONG...")
    # Điều chỉnh max_workers dựa trên số CPU của bạn (vd: 4, 8, 16)
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = [executor.submit(process_single_gloss, gloss, msasl_data) for gloss in target_glosses]
        for f in futures: print(f.result())

if __name__ == "__main__":
    main_parallel()