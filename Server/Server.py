import os
# Khóa cấu hình môi trường chặn CUDA đầu tiên để tránh lỗi driver
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

os.environ["OMP_NUM_THREADS"] = "10" 
os.environ["TF_NUM_INTRAOP_THREADS"] = "10"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import uvicorn
import asyncio
import struct
import json
import time
import cv2
import torch
import spacy
import subprocess
import numpy as np
from multiprocessing import Process, Queue
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from contextlib import asynccontextmanager
from transformers import T5TokenizerFast, T5ForConditionalGeneration

T5_MODEL_DIR = "./asl_t5_model"
VIDEO_DIR = "./gloss_video"

OUTPUT_DIR = "./temp_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    p = Process(target=ai_inference_process_target, args=(frame_mp_queue, result_mp_queue), daemon=True)
    p.start()
    asyncio.create_task(internal_result_listener_worker())
    yield

    p.terminate()

app = FastAPI(title="ASL  Translation Server", lifespan=lifespan)

frame_mp_queue = Queue(maxsize=5000)
result_mp_queue = Queue(maxsize=5000)

control_connections = {}

print(">>>> [Main Process] Đang nạp mô hình T5-Small và Tokenizer...")
t5_tokenizer = T5TokenizerFast.from_pretrained(T5_MODEL_DIR)
t5_model = T5ForConditionalGeneration.from_pretrained(T5_MODEL_DIR)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#device = torch.device("cpu")
t5_model.to(device)
t5_model.eval()

print(">>>> [Main Process] Đang nạp thư viện NLP SpaCy...")
nlp = spacy.load("en_core_web_sm")

def convert_english_to_gloss(english_text):
    doc = nlp(english_text)
    time_words, core_words = [], []
    words_to_exclude = {"a", "an", "the", "to", "of", "at", 
                        "in", "on", "by", "am", "is", "are", 
                        "was", "were", "be", "been", "do", "does", "did"}
    for token in doc:
        if token.is_punct or token.text.lower() in words_to_exclude: continue
        lemma_upper = token.lemma_.upper()
        if lemma_upper == "I": lemma_upper = "ME"
        elif lemma_upper == "MY": lemma_upper = "POSS-MY"
        if token.ent_type_ in {"DATE", "TIME"} or token.text.lower() in {"yesterday", "tomorrow", "today", 
                                                                         "morning", "night", "afternoon"}:
            if lemma_upper not in time_words: time_words.append(lemma_upper)
        else: core_words.append(lemma_upper)
    return time_words + core_words

def collapse_consecutive_duplicates(gloss_array):
    if not gloss_array:
        return ""
    
    collapsed = [gloss_array[0]]
    for i in range(1, len(gloss_array)):
        if gloss_array[i] != gloss_array[i-1]:
            collapsed.append(gloss_array[i])
            
    return " ".join(collapsed)

def run_t5_gloss_to_sentence(gloss_sequence_str):
    if not gloss_sequence_str.strip(): return "Empty gloss chain."
    processed_input = "translate Gloss to English: " + gloss_sequence_str.lower()
    inputs = t5_tokenizer(processed_input, return_tensors="pt", max_length=64, truncation=True)
    with torch.no_grad():
        outputs = t5_model.generate(**inputs, max_length=64, num_beams=4, early_stopping=True)
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

def merge_videos_by_gloss(gloss_list, output_filename="output_merged.mp4"):
    valid_video_paths = []
    for g in gloss_list:
        video_path = os.path.join(VIDEO_DIR, f"{g.lower()}.mp4")
        if os.path.exists(video_path): valid_video_paths.append(video_path)
    
    if not valid_video_paths: return None

    cap_init = cv2.VideoCapture(valid_video_paths[0])
    width = int(cap_init.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_init.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap_init.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None: fps = 30.0
    cap_init.release()
    
    temp_output_path = os.path.join(OUTPUT_DIR, f"temp_{output_filename}")
    full_output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

    for path in valid_video_paths:
        cap = cv2.VideoCapture(path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            out_writer.write(frame)
        cap.release()
    out_writer.release()

    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", temp_output_path, 
            "-c:v", "libvpx", "-b:v", "1M", "-an",
            "-pix_fmt", "yuv420p", 
            "-f", "webm", full_output_path
        ], check=True, capture_output=True, text=True)
        
        if os.path.exists(temp_output_path):
            os.remove(temp_output_path)
            
    except subprocess.CalledProcessError as e:
        print("====== LỖI FFMPEG ======")
        print(e.stderr)
        print("========================")
        return None

    return full_output_path


def ai_inference_process_target(in_queue, out_queue):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['GLOG_minloglevel'] = '2'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    #os.environ["TF_USE_LEGACY_KERAS"] = "1"
    import tensorflow as tf
    import numpy as np
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from scipy.signal import savgol_filter

    SEQUENCE_LENGTH = 30
    SEQUENCE_OFFSET = 10
    SEQUENCE_TO_POP = 15
    MAX_EMPTY_FRAMES_ALLOWED = 15
    PREDICT_CONF_BASELINE = 0.8
    MAX_LOST_FRAMES_HOLD = 5

    prev_centers = {}
    hand_lost_counters = {}
    last_pose_raw_dict = {} 

    # MODEL_PATH = 'result_models/results/rs_v2/best_asl_model.keras'
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'results', 'rs_v2', 'best_asl_model.keras')
    MEDIAPIPE_MODEL_PATH = 'landmark_models/'

    glosses = ['afternoon', 'answer', 'area', 'arrive', 'ask', 'backpack', 'bathroom', 'belt', 'blanket', 'bread', 'break', 'bus', 'buy', 'cafeteria', 'can', 'car', 'careful', 'change', 'close', 'coffee', 'cold', 'come', 'computer', 'confused', 'cost', 'dizzy', 'door', 'drink', 'early', 'eat', 'elevator', 'emergency', 'excuse me', 'explain', 'fast', 'feel', 'find', 'finish', 'fly', 'follow', 'forget', 'friend', 'give', 'go', 'go to', 'have', 'hello', 'help', 'hi', 'hour', 'how', 'how_many', 'hurry', 'hurt', 'internet', 'know', 'last', 'late', 'leave', 'like', 'listen', 'look at', 'lost', 'man', 'many', 'meat', 'medicine', 'meet', 'metal', 'midnight', 'minute', 'morning', 'need', 'next', 'night', 'no', 'now', 'ok', 'open', 'pay', 'people', 'phone', 'pillow', 'please', 'police', 'remember', 'restaurant', 'schedule', 'see', 'shoes', 'shop', 'show', 'sick', 'sign', 'sit', 'sleep', 'slow', 'soon', 'sorry', 'stairs', 'stand', 'start', 'stop', 'subway', 'sugar', 'take', 'tea', 'tell', 'thanks', 'think', 'ticket', 'time', 'tired', 'today', 'tomorrow', 'train', 'understand', 'use', 'vegetable', 'wait', 'walk', 'want', 'watch', 'water', 'welcome', 'what', 'when', 'where', 'which', 'who', 'why', 'window', 'woman', 'work', 'write', 'yes']

    p_opts = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=os.path.join(MEDIAPIPE_MODEL_PATH, 'pose_landmarker_full.task')),
        running_mode=vision.RunningMode.IMAGE
    )
    h_opts = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=os.path.join(MEDIAPIPE_MODEL_PATH, 'hand_landmarker.task')),
        running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.25
    )
    h_roi_opts = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=os.path.join(MEDIAPIPE_MODEL_PATH, 'hand_landmarker_roi.task')),
        running_mode=vision.RunningMode.IMAGE, num_hands=1
    )

    p_detector = vision.PoseLandmarker.create_from_options(p_opts)
    h_detector = vision.HandLandmarker.create_from_options(h_opts)
    h_roi_detector = vision.HandLandmarker.create_from_options(h_roi_opts)
    
    #gpus = tf.config.list_physical_devices('GPU')
    # if gpus:
    #     try:
    #         for gpu in gpus:
    #             tf.config.experimental.set_memory_growth(gpu, True)
    #         print(">>>> [ASL Subprocess] TensorFlow đã cấu hình Memory Growth cho GPU.")
    #     except RuntimeError as e:
    #         print(e)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        safe_mode=False
        )
    print(">>>> [ASL Subprocess] Đã nạp TensorFlow thành công!")

    local_buffers = {}

    def enhance_image(frame):
        # Chuyển đổi CLAHE để cân bằng sáng
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        frame_clahe = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
        
        # Tạo bản mờ Gaussian với bán kính kernel bằng 5
        blurred = cv2.GaussianBlur(frame_clahe, (5, 5), 0)
        # Cộng gộp trọng số: Ảnh nét = 1.5 * Ảnh gốc - 0.5 * Ảnh mờ
        enhanced_edge_frame = cv2.addWeighted(frame_clahe, 1.5, blurred, -0.5, 0)
        
        return enhanced_edge_frame

    def get_hand_roi(frame, center_pt, size_factor=0.25):
        h, w, _ = frame.shape
        cx, cy = int(center_pt[0] * w), int(center_pt[1] * h)
        side = int(max(h, w) * size_factor)
        x0, y0 = max(0, cx - side//2), max(0, cy - side//2)
        x1, y1 = min(w, cx + side//2), min(h, cy + side//2)
        if (x1 - x0) <= 0 or (y1 - y0) <= 0: 
            return np.empty((0,0,3), dtype=np.uint8), (0,0,0,0)
        return frame[y0:y1, x0:x1], (x0, y0, x1, y1)

    def sharpen_roi(img):
        if img.size == 0: return img
        gaussian = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)

    def map_back_to_original(hand_landmarks, roi_box, original_size):
        ow, oh = original_size
        rx0, ry0, rx1, ry1 = roi_box
        rw, rh = rx1 - rx0, ry1 - ry0
        return np.array([[(rx0 + (lm.x * rw)) / ow, (ry0 + (lm.y * rh)) / oh, lm.z] for lm in hand_landmarks])

    def extract_features(p_res, h_res, frame, client_id):
        nonlocal last_pose_raw_dict
        h_orig, w_orig, _ = frame.shape
        
        if client_id not in last_pose_raw_dict:
            last_pose_raw_dict[client_id] = np.zeros((33, 3))
        
        if p_res and p_res.pose_landmarks and len(p_res.pose_landmarks) > 0:
            pose_raw = np.array([[lm.x, lm.y, lm.z] for lm in p_res.pose_landmarks[0]], dtype=np.float32)
            last_pose_raw_dict[client_id] = pose_raw
        else: 
            pose_raw = last_pose_raw_dict[client_id]

        hand_data = {'Left': np.zeros((21, 3)), 'Right': np.zeros((21, 3))}
        confidences = {'Left': 0.0, 'Right': 0.0}
        current_main_hands = {'Left': None, 'Right': None}

        if client_id not in prev_centers:
            prev_centers[client_id] = {'Left': None, 'Right': None}
            hand_lost_counters[client_id] = {'Left': 0, 'Right': 0}

        #  Phân tách Trái/Phải 
        if h_res and h_res.hand_landmarks:
            for i, hnd in enumerate(h_res.handedness):
                side = hnd[0].category_name  
                coords = np.array([[lm.x, lm.y, lm.z] for lm in h_res.hand_landmarks[i]], dtype=np.float32)

                if prev_centers[client_id][side] is not None:
                    dist = np.linalg.norm(coords[0][:2] - prev_centers[client_id][side][0][:2])
                    if dist > 0.25: continue 

                confidences[side] = 1.0
                current_main_hands[side] = coords
                hand_data[side] = coords
                hand_lost_counters[client_id][side] = 0

        # ROI
        for side in ['Left', 'Right']:
            if confidences[side] == 0.0 and prev_centers[client_id][side] is not None:
                prev_wrist_center = prev_centers[client_id][side][0][:2]
                
                opposite_side = 'Right' if side == 'Left' else 'Left'
                if current_main_hands[opposite_side] is not None:
                    opp_wrist = current_main_hands[opposite_side][0][:2]
                    if np.linalg.norm(prev_wrist_center - opp_wrist) < 0.15:
                        continue 
                
                roi, box = get_hand_roi(frame, prev_wrist_center)
                if roi.size > 0:
                    roi_sharp = sharpen_roi(cv2.resize(roi, (256, 256)))
                    mp_roi_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(roi_sharp, cv2.COLOR_BGR2RGB))
                    res = h_roi_detector.detect(mp_roi_img)
                    
                    if res.hand_landmarks and res.handedness[0][0].score > 0.45 and res.handedness[0][0].category_name == side:
                        coords = map_back_to_original(res.hand_landmarks[0], box, (w_orig, h_orig))
                        dist = np.linalg.norm(coords[0][:2] - prev_wrist_center)
                        if dist <= 0.15: 
                            confidences[side] = 0.8
                            hand_data[side] = coords
                            hand_lost_counters[client_id][side] = 0

        for side in ['Left', 'Right']:
            if confidences[side] > 0.0:
                prev_centers[client_id][side] = hand_data[side]
            else:
                hand_lost_counters[client_id][side] += 1
                if hand_lost_counters[client_id][side] > MAX_LOST_FRAMES_HOLD:
                    prev_centers[client_id][side] = None

        # Chuẩn hóa theo điểm giữa vai
        mid_sh = (pose_raw[11] + pose_raw[12]) / 2
        dist_sh = np.linalg.norm(pose_raw[11] - pose_raw[12])
        
        if dist_sh > 0.01:
            p_n = (pose_raw - mid_sh) / dist_sh
            l_n = (hand_data['Left'] - mid_sh) / dist_sh
            r_n = (hand_data['Right'] - mid_sh) / dist_sh
        else: 
            p_n, l_n, r_n = pose_raw, hand_data['Left'], hand_data['Right']

        # Xóa các tọa độ bàn tay không nhận diên được   
        if confidences['Left'] == 0.0:
            l_n = np.zeros((21, 3))
        if confidences['Right'] == 0.0:
            r_n = np.zeros((21, 3))
            
        return np.concatenate([p_n.flatten(), l_n.flatten(), r_n.flatten(), [confidences['Left'], confidences['Right']]])

    # --- CÁC HÀM TOÁN HỌC CHUỖI ---
    def interpolate_numpy(sequence_np):
        sequence_np = sequence_np.copy()
        for i in range(225):
            feature = sequence_np[:, i]
            mask = feature == 0

            if not np.any(mask) or np.all(mask): continue

            indices = np.arange(len(feature))
            non_zero_indices = indices[~mask]
            first_valid = non_zero_indices[0]
            last_valid = non_zero_indices[-1]
            
            # Chỉ nội suy làm mịn vùng lõi bị mất dấu giữa các frame có landmark
            safe_mask = mask & (indices > first_valid) & (indices < last_valid)
            if np.any(safe_mask):
                feature[safe_mask] = np.interp(indices[safe_mask], indices[~mask], feature[~mask])
                sequence_np[:, i] = feature
        return sequence_np


    def apply_savgol_smoothing(sequence_np):
        try:
            coords = sequence_np[:, :225].copy()

            left_hand_zero_mask = np.all(coords[:, 99:102] == 0, axis=1)   
            right_hand_zero_mask = np.all(coords[:, 162:165] == 0, axis=1) 
            
            smoothed_coords = coords.copy()
            
            smoothed_coords[:, :99] = savgol_filter(coords[:, :99], window_length=7, polyorder=2, axis=0)
            
            coords_filled = coords.copy()
            for i in range(225):
                feature = coords_filled[:, i]
                mask = feature == 0
                if np.any(mask) and not np.all(mask):
                    indices = np.arange(len(feature))
                    feature[mask] = np.interp(indices[mask], indices[~mask], feature[~mask])
                    coords_filled[:, i] = feature
                    
            global_smoothed = savgol_filter(coords_filled, window_length=7, polyorder=2, axis=0)
            
            for frame_idx in range(sequence_np.shape[0]):
                
                # --- XỬ LÝ TAY TRÁI ---
                if left_hand_zero_mask[frame_idx]:
                    # TAY BIẾN MẤT -> Đóng băng vĩnh viễn về 0.0, KHÔNG CHO LÀM MỊN, cắt đứt vệt tịnh tiến
                    smoothed_coords[frame_idx, 99:162] = 0.0
                else:
                    # TAY CÓ DẤU -> Lấy giá trị đã được làm mịn mượt mà từ bộ lọc Savgol
                    smoothed_coords[frame_idx, 99:162] = global_smoothed[frame_idx, 99:162]
                    
                # --- XỬ LÝ TAY PHẢI ---
                if right_hand_zero_mask[frame_idx]:
                    # TAY BIẾN MẤT -> Khóa chết về 0.0, bỏ qua không làm mịn
                    smoothed_coords[frame_idx, 162:225] = 0.0
                else:
                    # TAY CÓ DẤU -> Giữ giá trị làm mịn đường cong quỹ đạo thật
                    smoothed_coords[frame_idx, 162:225] = global_smoothed[frame_idx, 162:225]
                    
            # Gộp ma trận sạch và trả về file npy đầu ra
            return np.concatenate([smoothed_coords, sequence_np[:, 225:227]], axis=1)
            
        except Exception as e: 
            print(f" -> [Lỗi Savgol Đóng Băng Khung Hình]: {e}")
            return sequence_np

    def add_dynamic_features(sequence):
        
        velocity = np.diff(sequence, axis=0, prepend=sequence[:1])
        acceleration = np.diff(velocity, axis=0, prepend=velocity[:1])
    
        left_hand_raw = sequence[:, 99:162]
        right_hand_raw = sequence[:, 162:225]
        
        left_zero_mask = np.all(left_hand_raw == 0, axis=1)   
        right_zero_mask = np.all(right_hand_raw == 0, axis=1) 
        
        for frame_idx in range(sequence.shape[0]):
            # Tình huống A: Khung hình thực tế báo trống không có tay
            if left_zero_mask[frame_idx]:
                velocity[frame_idx, 99:162] = 0.0
                acceleration[frame_idx, 99:162] = 0.0
            # Tình huống B: Khung hình trước trống, khung hình này bắt lại được tay -> Xóa đỉnh gai rác vi phân ảo
            elif frame_idx > 0 and left_zero_mask[frame_idx - 1]:
                velocity[frame_idx, 99:162] = 0.0
                acceleration[frame_idx, 99:162] = 0.0
                
            # Áp dụng tương tự bảo vệ tuyệt đối cho ma trận tay phải
            if right_zero_mask[frame_idx]:
                velocity[frame_idx, 162:225] = 0.0
                acceleration[frame_idx, 162:225] = 0.0
            elif frame_idx > 0 and right_zero_mask[frame_idx - 1]:
                velocity[frame_idx, 162:225] = 0.0
                acceleration[frame_idx, 162:225] = 0.0
                
        return np.concatenate([sequence, velocity, acceleration], axis=1)


    while True:
        client_id, pi_ts, frame_bytes = in_queue.get()

        frame_process_start = int(time.time() * 1000)
        try:
            nparr = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None: continue
            
            enhanced_frame = enhance_image(frame)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB))
            p_res = p_detector.detect(mp_image)
            h_res = h_detector.detect(mp_image)
            feat = extract_features(p_res, h_res, enhanced_frame, client_id)
            
            if client_id not in local_buffers: local_buffers[client_id] = []

            frame_process_time = int(time.time() * 1000) - frame_process_start

            local_buffers[client_id].append({'ts': pi_ts, 'data': feat, 'mp_time': frame_process_time})
            buffer_size = len(local_buffers[client_id])
            
            if buffer_size >= (SEQUENCE_LENGTH + SEQUENCE_OFFSET) or (buffer_size >= SEQUENCE_LENGTH and in_queue.empty()):
                time_checkpoint = int(time.time() * 1000)

                input_data = sorted(local_buffers[client_id], key=lambda x: x['ts'])[:SEQUENCE_LENGTH]
                target_pi_ts = input_data[-1]['ts']

                total_mp_time_for_seq = sum(d['mp_time'] for d in input_data)

                input_sequence = np.array([d['data'] for d in input_data])

                empty_frames_count = sum(1 for f in input_sequence if f[225] == 0.0 and f[226] == 0.0)
                if empty_frames_count >= MAX_EMPTY_FRAMES_ALLOWED:
                    for _ in range(SEQUENCE_TO_POP):
                        if local_buffers[client_id]: local_buffers[client_id].pop(0)
                    continue

                input_sequence = interpolate_numpy(input_sequence)
                stable_seq = apply_savgol_smoothing(input_sequence)
                final_features = add_dynamic_features(stable_seq)

                input_tensor = np.expand_dims(final_features, axis=0)
                res = model.predict(input_tensor, verbose=0)[0]
                action_idx = np.argmax(res)
                confidence = res[action_idx]

                keras_time = int(time.time() * 1000) - time_checkpoint
                processing_time = total_mp_time_for_seq + keras_time

                #processing_time = int(time.time() * 1000) - time_checkpoint
                if confidence > PREDICT_CONF_BASELINE:
                    action_name = glosses[action_idx] if action_idx < len(glosses) else "Unknown"
                    out_queue.put((client_id, action_name, float(confidence), int(target_pi_ts), processing_time, final_features.tolist()))

                for _ in range(SEQUENCE_TO_POP): 
                    if local_buffers[client_id]: local_buffers[client_id].pop(0)
        except Exception as e: 
            print(f"Lỗi luồng ASL Keras: {e}")
            pass


# ─── LUỒNG WORKER HỨNG TỪ ĐƠN TỪ TIẾN TRÌNH CON ĐỂ PHÁT SẠCH REALTIME VỀ PI ───
async def internal_result_listener_worker():
    print(">>>> [Main Process] Luồng trung chuyển kết quả AI hoạt động bất đồng bộ.")
    while True:
        while not result_mp_queue.empty():
            client_id, action_name, confidence, target_pi_ts, processing_time, final_features = result_mp_queue.get()
            ctrl_session = control_connections.get(client_id)
            if ctrl_session and 'gloss_history' in ctrl_session:
                current_time = int(time.time() * 1000)
                is_new = ctrl_session['last_word_name'] != action_name
                is_time_over = (current_time - ctrl_session['last_word_time']) > 1500
                
                if is_new or is_time_over:
                    ctrl_session['gloss_history'].append(action_name)
                    if ctrl_session['first_word_time'] == 0:
                        ctrl_session['first_word_time'] = target_pi_ts
                    ctrl_session['last_word_name'] = action_name
                    ctrl_session['last_word_time'] = target_pi_ts
                    ctrl_session['total_pro_time'] += processing_time
                    print(f"[🤟 GLOSS] -> {action_name} ({confidence*100:.1f}%)")
                
                # payload = {'type': 'word_result', 'text': action_name, 'conf': confidence, 'pi_ts': target_pi_ts, 'npy': final_features}
                payload = {'type': 'word_result', 
                           'text': action_name, 
                           'conf': confidence, 
                           'pi_ts': target_pi_ts, 
                           'processing_time' : processing_time}
                async with ctrl_session['lock']:
                    try: 
                        await ctrl_session['ws'].send_text(json.dumps(payload))
                    except: pass
        await asyncio.sleep(0.01)


# ─── ENDPOINT 1: /ws/stream -> ĐÓN NHẬN BINARY ẢNH CỦA CAMERA ĐỊNH DANH THEO IP CLIENT ───
@app.websocket("/ws/stream")
async def stream_endpoint(websocket: WebSocket):
    await websocket.accept()

    client_id = f"client_{websocket.client.host}"
    print(f">>>> [Cổng Stream] Camera của {client_id} thông mạng.")
    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            if len(raw_bytes) <= 8: continue
            pi_ts = struct.unpack("!q", raw_bytes[:8])[0]
            frame_bytes = raw_bytes[8:]
            
            if not frame_mp_queue.full():
                frame_mp_queue.put_nowait((client_id, pi_ts, frame_bytes))

            if client_id in control_connections:
                control_connections[client_id]['frames_received'] += 1

    except WebSocketDisconnect:
        print(f">>>> [Stream] {client_id} đã ngắt kết nối.")


# ─── ENDPOINT 2: /ws/control -> QUẢN LÝ LỆNH JSON VÀ ĐỊNH DANH THEO IP ĐỒNG BỘ ───
@app.websocket("/ws/control")
async def control_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = f"client_{websocket.client.host}"
    
    control_connections[client_id] = {
        'ws': websocket,
        'lock': asyncio.Lock(),
        'gloss_history': [],
        'last_word_time': 0,
        'first_word_time': 0,
        'last_word_name': ""
    }
    print(f">>>> [Control] {client_id} kích hoạt thành công.")
    
    try:
        while True:
            msg = await websocket.receive_text()
            data_json = json.loads(msg)
            action = data_json.get("action")
            
            if action == "start_session":
                while not frame_mp_queue.empty():
                    frame_mp_queue.get_nowait()
                control_connections[client_id]['gloss_history'].clear()
                control_connections[client_id]['last_word_name'] = ""
                control_connections[client_id]['last_word_time'] = 0
                control_connections[client_id]['first_word_time'] = 0
                control_connections[client_id]['frames_received'] = 0
                control_connections[client_id]['expected_frames'] = 0
                control_connections[client_id]['total_pro_time'] = 0


                print(f"🚀 [Control] {client_id} phát lệnh: Start_session")
                
            elif action == "end_session":
                session = control_connections.get(client_id)
                expected = data_json.get("total_frames", 0)
                session['expected_frames'] = expected

                if session:
                    start_wait = time.time()
                    while session['frames_received'] < expected:
                        if time.time() - start_wait >= 3.0:
                            print("⚠️ [Warning] Timeout: Không nhận đủ frame!")
                            break
                        await asyncio.sleep(0.1)

                    while not frame_mp_queue.empty():
                        await asyncio.sleep(0.05)
                    await asyncio.sleep(0.2)
                    # wait_ai_start = time.time()
                    # while not frame_mp_queue.empty():
                    #     if time.time() - wait_ai_start > 1.5:
                    #         print("⚠️ [Warning] AI xử lý quá chậm, dọn dẹp hàng đợi ép buộc để chốt câu!")
                    #         while not frame_mp_queue.empty():
                    #             try:
                    #                 frame_mp_queue.get_nowait()
                    #             except:
                    #                 pass
                    #         break # Thoát vòng lặp chờ
                    #     await asyncio.sleep(0.05)
                    # await asyncio.sleep(0.2)

                    # gloss_str = " ".join(session['gloss_history']) 
                    gloss_str = collapse_consecutive_duplicates(session['gloss_history'])
                    print(f"🏁 [Control] {client_id} phát lệnh: ĐÓNG CHUỖI. Mảng từ gom được: [{gloss_str}]")
                    
                    t5_start = int(time.time() * 1000)
                    #translated_sentence = run_t5_gloss_to_sentence(gloss_str)
                    translated_sentence = await asyncio.to_thread(run_t5_gloss_to_sentence, gloss_str)
                    t5_time = int(time.time() * 1000) - t5_start

                    print(f"✨ [Dịch T5 thành công]: {translated_sentence}")
                    
                    first_ts_val = int(session['first_word_time']) if session['first_word_time'] else 0
                    last_ts_val = int(session['last_word_time']) if session['last_word_time'] else 0

                    return_payload = {
                        'type': 't5_translation',
                        'total_str_len': len(session['gloss_history']), 
                        'total_pro_time': session['total_pro_time'],
                        't5_time': t5_time,
                        'gloss_str': gloss_str,
                        'text': translated_sentence, 
                        'first_ts': first_ts_val, 
                        'last_ts': last_ts_val
                    }

                    session['frames_received'] = 0
                    session['expected_frames'] = 0

                    async with session['lock']:
                        try:
                            await websocket.send_text(json.dumps(return_payload))
                        except: pass
                        
            elif action == "speech_text":
                time_checkpoint = int(time.time() * 1000)
                speech_input_text = data_json.get("text", "")
                print(f"🎙️ [Control] Speech_text: '{speech_input_text}'")
                
                gloss_list = convert_english_to_gloss(speech_input_text)
                filename = f"merged_ctrl_{int(time.time())}.mp4"
                #merged_video_path = merge_videos_by_gloss(gloss_list, filename)
                merged_video_path = await asyncio.to_thread(merge_videos_by_gloss, gloss_list, filename)
                
                session = control_connections.get(client_id)
                if session and merged_video_path and os.path.exists(merged_video_path):
                    with open(merged_video_path, "rb") as f:
                        video_bytes = f.read()
                    
                    meta_payload = {'type': 'video_meta', 'video_size': len(video_bytes), 'gloss_str': (" ".join(gloss_list)), 'pro_time': int(time.time() * 1000) - time_checkpoint, 'ts': data_json.get("ts", 0)}
                    async with session['lock']:
                        await websocket.send_text(json.dumps(meta_payload))
                        await websocket.send_bytes(video_bytes)
                    print(f"-> Đã đẩy video dài ({len(video_bytes)} bytes) về client.")
                    try: os.remove(merged_video_path)
                    except: pass
                else:
                    error_payload = {'type': 'error', 'text': 'Data not found!'}
                    async with session['lock']:
                        await websocket.send_text(json.dumps(error_payload))

    except WebSocketDisconnect:
        print(f">>>> [Control] {client_id} ngắt điều khiển.")
    finally:
        if client_id in control_connections: del control_connections[client_id]


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")