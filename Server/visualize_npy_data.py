import numpy as np
import cv2
import os

NUM_MARK = 75


# --- CẤU HÌNH (Giữ nguyên từ code của bạn) ---
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPY_PATH = ''
NPY_DIR = ''

POSE_CONN = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
HAND_CONN = [(0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8), (5,9), (9,10), (10,11), (11,12), 
             (9,13), (13,14), (14,15), (15,16), (13,17), (17,18), (18,19), (19,20), (0,17)]

def draw_sequence_from_npy(npy_path, width=800, height=600):
    # 1. Khởi tạo tên file và thư mục lưu trữ
    filename = os.path.basename(npy_path).split('.')[0]
    # Tạo thư mục con riêng cho từng file npy để tránh rối ảnh
    frame_save_dir = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(frame_save_dir, exist_ok=True)
    
    # 2. Cấu hình VideoWriter
    video_save_path = os.path.join(OUTPUT_DIR, f"{filename}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec cho file .mp4
    # 10.0 là FPS của video đầu ra (khớp với waitKey(100))
    #video_writer = cv2.VideoWriter(video_save_path, fourcc, 10.0, (width, height))

    # 3. Load dữ liệu
    sequence = np.load(npy_path)
    print(f">>> Đang xử lý: {filename} | Đang lưu tại: {frame_save_dir}")

    scale = 200
    offset_x, offset_y = width // 2, height // 2

    for f_idx, frame_features in enumerate(sequence):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        frame = frame_features[0:225]
        coords = frame.reshape(NUM_MARK, 3)
        
        pose_pts = coords[:33]
        lh_pts = coords[33:54]
        rh_pts = coords[54:75]
        conf_l = frame_features[225]
        conf_r = frame_features[226]

        def to_pix(pt):
            return (int(pt[0] * scale + offset_x), int(pt[1] * scale + offset_y))

        # Vẽ Pose, Tay trái, Tay phải (Giữ nguyên logic vẽ của bạn)
        for start, end in POSE_CONN:
            cv2.line(canvas, to_pix(pose_pts[start]), to_pix(pose_pts[end]), (255, 255, 255), 2)
        for start, end in HAND_CONN:
            cv2.line(canvas, to_pix(lh_pts[start]), to_pix(lh_pts[end]), (0, 255, 0), 1)
            cv2.line(canvas, to_pix(rh_pts[start]), to_pix(rh_pts[end]), (0, 0, 255), 1)
        for idx, pt in enumerate(coords):
            if idx >= 75: break
            cv2.circle(canvas, to_pix(pt), 3, (0, 255, 255), -1)

        cv2.putText(canvas, f"Frame: {f_idx+1}/30 Confidence: {conf_l}/{conf_r} {filename}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # --- BƯỚC MỚI: LƯU DỮ LIỆU ---
        # A. Lưu ảnh từng frame (01.jpg, 02.jpg...)
        frame_name = os.path.join(frame_save_dir, f"frame_{f_idx+1:02d}.jpg")
        cv2.imwrite(frame_name, canvas)

        # B. Ghi frame vào video
        #video_writer.write(canvas)

        # Hiển thị
        cv2.imshow("NPY Visualizer", canvas)
        if cv2.waitKey(33) & 0xFF == ord('q'):
            break

    # 4. Giải phóng VideoWriter
    try:
        video_writer.release()
    except: print(" ")
    cv2.destroyAllWindows()
    print(f"\n✅ Hoàn tất!")
    print(f"- Ảnh lưu tại: {frame_save_dir}")
    print(f"- Video lưu tại: {video_save_path}")

for root, dirs, files in os.walk(NPY_DIR):
    for file in files:
        #print(os.path.join(root, file))
        draw_sequence_from_npy(os.path.join(root, file))

# draw_sequence_from_npy(NPY_PATH)