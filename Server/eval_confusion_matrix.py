import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from train_v4 import get_data_info_by_video_advanced, interpolate_missing_landmarks
from model_params import paramv2 as param

# --- 1. CẤU HÌNH ---
DATA_PATH = param.DATA_PATH
RESULT_DIR = param.RESULT_DIR
BEST_MODEL_PATH = param.BEST_MODEL_PATH
SEQUENCE_LENGTH = param.SEQUENCE_LENGTH
NUM_FEATURES = param.NUM_FEATURES
EVAL_DIR = os.path.join(RESULT_DIR, 'eval')

os.makedirs(EVAL_DIR, exist_ok=True)

# --- 2. LẤY DANH SÁCH DỮ LIỆU TEST CHUẨN (Dùng chung hàm với file train) ---
print(">>>> [Hệ thống] Đang phân chia dữ liệu theo logic gốc...")
_, _, _, _, X_test, y_test, actions = get_data_info_by_video_advanced(DATA_PATH)

print(f">>>> [Hệ thống] Đã xác định tập Test chuẩn: {len(X_test)} mẫu.")

# --- 3. ĐÁNH GIÁ MÔ HÌNH ---
print(f">>>> [AI] Đang nạp mô hình từ {BEST_MODEL_PATH}...")
model = tf.keras.models.load_model(BEST_MODEL_PATH)

y_true = y_test
y_pred = []

print(">>>> [AI] Đang tiến hành suy luận (Inference)...")
# Xử lý theo batch để tránh tràn RAM
for i in range(0, len(X_test), 32):
    batch_paths = X_test[i:i+32]
    batch_data = []
    for path in batch_paths:
        data = np.load(path)
        data = interpolate_missing_landmarks(data) # Dùng hàm từ train_v4.py
        batch_data.append(data)
    
    batch_data = np.array(batch_data)
    preds = model.predict(batch_data, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))

# --- 4. XUẤT KẾT QUẢ ---
# Xuất CSV chi tiết
df = pd.DataFrame({
    'File': X_test, 
    'Actual': [actions[i] for i in y_true], 
    'Pred': [actions[i] for i in y_pred]
})
df.to_csv(os.path.join(EVAL_DIR, 'test_eval_results.csv'), index=False)

# Xuất Classification Report
report = classification_report(y_true, y_pred, target_names=actions)
with open(os.path.join(EVAL_DIR, 'classification_report.txt'), 'w') as f:
    f.write(report)
print(report)
