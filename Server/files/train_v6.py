import os 
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np 
import tensorflow as tf 
# tf.config.threading.set_intra_op_parallelism_threads(12)
# tf.config.threading.set_inter_op_parallelism_threads(2)
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization, Input, Conv1D, MaxPooling1D, Flatten, TimeDistributed, SpatialDropout1D
from tensorflow.keras.utils import Sequence, to_categorical 
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint, EarlyStopping, ReduceLROnPlateau 
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import train_test_split 
import matplotlib.pyplot as plt 
from sklearn.utils import class_weight
import pandas as pd
from model_params import paramv1 as param

# --- CẤU HÌNH HỆ THỐNG ---
DATA_PATH = param.DATA_PATH
SEQUENCE_LENGTH = param.SEQUENCE_LENGTH
NUM_FEATURES = param.NUM_FEATURES

BATCH_SIZE = param.BATCH_SIZE
EPOCHS = param.EPOCHS
LEARNING_RATE = param.LEARNING_RATE 
RANDOM_SEED = param.RANDOM_SEED

EARLY_STOPPING_PATIENCE = param.EARLY_STOPPING_PATIENCE
REDUCE_LR_PATIENCE = param.REDUCE_LR_PATIENCE
REDUCE_LR_FACTOR = param.REDUCE_LR_FACTOR
MIN_LR = param.MIN_LR

MODEL_NAME = param.MODEL_NAME

RESULT_DIR = param.RESULT_DIR
OLD_MODEL_PATH = param.OLD_MODEL_PATH
MODEL_PATH = param.MODEL_PATH
BEST_MODEL_PATH = param.BEST_MODEL_PATH
TRAINING_RESULT_PATH = param.TRAINING_RESULT_PATH

EPOCH_LOG_FILE = param.EPOCH_LOG_FILE

def interpolate_missing_landmarks(sequence):
    # sequence shape: (30, 681)
    sequence = sequence.copy()
    for i in range(sequence.shape[1]): # Chạy qua từng feature
        feature = sequence[:, i]
        mask = feature == 0
        if not np.any(mask) or np.all(mask):
            continue
        
        indices = np.arange(len(feature))
        # Nội suy tuyến tính bằng Numpy
        feature[mask] = np.interp(indices[mask], indices[~mask], feature[~mask])
        sequence[:, i] = feature
    return sequence

def apply_random_masking(sequence, mask_prob=0.1):
    """
    Xóa ngẫu nhiên một số frame trong chuỗi (gán về 0) với xác suất mask_prob.
    """
    masked_seq = sequence.copy()
    
    # Chọn ngẫu nhiên các chỉ số frame để xóa (ví dụ xóa 2-3 frame trong 30 frame)
    num_frames_to_mask = np.random.randint(1, 4) # Xóa từ 1 đến 3 khung hình
    frames_to_mask = np.random.choice(range(len(sequence)), num_frames_to_mask, replace=False)
    
    for idx in frames_to_mask:
        # Nếu rơi vào xác suất mask_prob thì mới thực hiện xóa
        if np.random.rand() < mask_prob:
            masked_seq[idx, :] = 0
            
    return masked_seq

def get_class_weights(y_train, actions):
    """
    Tính toán trọng số cho từng lớp dựa trên số lượng mẫu.
    Lớp ít mẫu sẽ có trọng số cao hơn.
    """
    # Tính toán trọng số cân bằng
    weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    
    # Chuyển thành dictionary để Keras có thể hiểu
    class_weight_dict = {i: weights[i] for i in range(len(actions))}
    
    # In ra kiểm tra các lớp bị mất cân bằng nhất
    print("\n>>> Trọng số lớp (Top 5 trọng số cao nhất - Lớp hiếm):")
    sorted_weights = sorted(class_weight_dict.items(), key=lambda x: x[1], reverse=True)
    for i, w in sorted_weights[:5]:
        print(f"Action: {actions[i]:<15} | Weight: {w:.4f}")

    return class_weight_dict

def flip_681_features(sequence):
    """
    Lật ngang dữ liệu 681 chiều.
    Xử lý: Lật tọa độ X, Đảo dấu vận tốc/gia tốc trục X, Hoán đổi tay Trái-Phải.
    """
    flipped_seq = sequence.copy()
    
    # Chia nhỏ 681 thành 3 khối (227 - 227 - 227)
    pos = flipped_seq[:, :227]
    vel = flipped_seq[:, 227:454]
    acc = flipped_seq[:, 454:]

    def process_block(block, is_coords=True):
        # p(99), l(63), r(63), c(2)
        p = block[:, :99].reshape(-1, 33, 3)
        l = block[:, 99:162].reshape(-1, 21, 3)
        r = block[:, 162:225].reshape(-1, 21, 3)
        c = block[:, 225:]

        if is_coords:
            p[:, :, 0] = 1.0 - p[:, :, 0]
            l[:, :, 0] = 1.0 - l[:, :, 0]
            r[:, :, 0] = 1.0 - r[:, :, 0]
        else:
            # Vận tốc/Gia tốc trục X đảo chiều
            p[:, :, 0] = -p[:, :, 0]
            l[:, :, 0] = -l[:, :, 0]
            r[:, :, 0] = -r[:, :, 0]

        # Hoán đổi tay Trái <-> Phải
        new_l, new_r = r.copy(), l.copy()
        new_c = c[:, [1, 0]] 

        return np.concatenate([
            p.reshape(-1, 99), 
            new_l.reshape(-1, 63), 
            new_r.reshape(-1, 63), 
            new_c
        ], axis=1)

    return np.concatenate([
        process_block(pos, True), 
        process_block(vel, False), 
        process_block(acc, False)
    ], axis=1)

def get_data_info_by_video_advanced(data_path, train_size=0.7, val_size=0.15, test_size=0.15):
    train_base = os.path.join(data_path, 'train')
    actions = sorted([d for d in os.listdir(train_base) if os.path.isdir(os.path.join(train_base, d))])
    label_map = {label: num for num, label in enumerate(actions)}

    train_f, val_f, test_f = [], [], []
    train_l, val_l, test_l = [], [], []

    for action in actions:
        all_paths = []
        for split in ['train', 'val', 'test']:
            path = os.path.join(data_path, split, action)
            if os.path.exists(path):
                all_paths.extend([os.path.join(path, f) for f in os.listdir(path) if f.endswith('.npy')])

        groups = {}
        for f_path in all_paths:
            f_name = os.path.basename(f_path)
            # Ví dụ: '220_0_s0.npy' -> '220_0'
            video_id = f_name.rsplit('_s', 1)[0]
            
            if video_id not in groups:
                groups[video_id] = []
            groups[video_id].append(f_path)

        v_ids = list(groups.keys()) # action's path

        v_train_val, v_test = train_test_split(v_ids, test_size=test_size, random_state=RANDOM_SEED)
        
        rel_val_ratio = val_size / (train_size + val_size)
        v_train, v_val = train_test_split(v_train_val, test_size=rel_val_ratio, random_state=RANDOM_SEED)

        def append_to_set(v_list, f_set, l_set):
            for vid in v_list:
                f_set.extend(groups[vid])
                l_set.extend([label_map[action]] * len(groups[vid]))

        append_to_set(v_train, train_f, train_l)
        append_to_set(v_val, val_f, val_l)
        append_to_set(v_test, test_f, test_l)

    return (np.array(train_f), np.array(train_l), 
            np.array(val_f), np.array(val_l), 
            np.array(test_f), np.array(test_l), actions)

def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))

    # Biểu đồ Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend(loc='lower right')
    plt.grid(True)

    # Biểu đồ Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend(loc='upper right')
    plt.grid(True)

    plt.savefig(TRAINING_RESULT_PATH) # Lưu biểu đồ thành file ảnh
    #plt.show()

# --- DATA GENERATOR ---
class ASLDataGenerator(Sequence):
    def __init__(self, file_paths, labels, batch_size, n_classes, shuffle=True, augment=False):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.augment = augment
        
        # --- KỸ THUẬT VIRTUAL EXPANSION ---
        self.n_samples = len(self.file_paths)
        # Nếu augment=True, số lượng mẫu ảo sẽ gấp 3 lần (Gốc + Flip + Mask)
        self.multiplier = 2 if self.augment else 1 
        self.total_virtual_samples = self.n_samples * self.multiplier
        
        self.on_epoch_end() 

    def __len__(self):
        # Số lượng batch giờ đây tính trên tổng data Ảo
        return int(np.floor(self.total_virtual_samples / self.batch_size))

    def __getitem__(self, index):
        # Lấy ra danh sách index ảo cho batch hiện tại (Luôn đúng bằng batch_size)
        virtual_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]

        X, y = [], []
        for v_idx in virtual_indexes:
            # Dùng phép chia lấy dư để tìm ra file thực tế trên ổ cứng
            real_idx = v_idx % self.n_samples
            
            # Dùng phép chia lấy nguyên để biết phải áp dụng hiệu ứng gì
            # 0: Gốc, 1: Flip, 2: Mask
            aug_type = v_idx // self.n_samples 

            data = np.load(self.file_paths[real_idx])
            data = interpolate_missing_landmarks(data)

            # Áp dụng Augment tương ứng (Chỉ áp dụng 1 hiệu ứng duy nhất cho mỗi data ảo)
            if self.augment:
                if aug_type == 1:
                    data = flip_681_features(data)
                # elif aug_type == 2:
                #     data = apply_random_masking(data)
                # Nếu aug_type == 0 thì là data gốc, không làm gì cả.

            X.append(data)
            y.append(self.labels[real_idx])

        return np.array(X), to_categorical(np.array(y), num_classes=self.n_classes)

    def on_epoch_end(self):
        # Xáo trộn danh sách index Ảo sau mỗi epoch
        self.indexes = np.arange(self.total_virtual_samples)
        if self.shuffle:
            np.random.shuffle(self.indexes)
# class ASLDataGenerator(Sequence):
#     def __init__(self, file_paths, labels, batch_size, n_classes, shuffle=True, augment=False):
#         self.file_paths = file_paths
#         self.labels = labels
#         self.batch_size = batch_size
#         self.n_classes = n_classes
#         self.shuffle = shuffle
#         self.augment = augment
#         self.on_epoch_end() 

#     def __len__(self):
#         return int(np.floor(len(self.file_paths) / self.batch_size))

#     def __getitem__(self, index):
#         indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
#         batch_files = [self.file_paths[k] for k in indexes]
#         batch_labels = [self.labels[k] for k in indexes]

#         X, y = [], []
#         for i in range(len(batch_files)):
#             data = np.load(batch_files[i])
#             data = interpolate_missing_landmarks(data)

#             X.append(data)
#             y.append(batch_labels[i])
            
#             if self.augment:
#                 flipped_data = flip_681_features(data)
#                 X.append(flipped_data)
#                 y.append(batch_labels[i])

#                 masked_data = apply_random_masking(data)
#                 X.append(masked_data)
#                 y.append(batch_labels[i])

#         return np.array(X), to_categorical(np.array(y), num_classes=self.n_classes)

#     def on_epoch_end(self):
#         self.indexes = np.arange(len(self.file_paths))
#         if self.shuffle:
#             np.random.shuffle(self.indexes)

def create_tf_dataset(generator, num_classes):
    dataset = tf.data.Dataset.from_generator(
        lambda: generator,
        output_signature=(
            tf.TensorSpec(shape=(None, SEQUENCE_LENGTH, NUM_FEATURES), dtype=tf.float32),
            tf.TensorSpec(shape=(None, num_classes), dtype=tf.float32)
        )
    )
    
    dataset = dataset.repeat() # Cần thiết cho model.fit nếu dùng generator
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset            

# --- KIẾN TRÚC MÔ HÌNH ---
def build_cnn_lstm_model(n_classes):
    reg = l2(1e-4)
    model = Sequential([

        Input(shape=(SEQUENCE_LENGTH, NUM_FEATURES)), 

        BatchNormalization(),

        Conv1D(filters=64, kernel_size=3, activation='relu', padding='same', kernel_regularizer=reg),
        BatchNormalization(),
        MaxPooling1D(pool_size=2), 

        SpatialDropout1D(0.5),

        Conv1D(filters=128, kernel_size=3, activation='relu', padding='same', kernel_regularizer=reg),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        SpatialDropout1D(0.4),

        Bidirectional(LSTM(128, return_sequences=True, activation='tanh')),
        Dropout(0.3),

        Bidirectional(LSTM(64, return_sequences=False, activation='tanh')),
        Dropout(0.3),

        Dense(64, activation='relu', kernel_regularizer=reg),
        BatchNormalization(),
        Dropout(0.2),

        Dense(32, activation='relu', kernel_regularizer=reg),

        Dense(n_classes, activation='softmax')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='categorical_crossentropy', metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
    return model

# --- QUY TRÌNH CHÍNH ---
def get_data_info(data_path):
    file_paths, labels = [], []
    train_base = os.path.join(data_path, 'train')
    actions = sorted([d for d in os.listdir(train_base) if os.path.isdir(os.path.join(train_base, d))])
    label_map = {label: num for num, label in enumerate(actions)}

    for split in ['train', 'val', 'test']:
        path = os.path.join(data_path, split)
        if not os.path.exists(path): continue
        for action in actions:
            action_dir = os.path.join(path, action)
            if not os.path.exists(action_dir): continue
            for file in os.listdir(action_dir):
                if file.endswith(".npy"):
                    file_paths.append(os.path.join(action_dir, file))
                    labels.append(label_map[action])
    return np.array(file_paths), np.array(labels), actions

if __name__ == "__main__":
    if not os.path.exists(RESULT_DIR):
        os.makedirs(RESULT_DIR)
    # 1. Load danh sách file
    X_train, y_train, X_val, y_val, X_test, y_test, actions = get_data_info_by_video_advanced(DATA_PATH)
    num_classes = len(actions)

    # 3. Tạo Generator (Chỉ augment cho tập Train)
    train_gen = ASLDataGenerator(X_train, y_train, BATCH_SIZE, num_classes, augment=True)
    val_gen   = ASLDataGenerator(X_val, y_val, BATCH_SIZE, num_classes, augment=False)
    test_gen  = ASLDataGenerator(X_test, y_test, BATCH_SIZE, num_classes, shuffle=False)

    # Bọc vào tf.data.Dataset
    train_ds = create_tf_dataset(train_gen, num_classes)
    val_ds   = create_tf_dataset(val_gen, num_classes)

    # Tính toán số bước mỗi epoch (vì dùng .repeat() nên phải chỉ định rõ)
    steps_per_epoch = len(train_gen)
    validation_steps = len(val_gen)

    class_weight_dict = get_class_weights(y_train, actions)
    # 4. Build & Train

    if OLD_MODEL_PATH != '' and os.path.exists(OLD_MODEL_PATH):
        model = tf.keras.models.load_model(OLD_MODEL_PATH)
        model.optimizer.learning_rate = LEARNING_RATE
        print("Tìm thấy model, tiến hành Fine-Tunning!")
    else:
        model = build_cnn_lstm_model(num_classes)
        print("Bắt đầu train model mới")
    

    callbacks = [
        CSVLogger(EPOCH_LOG_FILE),
        ModelCheckpoint(BEST_MODEL_PATH, monitor='val_loss', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=REDUCE_LR_FACTOR, patience=REDUCE_LR_PATIENCE, min_lr=MIN_LR, verbose=1)
    ]

    # history = model.fit(
    #     train_gen,
    #     validation_data=val_gen,
    #     epochs=EPOCHS,
    #     callbacks=callbacks,
    #     class_weight=class_weight_dict,
    #     shuffle=False
    #     )

    history = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight_dict,
        shuffle=False
    )
    model.save(MODEL_PATH)
    # 5. Đánh giá cuối cùng
    print("\n>>> Đánh giá trên tập Test độc lập:")
    model.evaluate(test_gen)