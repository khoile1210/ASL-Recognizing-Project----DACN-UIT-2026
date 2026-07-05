import os

def check_empty_gloss_folders(root_dir):
    """
    CÔNG DỤNG: Quét và in ra các folder gloss không có dữ liệu .npy
    INPUT: Thư mục gốc chứa dữ liệu (data_npy)
    """
    splits = ['train', 'val', 'test']
    empty_folders = []
    total_glosses = 0

    print(f"{'='*50}")
    print(f"BẮT ĐẦU KIỂM TRA DỮ LIỆU TRONG: {root_dir}")
    print(f"{'='*50}")

    if not os.path.exists(root_dir):
        print(f"Lỗi: Thư mục {root_dir} không tồn tại!")
        return

    for split in splits:
        split_path = os.path.join(root_dir, split)
        if not os.path.exists(split_path):
            continue
        
        # Lấy danh sách tất cả các folder gloss (ví dụ: train/sign, train/hello...)
        gloss_folders = [f for f in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, f))]
        
        for gloss in gloss_folders:
            total_glosses += 1
            gloss_path = os.path.join(split_path, gloss)
            
            # Kiểm tra xem trong folder có file .npy nào không
            files = [f for f in os.listdir(gloss_path) if f.endswith('.npy')]
            
            if len(files) == 0:
                # Nếu không có file npy nào, lưu lại đường dẫn dạng split/gloss
                empty_folders.append(f"{split}/{gloss}")

    # --- IN KẾT QUẢ ---
    if empty_folders:
        print(f"Phát hiện {len(empty_folders)} folder rỗng:")
        for folder in sorted(empty_folders):
            print(f"  [!] {folder}")
    else:
        print("--- Tuyệt vời! Không có folder nào rỗng. ---")
    
    print(f"{'='*50}")
    print(f"Tổng số gloss đã kiểm tra: {total_glosses}")
    print(f"{'='*50}")

if __name__ == "__main__":
    # Thay đổi đường dẫn này nếu folder data_npy của bạn nằm ở chỗ khác
    DATA_PATH = './data_npy' 
    check_empty_gloss_folders(DATA_PATH)