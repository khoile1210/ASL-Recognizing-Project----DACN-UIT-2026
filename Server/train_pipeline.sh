#!/bin/bash

# Hiển thị thông báo bắt đầu
echo "Bắt đầu quy trình huấn luyện..."

# Chạy file python thứ nhất
python -u train_asl.py

# Kiểm tra nếu file thứ nhất chạy thành công thì mới chạy file thứ hai
if [ $? -eq 0 ]; then
    echo "====================Train lần đâu hoàn tất==============================="
        echo "====================Tiếp tục train Fine Tunning==============================="
    python -u train_asl_2.py
else
    echo "Lỗi: Train lần đầu gặp sự cố. Dừng quy trình."
    exit 1
fi
echo "Quy trình đã hoàn tất!"