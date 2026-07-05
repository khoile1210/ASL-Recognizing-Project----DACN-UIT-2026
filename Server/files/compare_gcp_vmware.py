import numpy as np

# Load dữ liệu
gcp_data = np.load("gcp_landmark.npy")
vmware_data = np.load("vmware_landmark.npy")

# Tính sai số trung bình (Mean Absolute Error)
mae = np.mean(np.abs(gcp_data - vmware_data))
print(f"Sai số trung bình giữa GCP và VMWare: {mae}")

# Kiểm tra xem có landmark nào bị mất (bằng 0) trên môi trường này mà không mất ở môi trường kia không
gcp_zeros = np.sum(gcp_data == 0)
vmware_zeros = np.sum(vmware_data == 0)
print(f"Số điểm 0 trong GCP: {gcp_zeros}, VMWare: {vmware_zeros}")