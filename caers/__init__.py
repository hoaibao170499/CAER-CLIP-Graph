"""CAER-S: nhận diện cảm xúc single-label (7 lớp) có ngữ cảnh.

Loss: cross-entropy (caers.losses). Metric: accuracy, precision, recall, F1 (caers.metrics).
"""

# Thứ tự alphabet = thứ tự thư mục gốc của CAER-S (cũng là thứ tự torchvision ImageFolder gán nhãn).
# Phải khớp với cách mã hóa nhãn 0..6 trong dữ liệu đã tiền xử lý.
CAERS_CATEGORIES = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
