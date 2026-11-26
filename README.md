# 🤖 Chatbot Phân tích Sắc thái & Cảm xúc Tiếng Việt (PhoBERT Multi-Task)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-ee4c2c?logo=pytorch)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Model](https://img.shields.io/badge/Backbone-PhoBERT--base-green)

Hệ thống Chatbot thông minh sử dụng kiến trúc **Học đa nhiệm (Multi-Task Learning)** trên nền mô hình ngôn ngữ tiền huấn luyện **PhoBERT** (`vinai/phobert-base`), có khả năng đọc hiểu ngữ cảnh và nhận diện đồng thời **Sắc thái (Sentiment)** và **Cảm xúc (Emotion)** từ văn bản tiếng Việt theo thời gian thực.

---

## ✨ Tính năng nổi bật

* **Phân tích đa nhiệm (Multi-Task Classification):** Một mô hình duy nhất dự đoán song song 2 đầu ra độc lập:
  * **5 mức độ Sắc thái:** `Rất tiêu cực`, `Tiêu cực`, `Trung tính`, `Tích cực`, `Rất tích cực`.
  * **5 nhóm Cảm xúc:** `Hạnh phúc`, `Buồn bã`, `Sợ hãi`, `Tức giận`, `Ngạc nhiên`.
* **Hiểu sâu ngữ cảnh tiếng Việt:** Sử dụng PhoBERT khắc phục triệt để nhược điểm sai câu phủ định và từ lóng của các mô hình Bag-of-Words truyền thống.
* **Tối ưu hóa huấn luyện:** Tích hợp hàm mất mát kết hợp (*Joint Loss*), bộ tối ưu **AdamW**, **Linear Warmup Scheduler**, **Dropout (0.3)**, **Gradient Clipping** và **Early Stopping**.
* **Giao diện tương tác trực quan:** Ứng dụng Desktop (Tkinter) tích hợp bộ lọc đầu vào (*Input Guardrail*) giúp chặn chuỗi rỗng, ký tự rác và sinh câu phản hồi tự động theo sắc thái.

---

## 📊 Kết quả thực nghiệm

Mô hình được huấn luyện và kiểm thử trên tập dữ liệu **6.000 mẫu câu tiếng Việt** gán nhãn kép (tỷ lệ Train/Val: `80% / 20%`):

| Tác vụ | Số lớp | Backbone | Best Validation Accuracy |
| :--- | :---: | :---: | :---: |
| **Phân loại Sắc thái (Sentiment)** | 5 | `vinai/phobert-base` | **93.0%** |
| **Phân loại Cảm xúc (Emotion)** | 5 | `vinai/phobert-base` | **93.0%** |

![Biểu đồ quá trình huấn luyện](SA/img_graph/training_history.png)

---

## 📂 Cấu trúc thư mục

```text
├── .gitattributes                # Cấu hình Git LFS theo dõi file trọng số mô hình
└── SA/
    ├── Code/
    │   └── GUI.py                # Giao diện Chatbot Tkinter & bộ lọc đầu vào
    ├── Data/
    │   └── intent/
    │       ├── dataset_vi_raw.json   # Tập dữ liệu tiếng Việt thô ban đầu
    │       └── dataset_vi.json       # Tập dữ liệu 6.000 câu đã chuẩn hóa
    ├── DOTA/
    │   ├── config.py             # Cấu hình siêu tham số, nhãn và câu phản hồi
    │   ├── data_builder.py       # Script tiền xử lý & chuẩn hóa dữ liệu
    │   ├── train_bert.py         # Kiến trúc MultiTaskBertModel & kịch bản huấn luyện
    │   ├── evaluate.py           # Đánh giá Accuracy, Precision, Recall, F1 & Confusion Matrix
    │   ├── predict_bert.py       # Module suy luận (Inference Engine)
    │   ├── interactive_test.py   # Kiểm thử nhanh mô hình qua Terminal
    │   └── Model/
    │       ├── BertSentiment/    # Trọng số mô hình tốt nhất (pytorch_model.bin) & Tokenizer
    │       └── training_history.json
    ├── images/                   # Tài nguyên icon & hình nền cho GUI
    ├── img_graph/                # Biểu đồ Loss & Accuracy sau khi train
    └── requiments.txt            # Danh sách thư viện cần thiết
```

---

## ⚙️ Cài đặt môi trường

### 1. Clone repository (Kèm Git LFS để tải trọng số mô hình)
Vì file trọng số mô hình có dung lượng lớn và được lưu bằng Git LFS, bạn cần cài đặt [Git LFS](https://git-lfs.com/) trước khi clone:

```bash
git lfs install
git clone https://github.com/lvhung045-coder/<TEN_REPO_CUA_BAN>.git
cd <TEN_REPO_CUA_BAN>/SA
```

### 2. Tạo môi trường ảo & cài đặt thư viện
```bash
python -m venv .venv
# Kích hoạt môi trường ảo (Windows):
.venv\Scripts\activate

# Cài đặt thư viện
pip install -r requiments.txt
pip install scikit-learn matplotlib
```

---

## 🚀 Hướng dẫn sử dụng

*(Đảm bảo bạn đang đứng tại thư mục `SA/`)*

### 1. Chạy giao diện Chatbot (GUI)
```bash
python Code/GUI.py
```

### 2. Kiểm thử nhanh qua Terminal
```bash
python DOTA/interactive_test.py
```

### 3. Quy trình tự huấn luyện & đánh giá lại mô hình (Tùy chọn)
Nếu bạn cập nhật thêm dữ liệu vào `Data/intent/dataset_vi_raw.json`, chạy lần lượt 3 lệnh sau:

```bash
# Bước 1: Chuẩn hóa dữ liệu
python DOTA/data_builder.py

# Bước 2: Huấn luyện lại mô hình PhoBERT Multi-Task
python DOTA/train_bert.py

# Bước 3: Đánh giá chỉ số Precision, Recall, F1-Score
python DOTA/evaluate.py
```

---

## 👤 Tác giả

* **Lý Việt Hùng** — [@lvhung045-coder](https://github.com/lvhung045-coder)
