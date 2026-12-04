# Bài thực hành 4: Dịch máy Anh - Việt (PhoMT)

| Bài | Mô hình | File |
|---|---|---|
| 1 | LSTM Encoder-Decoder | `models/lstm.py` |
| 2 | LSTM + Bahdanau attention | `models/lstm_bahdanau.py` |
| 3 | LSTM + Luong attention (general) | `models/lstm_luong.py` |

Cả 3 mô hình: 3 lớp encoder, 3 lớp decoder, hidden size 256, Adam, đánh giá ROUGE-L.

## Cấu trúc thư mục

```
DS210_Lab4/
├── assignment-4.py          # File chạy chính
├── data_utils/
│   ├── __init__.py
│   ├── vocab.py             # Bộ từ vựng
│   └── phomt_dataset.py     # Dataset PhoMT
├── models/
│   ├── __init__.py
│   ├── lstm.py              # Bài 1
│   ├── lstm_bahdanau.py     # Bài 2
│   └── lstm_luong.py        # Bài 3
├── utils/
│   ├── __init__.py
│   └── engine.py            # train(), evaluate()
├── requirements.txt
├── README.md
└── 24520478.txt             # Link GitHub
```

## Chạy trên Kaggle

1. Tạo notebook mới trên Kaggle.
2. Trong **Settings**: chọn **Accelerator** là **GPU T4** và bật **Internet**.
3. Cell 1: tải code, thư viện và dữ liệu.

```python
!git clone https://github.com/ChaclaHien/DS210_Lab4.git /kaggle/working/lab4
%cd /kaggle/working/lab4
!pip install -q rouge-score gdown
!mkdir -p datasets
!gdown 1-eG6FeF-v__rsf77iWurddahXbyjTYh5 -O datasets/small-train.json
!gdown 1hoTd2hFwjSeFThlPm6YpN0NW5ePXS3Jc -O datasets/small-dev.json
!gdown 1_3L25SH1_jaEfOjpmpgnfMik4N3MxSyn -O datasets/small-test.json
!ls -lh datasets
```

4. Cell 2, 3, 4: train từng bài.

```python
!python assignment-4.py 1
```

```python
!python assignment-4.py 2
```

```python
!python assignment-4.py 3
```

Mỗi bài dừng khi điểm dev không tăng sau 5 epoch liên tiếp, sau đó in `Test ROUGE-L`. Mô hình tốt nhất được lưu ở `checkpoints/`.

Nếu train lâu, dùng **Save Version → Save & Run All** để Kaggle chạy nền.

## Chạy trên máy local

Tải [PhoMT](https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb), đặt 3 file `small-*.json` vào thư mục `datasets/`.

```
pip install -r requirements.txt
python assignment-4.py
```
