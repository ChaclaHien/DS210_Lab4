# Bài thực hành 4: Dịch máy Anh - Việt (PhoMT)

- Bài 1: LSTM Encoder-Decoder
- Bài 2: LSTM + Bahdanau attention
- Bài 3: LSTM + Luong attention (general)

Cả 3 mô hình: 3 lớp encoder, 3 lớp decoder, hidden size 256, Adam, đánh giá ROUGE-L.

## Chạy

Tải [PhoMT](https://drive.google.com/drive/folders/186OAOuSEYEDVcry7WP5UBdqECXo26QAb) và đặt `small-train.json`, `small-dev.json`, `small-test.json` vào thư mục `datasets/`.

```
pip install -r requirements.txt
python assignment-4.py
python assignment-4.py 2
```
