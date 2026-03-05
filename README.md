# Sentiment Analysis of Customer Reviews on Tiki

Phân tích cảm xúc tự động từ các đánh giá sản phẩm trên Tiki.vn bằng mô hình PhoBERT.

## 📋 Mục tiêu Dự án

Dự án này phân tích cảm xúc của khách hàng từ các đánh giá sản phẩm trên nền tảng Tiki.vn, giúp doanh nghiệp:
- Hiểu rõ hơn về độ hài lòng của khách hàng
- Phát hiện các vấn đề từ phản hồi tiêu cực
- Đưa ra chiến lược kinh doanh dựa trên phân tích cảm xúc

## 🛠 Công nghệ Sử dụng

- **Mô hình NLP**: PhoBERT (RoBERTa cho tiếng Việt) từ Hugging Face
- **Thư viện chính**: transformers, torch, tkinter, requests, pandas, matplotlib
- **API**: Tiki.vn Review API
- **Giao diện**: Tkinter GUI

## 🚀 Cài đặt và Chạy

### 1. Cài đặt Dependency

```bash
# Clone hoặc tải dự án
cd Sentiment-Analysis-of-Customer-Reviews-on-Tiki-main

# Cài đặt các package cần thiết
pip install -r requirements.txt
```

### 2. Chạy Ứng dụng

**Chạy ứng dụng GUI chính (với giao diện đầy đủ):**
```bash
python test.py
```

**Chạy ứng dụng cũ (phiên bản console):**
```bash
python app.py
```

## 💻 Cách Sử dụng

### Chế độ 1: Phân tích URL sản phẩm
1. Dán link sản phẩm Tiki vào ô "URL sản phẩm"
2. Click nút "Bắt đầu phân tích"
3. Chương trình sẽ:
   - Lấy tất cả các bình luận từ tất cả trang
   - Phân tích cảm xúc mỗi bình luận
   - Hiển thị bảng kết quả và biểu đồ

**Ví dụ URL:**
```
https://tiki.vn/sach-thien-nga-den-tai-ban-2020-p48481763.html?spid=48481764
```

### Chế độ 2: Phân tích bình luận đơn
1. Nhập text bình luận vào ô "Nhập comment"
2. Click nút "Phân tích"
3. Xem kết quả cảm xúc (Positive/Negative/Neutral) và độ tin cậy

## 📊 Các File Chính

| File | Mô tả |
|------|-------|
| `test.py` | **Ứng dụng chính** - GUI hoàn chỉnh với 2 chế độ phân tích |
| `app.py` | Ứng dụng gốc - Phân tích từ URL, lưu vào CSV |
| `debug.py` | Script kiểm thử và debug |
| `analyze_direct.py` | Phân tích trực tiếp không cần GUI |
| `Sentiment-Analysis-of-Customer-Reviews-on-Tiki-main/` | Thư mục gốc dự án |

## 🎯 Các Tính Năng

✅ Phân tích cảm xúc thời gian thực từ URL sản phẩm  
✅ Lấy tất cả bình luận qua pagination (tất cả các trang)  
✅ Phân tích bình luận riêng lẻ mà không cần URL  
✅ Hiển thị biểu đồ tròn (Pie Chart) phân bố cảm xúc  
✅ Xử lý tiếng Việt tối ưu: xóa từ viết tắt, chuẩn hóa text  
✅ Tokenization tự động với max_length=256 (tránh lỗi)  
✅ Timeout xử lý (10 giây) cho các request lâu  
✅ Giao diện Tkinter thân thiện  

## ⚙️ Cấu hình Kỹ thuật

### Mô hình PhoBERT
- **Module**: `wonrax/phobert-base-vietnamese-sentiment`
- **Input**: Các bình luận tiếng Việt
- **Output**: 3 nhãn cảm xúc
  - **POS**: Tích cực (Positive)
  - **NEU**: Trung lập (Neutral)
  - **NEG**: Tiêu cực (Negative)

### Tokenizer
- **Max Length**: 256 tokens (tự động cắt text dài)
- **Truncation**: Enabled
- **Padding**: Auto

### API Endpoint
```
https://tiki.vn/api/v2/reviews?include=comments&product_id={product_id}&page={page}
```

## ⚠️ Lưu Ý quan trọng

1. **Kết nối Internet**: Cần truy cập được Tiki.vn API
2. **Model Download**: Lần đầu chạy sẽ download mô hình PhoBERT (~300MB)
3. **RAM**: Cần ít nhất 4GB RAM để chạy PyTorch + Transformers
4. **Python**: Yêu cầu Python 3.8 trở lên

## 🐛 Debugging

Nếu gặp lỗi:

1. **Lỗi import package**:
   ```bash
   pip install -r requirements.txt --upgrade
   ```

2. **Lỗi timeout**:
   - Kiểm tra kết nối internet
   - Đảm bảo URL sản phẩm hợp lệ

3. **Lỗi model loading**:
   - Đảm bảo đủ dung lượng ổ cứng (~1GB)
   - Kiểm tra kết nối internet cho download model

## 📁 Cấu trúc Thư mục

```
Sentiment-Analysis-of-Customer-Reviews-on-Tiki-main/
├── test.py                          # ⭐ Ứng dụng chính
├── app.py                           # Ứng dụng gốc
├── analyze_direct.py                # Phân tích trực tiếp
├── debug.py                         # Script debug
├── requirements.txt                 # Danh sách dependencies
├── .gitignore                       # Git ignore file
├── data/
│   ├── input/
│   │   └── comment.csv              # Dữ liệu bình luận
│   └── output/
│       └── models/                  # Thư mục lưu mô hình
└── Sentiment-Analysis-of-Customer-Reviews-on-Tiki-main/
    ├── README.md                    # Tài liệu chi tiết
    └── data/                        # Dữ liệu phụ
```

## 👤 Tác giả

Dự án được phát triển như một bài tập trong xử lý ngôn ngữ tự nhiên (NLP).

## 📄 License

MIT License

---

**Để bắt đầu**: Chạy `python test.py` 🚀
