import tkinter as tk
from tkinter import messagebox, ttk
import re
import requests
import csv
import os
import pandas as pd
import py_vncorenlp
import json
import torch
from transformers import RobertaForSequenceClassification, AutoTokenizer
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- LOAD MÔ HÌNH MỘT LẦN DUY NHẤT ---
print("📥 Đang tải mô hình PhoBERT (lần đầu tiên sẽ chậm)...")
model = RobertaForSequenceClassification.from_pretrained("wonrax/phobert-base-vietnamese-sentiment")
tokenizer = AutoTokenizer.from_pretrained("wonrax/phobert-base-vietnamese-sentiment", use_fast=False)
print("✅ Mô hình đã sẵn sàng!")

labels_map = {0: "Tiêu cực", 1: "Tích cực", 2: "Trung lập"}

# --- PHẦN XỬ LÝ LOGIC ---

def preprocess_comment(comment):
    rep = {"k": "không", "ko": "không", "kh": "không", "đc": "được",
           "dc": "được", "a": "anh", "e": "em", "v": "vậy",
           "vs": "với", "m": "mình", "!":""}
    rep_ = dict((r"\b{}\b".format(k), v) for k, v in rep.items())
    pattern = re.compile("|".join(rep_.keys()), flags=re.I)
    comment = pattern.sub(lambda m: rep[re.escape(m.group(0)).lower()], comment)
    comment = re.sub(r"[?\"'.,!]", '', comment)
    return comment

def analyze_sentiment(url):
    match = re.search(r'p(\d+).html', url)
    if not match:
        messagebox.showerror("Lỗi", "URL không hợp lệ hoặc không tìm thấy Product ID.")
        return

    product_id = match.group(1)
    print(f"🔍 Lấy bình luận cho product_id: {product_id}")
    
    # Xóa dữ liệu cũ trên bảng
    for item in tree.get_children():
        tree.delete(item)

    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_11_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/50.0.2661.102 Safari/537.36'
    }
    
    # Lấy trang đầu tiên để biết có bao nhiêu trang
    first_url = f'https://tiki.vn/api/v2/reviews?include=comments&product_id={product_id}'
    print(f"📡 Lấy info từ: {first_url}")
    
    try:
        response = requests.get(first_url, headers=headers, timeout=10)
        print(f"📥 Status code: {response.status_code}")
        json_data = response.json()
        
        # In toàn bộ response để debug
        print(f"📊 Response keys: {json_data.keys()}")
        print(f"📄 Response (500 chars): {str(json_data)[:500]}")
        
        # Lấy info paging
        paging_info = json_data.get('paging', {})
        last_page = paging_info.get('last_page', 1)
        total_reviews = paging_info.get('total', 0)
        print(f"📄 Total trang: {last_page}, Tổng reviews: {total_reviews}")
        
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không thể kết nối API: {e}")
        print(f"❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Lấy comments từ tất cả các trang
    list_content = []
    for page_num in range(1, last_page + 1):
        page_url = f'https://tiki.vn/api/v2/reviews?include=comments&product_id={product_id}&page={page_num}'
        print(f"\n🔄 Lấy trang {page_num}: {page_url}")
        try:
            response = requests.get(page_url, headers=headers, timeout=10)
            print(f"   📥 Status: {response.status_code}")
            json_text = response.text
            page_data = json.loads(json_text)
            page_comments = page_data.get('data', [])
            print(f"   ✅ Trang {page_num} có {len(page_comments)} reviews")
            list_content.extend(page_comments)
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi lấy dữ liệu trang {page_num}: {str(e)}")
            print(f"   ❌ Lỗi: {e}")
            break
    
    print(f"\n🎯 Tổng cộng lấy được {len(list_content)} reviews")
    
    if not list_content:
        messagebox.showwarning("Cảnh báo", "Không tìm thấy bình luận nào!\n\nCó thể do:\n- URL không hợp lệ\n- Sản phẩm không có bình luận\n- API Tiki bị thay đổi")
        print("⚠️ Không có bình luận từ API")

    if len(list_content) == 0:
        messagebox.showwarning("Cảnh báo", "Không tìm thấy bình luận nào cho sản phẩm này!")
        print("⚠️ Không có bình luận")
        return

    # Load Model
    # (Đã được load ở trên, không cần load lại)
    
    sentiments = {"NEG": 0, "POS": 0, "NEU": 0}

    for i, content in enumerate(list_content, 1):
        raw_text = content.get('content', '')
        if not raw_text: 
            print(f"⏭️ Bỏ qua bình luận {i} (trống)")
            continue
        
        clean_text = preprocess_comment(raw_text.lower())
        
        # Dự đoán cảm xúc
        tokens = tokenizer(clean_text, max_length=256, truncation=True, return_tensors='pt')
        with torch.no_grad():
            out = model(**tokens)
            probs = out.logits.softmax(dim=-1).tolist()[0]
            max_idx = probs.index(max(probs))
            label_text = labels_map[max_idx]
            
            # Đếm để vẽ biểu đồ
            if max_idx == 0: sentiments["NEG"] += 1
            elif max_idx == 1: sentiments["POS"] += 1
            else: sentiments["NEU"] += 1

        # Chèn vào bảng hiển thị (Treeview) - hiển thị toàn bộ nội dung
        tree.insert("", "end", values=(raw_text, label_text, f"{max(probs)*100:.1f}%"))
        print(f"✔️ Xử lý bình luận {i}: {label_text}")

    print(f"🎉 Phân tích xong! Kết quả: {sentiments}")
    update_chart(sentiments)

def update_chart(sentiments):
    # Vẽ biểu đồ vào giao diện
    fig.clear()
    ax = fig.add_subplot(111)
    labels = ['Tích cực', 'Trung lập', 'Tiêu cực']
    sizes = [sentiments["POS"], sentiments["NEU"], sentiments["NEG"]]
    colors = ['#66ff66', '#ffff66', '#ff6666']
    
    if sum(sizes) > 0:
        ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=colors)
        ax.set_title("Tỷ lệ cảm xúc")
        canvas.draw()

def on_analyze_button_clicked():
    """Wrapper function to get URL from entry and call analyze_sentiment"""
    status_label.config(text="⏳ Đang xử lý...", fg="orange")
    root.update()
    
    url = url_entry.get().strip()
    if not url:
        messagebox.showerror("Lỗi", "Vui lòng nhập URL Tiki!")
        status_label.config(text="❌ Lỗi: Chưa nhập URL", fg="red")
        return
    
    try:
        analyze_sentiment(url)
        status_label.config(text="✅ Phân tích xong!", fg="green")
    except Exception as e:
        status_label.config(text=f"❌ Lỗi: {str(e)[:50]}", fg="red")
        print(f"Lỗi: {e}")
        import traceback
        traceback.print_exc()

def analyze_single_comment():
    """Phân tích một bình luận đơn được nhập vào"""
    comment = comment_input.get("1.0", tk.END).strip()
    if not comment:
        messagebox.showerror("Lỗi", "Vui lòng nhập một bình luận!")
        return
    
    # Sử dụng mô hình toàn cục (đã được tải)
    # Xử lý bình luận
    clean_text = preprocess_comment(comment.lower())
    
    # Dự đoán cảm xúc
    tokens = tokenizer(clean_text, max_length=256, truncation=True, return_tensors='pt')
    with torch.no_grad():
        out = model(**tokens)
        probs = out.logits.softmax(dim=-1).tolist()[0]
        max_idx = probs.index(max(probs))
        label_text = labels_map[max_idx]
        confidence = max(probs) * 100
    
    # Hiển thị kết quả
    result_text = f"Kết quả: {label_text}\nĐộ tin cậy: {confidence:.2f}%"
    result_label.config(text=result_text, fg=["#ff6666", "#66ff66", "#ffff66"][max_idx])
    
    # Cũng hiển thị chi tiết xác suất
    detail_text = f"Tiêu cực: {probs[0]*100:.2f}%\nTích cực: {probs[1]*100:.2f}%\nTrung lập: {probs[2]*100:.2f}%"
    detail_label.config(text=detail_text)

# --- GIAO DIỆN TKINTER ---

root = tk.Tk()
root.title("Hệ thống Phân tích Đánh giá Tiki")
root.geometry("1600x800")

# ===== FRAME 1: Phân tích từ URL Tiki =====
url_frame = tk.LabelFrame(root, text="📱 Phân tích từ URL Tiki", padx=10, pady=10)
url_frame.pack(fill=tk.X, padx=10, pady=5)

tk.Label(url_frame, text="Nhập Link Tiki:").pack(side=tk.LEFT)
url_entry = tk.Entry(url_frame, width=80)
url_entry.pack(side=tk.LEFT, padx=10)
btn_analyze = tk.Button(url_frame, text="Bắt đầu phân tích", command=on_analyze_button_clicked, bg="blue", fg="white")
btn_analyze.pack(side=tk.LEFT)

# Status label
status_label = tk.Label(url_frame, text="", font=("Arial", 10, "bold"), fg="black")
status_label.pack(side=tk.RIGHT, padx=20)

# ===== FRAME 2: Phân tích bình luận đơn =====
comment_frame = tk.LabelFrame(root, text="💬 Phân tích bình luận riêng lẻ", padx=10, pady=10)
comment_frame.pack(fill=tk.X, padx=10, pady=5)

tk.Label(comment_frame, text="Nhập bình luận:").pack(anchor=tk.W)
comment_input = tk.Text(comment_frame, height=3, width=100)
comment_input.pack(pady=5)

btn_analyze_comment = tk.Button(comment_frame, text="Phân tích bình luận này", command=analyze_single_comment, bg="green", fg="white")
btn_analyze_comment.pack(pady=5)

# Frame hiển thị kết quả
result_frame = tk.Frame(comment_frame)
result_frame.pack(fill=tk.X, pady=10)

result_label = tk.Label(result_frame, text="Kết quả sẽ hiển thị ở đây", font=("Arial", 12, "bold"), fg="black")
result_label.pack(anchor=tk.W)

detail_label = tk.Label(result_frame, text="", font=("Arial", 10))
detail_label.pack(anchor=tk.W)

# ===== FRAME 3: Bảng và biểu đồ =====
main_frame = tk.LabelFrame(root, text="📊 Kết quả phân tích từ URL", padx=10, pady=10)
main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

# 1. Bảng hiển thị bình luận (Treeview)
table_frame = tk.Frame(main_frame)
table_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

columns = ("comment", "sentiment", "confidence")
tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=15)
tree.heading("comment", text="Nội dung bình luận")
tree.heading("sentiment", text="Cảm xúc")
tree.heading("confidence", text="Độ tin cậy")
tree.column("comment", width=1400, stretch=tk.YES)
tree.column("sentiment", width=100)
tree.column("confidence", width=100)

# Thêm vertical scrollbar
v_scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=tree.yview)
tree.configure(yscroll=v_scrollbar.set)

# Thêm horizontal scrollbar
h_scrollbar = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=tree.xview)
tree.configure(xscroll=h_scrollbar.set)

# Bố trí với grid
tree.grid(row=0, column=0, sticky='nsew', padx=(0, 0), pady=(0, 0))
v_scrollbar.grid(row=0, column=1, sticky='ns')
h_scrollbar.grid(row=1, column=0, sticky='ew')

table_frame.grid_rowconfigure(0, weight=1)
table_frame.grid_columnconfigure(0, weight=1)

# 2. Khu vực biểu đồ
chart_frame = tk.Frame(main_frame)
chart_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=10)

fig = plt.Figure(figsize=(4, 4), dpi=100)
canvas = FigureCanvasTkAgg(fig, master=chart_frame)
canvas.get_tk_widget().pack()

root.mainloop()