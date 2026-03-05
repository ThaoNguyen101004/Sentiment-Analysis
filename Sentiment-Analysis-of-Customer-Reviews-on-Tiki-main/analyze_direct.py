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
import warnings
warnings.filterwarnings('ignore')

# Function to preprocess comments
def preprocess_comment(comment):
    rep = {"k": "không", "ko": "không", "kh": "không", "đc": "được",
           "dc": "được", "a": "anh", "e": "em", "v": "vậy",
           "vs": "với", "m": "mình", "!":""} 
    rep_ = dict((r"\b{}\b".format(k), v) for k, v in rep.items())
    pattern = re.compile("|".join(rep_.keys()), flags=re.I)
    comment = pattern.sub(lambda m: rep[re.escape(m.group(0)).lower()], comment)
    pattern = r"[?\"'.,!]"
    comment = re.sub(pattern, '', comment)
    return comment

# URL to analyze
url = "https://tiki.vn/may-xay-sinh-to-cam-tay-400ml-elmich-ble9215-p277809791.html?itm_campaign=CTP_YPD_TKA_PLA_UNK_ALL_UNK_UNK_UNK_UNK_X.312089_Y.1894410_Z.4054955_CN.SA-l-May-Xay-Cam-Tay&itm_medium=CPC&itm_source=tiki-ads&spid=277812082"

# Extract product ID and seller ID from URL
match = re.search(r'p(\d+).html.*?spid=(\d+)', url)
if match:
    product_id = match.group(1)
    seller_id = match.group(2)
    print(f"✓ Found product_id: {product_id}, seller_id: {seller_id}")
else:
    print("❌ Error: Could not find product_id in URL.")
    exit(1)

# Initialize list to store comments
list_comment = []

# Fetch reviews from Tiki API
print("\n[1] Fetching reviews from Tiki API...")
api_url = f'https://tiki.vn/api/v2/reviews?include=comments&product_id={product_id}'
headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_11_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/50.0.2661.102 Safari/537.36'}

try:
    result = requests.get(api_url, headers=headers)
    json_data = result.json()
    
    # Get total number of pages and reviews
    last_page = json_data['paging']['last_page']
    total_reviews = json_data['paging']['total']
    print(f"✓ Total reviews: {total_reviews}, Last page: {last_page}")
except Exception as e:
    print(f"❌ Error fetching from API: {e}")
    exit(1)

# Loop through pages to fetch comments
print(f"[2] Fetching comments from {last_page} pages...")
for i in range(1, last_page+1):
    api_url = f'https://tiki.vn/api/v2/reviews?include=comments&product_id={product_id}&page={i}'
    try:
        result = requests.get(api_url, headers=headers)
        json_text = result.text
        list_content = json.loads(json_text)['data']
        for content in list_content:
            comment = content['content'].lower()
            rating = content['rating']
            label = 'nothing'
            if comment:
                if rating > 3:
                    label = 'POS'
                elif rating < 3:
                    label = 'NEG'
                else:
                    label = "NEU"
                comment = re.sub(r'[^\w]', ' ', comment)
                comment = re.sub(' +', ' ', comment)
                comment = preprocess_comment(comment)
                row = [comment, label, rating]
                list_comment.append(row)
    except Exception as e:
        print(f"⚠ Warning: Error fetching page {i}: {e}")
        continue

print(f"✓ Total comments fetched: {len(list_comment)}")

# Create folder if it doesn't exist
output_folder = './data/input/'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Write comments to CSV file
print("\n[3] Writing comments to CSV...")
with open(output_folder + 'comment.csv', 'w', newline='', encoding='utf-8') as comment_csv:
    writer = csv.writer(comment_csv)
    header = ['comment', 'label', 'rate']
    writer.writerow(header)
    for comment in list_comment:
        writer.writerow(comment)
print(f"✓ Comments saved to {output_folder}comment.csv")

# Read comments from CSV
print("\n[4] Reading comments from CSV...")
dataset = pd.read_csv('./data/input/comment.csv')
print(f"✓ Dataset shape: {dataset.shape}")

# Load VnCoreNLP components
print("\n[5] Loading VnCoreNLP...")
save_dir = './data/output'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

try:
    py_vncorenlp.download_model(save_dir=save_dir)
    rdrsegmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=save_dir)
    print("✓ VnCoreNLP loaded")
except Exception as e:
    print(f"⚠ Warning: {e}")

# Segment Vietnamese text
print("\n[6] Segmenting Vietnamese text...")
try:
    dataset_segment = [rdrsegmenter.word_segment(text) for text in dataset['comment']]
    print(f"✓ {len(dataset_segment)} comments segmented")
except Exception as e:
    print(f"⚠ Warning: Using original text due to: {e}")
    dataset_segment = [text.split() for text in dataset['comment']]

# Load sentiment analysis model
print("\n[7] Loading sentiment analysis model...")
try:
    model = RobertaForSequenceClassification.from_pretrained("wonrax/phobert-base-vietnamese-sentiment")
    tokenizer = AutoTokenizer.from_pretrained("wonrax/phobert-base-vietnamese-sentiment", use_fast=False)
    print("✓ Model loaded")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# Initialize variables to store sentiment scores
pos = 0
neu = 0
neg = 0
count = 0

# Analyze sentiment for each comment
print("\n[8] Analyzing sentiment...")
for text in dataset_segment:
    try:
        count += 1
        input_ids = torch.tensor([tokenizer.encode(' '.join(text))])
        with torch.no_grad():
            out = model(input_ids)
            result = out.logits.softmax(dim=-1).tolist()
            neg += result[0][0]
            pos += result[0][1]
            neu += result[0][2]
    except Exception as e:
        print(f"⚠ Warning: Error analyzing comment {count}: {e}")
        continue

print(f"✓ Analyzed {count} comments")

# Calculate average sentiment scores
if count > 0:
    pos_avg = pos / count
    neu_avg = neu / count
    neg_avg = neg / count
else:
    pos_avg = neu_avg = neg_avg = 0

# Display results
print("\n" + "="*50)
print("RESULTS:")
print("="*50)
print(f"Total reviews: {total_reviews}")
print(f"Positive comments: {pos_avg*100:.1f}%")
print(f"Neutral comments: {neu_avg*100:.1f}%")
print(f"Negative comments: {neg_avg*100:.1f}%")
print("="*50)

# Plot sentiment distribution
try:
    labels = ['Positive', 'Neutral', 'Negative']
    sizes = [pos_avg, neu_avg, neg_avg]
    plt.figure(figsize=(8, 6))
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140)
    plt.title('Distribution of Sentiment')
    plt.axis('equal')
    plt.savefig('./data/output/sentiment_chart.png')
    print("\n✓ Chart saved to ./data/output/sentiment_chart.png")
    plt.show()
except Exception as e:
    print(f"\n⚠ Warning: Could not display chart: {e}")

print("\n✓ Analysis completed successfully!")
