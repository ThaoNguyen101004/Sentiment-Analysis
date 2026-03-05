import pandas as pd
import torch
from transformers import RobertaForSequenceClassification, AutoTokenizer
import warnings
warnings.filterwarnings('ignore')

try:
    print("Step 1: Reading CSV...")
    dataset = pd.read_csv('./data/input/comment.csv')
    print(f"✓ CSV read successfully. Shape: {dataset.shape}")
    print(f"Columns: {dataset.columns.tolist()}")
    print("\nFirst few rows:")
    print(dataset.head())
    
    print("\n\nStep 2: Loading model...")
    model = RobertaForSequenceClassification.from_pretrained("wonrax/phobert-base-vietnamese-sentiment")
    tokenizer = AutoTokenizer.from_pretrained("wonrax/phobert-base-vietnamese-sentiment", use_fast=False)
    print("✓ Model loaded successfully")
    
    print("\n\nStep 3: Testing sentiment analysis...")
    test_text = "tốt"
    input_ids = torch.tensor([tokenizer.encode(test_text)])
    with torch.no_grad():
        out = model(input_ids)
        result = out.logits.softmax(dim=-1).tolist()
    print(f"✓ Test prediction: {result}")
    
    print("\n\n✓ All steps completed successfully!")
    
except Exception as e:
    print(f"\n❌ ERROR: {type(e).__name__}")
    print(f"Message: {str(e)}")
    import traceback
    traceback.print_exc()
