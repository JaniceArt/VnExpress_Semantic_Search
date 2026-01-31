import os
import re
import random

# STEP 1: FIX ENVIRONMENT FIRST
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
random.seed(42)

# STEP 2: IMPORT TORCH BEFORE TRANSFORMERS (CRITICAL)
try:
    import torch
    print(f"PyTorch loaded successfully. Version: {torch.__version__}")
except ImportError as e:
    print(f"Error loading PyTorch: {e}")

# STEP 3: NOW IMPORT THE REST
import pandas as pd
from tqdm import tqdm
from pyvi import ViTokenizer
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer # Imported AFTER torch

# =========================================================
# 1. TEXT PROCESSING PIPELINE
# =========================================================

# Global tokenizer for chunking
print("Loading PhoBERT tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
except Exception as e:
    print(f"Error loading tokenizer: {e}")

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Noise Removal
    text = re.sub(r'<.*?>', '', text) 
    text = re.sub(r'[^\w\s.,?!-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 3. Word Segmentation (pyvi)
    try:
        text = ViTokenizer.tokenize(text)
    except:
        pass
    return text

def split_into_chunks(text, max_tokens=250):
    if not isinstance(text, str): 
        return []
    sentences = text.split('. ')
    chunks, current_chunk = [], []
    current_length = 0
    
    for sent in sentences:
        token_len = len(tokenizer.encode(sent, add_special_tokens=False))
        if current_length + token_len > max_tokens:
            if current_chunk:
                chunks.append('. '.join(current_chunk))
            current_chunk, current_length = [sent], token_len
        else:
            current_chunk.append(sent)
            current_length += token_len
    if current_chunk:
        chunks.append('. '.join(current_chunk))
    return chunks

# =========================================================
# 2. MAIN DATA GENERATION FUNCTION
# =========================================================
def create_phobert_data():
    input_file = "vnexpress_raw.csv"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    print(f"Reading data...")
    df = pd.read_csv(input_file)
    df.dropna(subset=['query', 'document'], inplace=True)
    category_groups = df.groupby('category')['document'].apply(list).to_dict()
    
    training_triplets = []
    print("Generating triplets...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        raw_title, raw_content, category = row['query'], row['document'], row['category']
        
        clean_title = preprocess_text(raw_title)
        clean_content = preprocess_text(raw_content)
        
        if not clean_title.strip() or not clean_content.strip():
            continue
            
        query_text = f"< query | > {clean_title}"
        positive_candidates = []
        
        # Check content length and chunk if needed
        content_len = len(tokenizer.encode(clean_content, add_special_tokens=False))
        if content_len <= 256:
            positive_candidates.append(clean_content)
        else:
            chunks = split_into_chunks(clean_content, max_tokens=220)
            positive_candidates.extend([c for c in chunks if len(tokenizer.encode(c, add_special_tokens=False)) > 10])
        
        # Hard Negative Mining
        possible_negatives = category_groups.get(category, [])
        valid_negatives = [doc for doc in possible_negatives if doc != raw_content]
        if not valid_negatives:
            valid_negatives = df['document'].tolist()
            
        for pos_doc in positive_candidates:
            raw_neg = random.choice(valid_negatives)
            clean_neg = preprocess_text(raw_neg)
            if clean_neg.strip():
                training_triplets.append({
                    'query': query_text,
                    'positive': pos_doc,
                    'negative': clean_neg
                })

    print("Saving to CSV...")
    final_df = pd.DataFrame(training_triplets).drop_duplicates(subset=['query', 'positive'])
    train_df, test_df = train_test_split(final_df, test_size=0.1, random_state=42)
    
    train_df.to_csv("train_phobert.csv", index=False)
    test_df.to_csv("test_phobert.csv", index=False)
    print("Done!")

if __name__ == "__main__":
    for f in ["train_phobert.csv", "test_phobert.csv"]:
        if os.path.exists(f): os.remove(f)
    create_phobert_data()