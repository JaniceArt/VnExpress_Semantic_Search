import pandas as pd
import numpy as np
import torch
import faiss
import pickle
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


# ==========================================
# CONFIGURATION & HYPERPARAMETERS
# ==========================================
# Force device to CPU for stability
DEVICE = 'cpu'
MODEL_PATH = "./phobert_final_model"
DATA_PATH = "train_phobert.csv"
OUTPUT_INDEX_FILE = "articles_index.faiss"
OUTPUT_METADATA_FILE = "articles_metadata.pkl"
MAX_LENGTH = 224
BATCH_SIZE = 16

# ==========================================
# MODEL INITIALIZATION
# ==========================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModel.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

def compute_embeddings(text_list):
    """
    Computes mean-pooled embeddings for a list of texts using PhoBERT on CPU.
    Processes data in batches to optimize resource usage.
    """
    all_embeddings = []
    
    for i in tqdm(range(0, len(text_list), BATCH_SIZE), desc="Encoding Documents on CPU"):
        batch_texts = text_list[i : i + BATCH_SIZE]
        
        # Ensure all elements are treated as strings
        batch_texts = [str(t) for t in batch_texts]
        
        inputs = tokenizer(
            batch_texts, 
            return_tensors='pt', 
            padding=True, 
            truncation=True, 
            max_length=MAX_LENGTH
        ).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Mean Pooling strategy
        attention_mask = inputs['attention_mask']
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        
        batch_embeddings = (sum_embeddings / sum_mask).numpy()
        all_embeddings.append(batch_embeddings)
        
    return np.vstack(all_embeddings).astype('float32')

def build_faiss_index():
    """
    Loads data from vnexpress_raw.csv and builds a FAISS index.
    Matches the 'document' column produced by the crawler script.
    """
    try:
        # Load the dataset
        df = pd.read_csv(DATA_PATH)
        
        # Access the 'document' column to match the original crawler output
        if 'document' in df.columns:
            documents = df['document'].tolist()
        else:
            print(f"Error: Column 'document' not found in {DATA_PATH}.")
            return
            
    except Exception as e:
        print(f"Error loading {DATA_PATH}: {e}")
        return

    # Generate vector representations
    embeddings = compute_embeddings(documents)
    
    # L2 Normalization for Cosine Similarity support
    faiss.normalize_L2(embeddings)
    
    # Initialize FAISS CPU Index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    
    # Add vectors to the index structure
    index.add(embeddings)
    
    # Save Index and Metadata to disk
    faiss.write_index(index, OUTPUT_INDEX_FILE)
    with open(OUTPUT_METADATA_FILE, 'wb') as f:
        pickle.dump(df, f)
    
    print(f"Indexing complete. Saved to {OUTPUT_INDEX_FILE} and {OUTPUT_METADATA_FILE}")

if __name__ == "__main__":
    build_faiss_index()