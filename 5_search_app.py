import pandas as pd
import numpy as np
import torch
import faiss
import pickle
import os
from transformers import AutoModel, AutoTokenizer

# ==========================================
# CONFIGURATION
# ==========================================
DEVICE = 'cpu'
MODEL_PATH = "./phobert_final_model"
INDEX_FILE = "articles_index.faiss"
METADATA_FILE = "articles_metadata.pkl"
MAX_LENGTH = 224

def load_resources():
    """
    Load model, tokenizer, faiss index and metadata.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model path not found: {MODEL_PATH}")
    
    print("[System] Loading PhoBERT model and FAISS index...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModel.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()
    
    index = faiss.read_index(INDEX_FILE)
    with open(METADATA_FILE, 'rb') as f:
        df = pickle.load(f)
        
    return tokenizer, model, index, df

def get_query_embedding(query, tokenizer, model):
    """
    Encode input query into a normalized vector.
    """
    inputs = tokenizer(
        query, 
        return_tensors='pt', 
        padding=True, 
        truncation=True, 
        max_length=MAX_LENGTH
    ).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Mean Pooling
    mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
    sum_embeddings = torch.sum(outputs.last_hidden_state * mask, 1)
    sum_mask = torch.clamp(mask.sum(1), min=1e-9)
    embedding = (sum_embeddings / sum_mask).numpy()
    
    faiss.normalize_L2(embedding)
    return embedding

def run_app():
    """
    Main application loop for semantic search.
    """
    try:
        tokenizer, model, index, df = load_resources()
    except Exception as e:
        print(f"Error loading resources: {e}")
        return

    print("\n" + "="*50)
    print("VNEXPRESS SEMANTIC SEARCH INTERFACE")
    print("="*50)
    
    while True:
        query = input("\nEnter search query (or 'exit' to quit): ")
        if query.lower() == 'exit':
            break
            
        if not query.strip():
            continue

        # 1. Generate embedding for the input query
        q_emb = get_query_embedding(query, tokenizer, model)
        
        # 2. Perform search for Top 5 most similar documents
        distances, indices = index.search(q_emb, 5)
        
        # 3. Display formatted results
        print(f"\nSearch results for: '{query}'")
        print("-" * 50)
        
        for i, idx in enumerate(indices[0]):
            score = distances[0][i]
            # Assumes columns 'query' (title) and 'document' (content) exist in metadata
            title = df.iloc[idx]['query'] 
            category = df.iloc[idx]['category']
            content_snippet = str(df.iloc[idx]['document'])[:200] + "..."
            
            print(f"{i+1}. [{category}] {title}")
            print(f"   Similarity Score: {score:.4f}")
            print(f"   Content: {content_snippet}\n")

if __name__ == "__main__":
    run_app()