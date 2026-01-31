import pandas as pd
import numpy as np
import torch
import faiss
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
DEVICE = 'cpu'
ORIGINAL_MODEL_NAME = "vinai/phobert-base"
TRAINED_MODEL_PATH = "./phobert_final_model"
TEST_DATA_PATH = "test_phobert.csv"
MAX_LENGTH = 224
BATCH_SIZE = 16

def get_embeddings_live(model, tokenizer, text_list):
    """
    Computes embeddings from scratch for a given model and list of texts.
    """
    all_embeddings = []
    for i in range(0, len(text_list), BATCH_SIZE):
        batch_texts = [str(t) for t in text_list[i : i + BATCH_SIZE]]
        inputs = tokenizer(
            batch_texts, 
            return_tensors='pt', 
            padding=True, 
            truncation=True, 
            max_length=MAX_LENGTH
        ).to(DEVICE)
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Mean Pooling implementation
        mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, 1)
        sum_mask = torch.clamp(mask.sum(1), min=1e-9)
        all_embeddings.append((sum_embeddings / sum_mask).numpy())
        
    return np.vstack(all_embeddings).astype('float32')

def run_full_evaluation(model_path_or_name, label):
    """
    Full pipeline: Load model -> Compute embeddings -> Index -> Search -> Metrics.
    """
    print(f"\n[System] Starting full evaluation for: {label}")
    
    # Load Model and Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_name)
    model = AutoModel.from_pretrained(model_path_or_name).to(DEVICE)
    model.eval()
    
    # Load Test Data
    df = pd.read_csv(TEST_DATA_PATH)
    queries = df['query'].tolist()
    documents = df['positive'].tolist()
    
    # 1. Compute Embeddings from scratch
    print(f"  - Encoding {len(queries)} queries...")
    q_embs = get_embeddings_live(model, tokenizer, queries)
    print(f"  - Encoding {len(documents)} documents...")
    d_embs = get_embeddings_live(model, tokenizer, documents)
    
    # 2. Normalize
    faiss.normalize_L2(q_embs)
    faiss.normalize_L2(d_embs)
    
    # 3. Build Temporary FAISS Index
    dimension = d_embs.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(d_embs)
    
    # 4. Search (Top 10)
    distances, indices = index.search(q_embs, 10)
    
    # 5. Calculate Metrics
    precisions, acc1, acc5 = [], 0, 0
    for i in range(len(queries)):
        # Correct document for query i is at index i in the document list
        ranks = np.where(indices[i] == i)[0]
        if len(ranks) > 0:
            rank = ranks[0] + 1
            precisions.append(1.0 / rank)
            if rank <= 1: acc1 += 1
            if rank <= 5: acc5 += 1
        else:
            precisions.append(0)
            
    return np.mean(precisions), (acc1/len(queries)), (acc5/len(queries))

if __name__ == "__main__":
    # Evaluate Original Model from scratch
    mAP_o, a1_o, a5_o = run_full_evaluation(ORIGINAL_MODEL_NAME, "Original PhoBERT")
    
    # Evaluate Fine-tuned Model from scratch
    mAP_t, a1_t, a5_t = run_full_evaluation(TRAINED_MODEL_PATH, "Fine-tuned PhoBERT")
    
    # Comparison Table
    results = {
        "Metric": ["mAP", "Accuracy @ 1", "Accuracy @ 5"],
        "Original": [f"{mAP_o:.4f}", f"{a1_o*100:.2f}%", f"{a5_o*100:.2f}%"],
        "Fine-tuned": [f"{mAP_t:.4f}", f"{a1_t*100:.2f}%", f"{a5_t*100:.2f}%"],
        "Gain": [f"+{mAP_t-mAP_o:.4f}", f"+{(a1_t-a1_o)*100:.2f}%", f"+{(a5_t-a5_o)*100:.2f}%"]
    }
    
    df_results = pd.DataFrame(results)
    print("\n" + "="*60)
    print("FINAL COMPARATIVE ANALYSIS (FROM SCRATCH)")
    print("="*60)
    print(df_results.to_string(index=False))
    print("="*60)