import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
import pandas as pd
from tqdm import tqdm

# === 1. ENVIRONMENT & GPU SETUP ===
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Check if GPU is ready as per report
if device.type == 'cuda':
    print(f"Training on GPU: {torch.cuda.get_device_name(0)}")
else:
    print(" Warning: GPU not found, using CPU (Slow).")

# === 2. MODEL ARCHITECTURE (Section 3.2.1) ===
class PhoBERTEmbedding(nn.Module):
    def __init__(self, model_name="vinai/phobert-base"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
    def mean_pooling(self, token_embeddings, attention_mask):
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = self.mean_pooling(outputs.last_hidden_state, attention_mask)
        return embeddings

# === 3. DATASET (Section 3.2.2 & 3.2.5) ===
class VNExpressDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=224):
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        # Instruction prefix already added in preprocessing (File 2)
        # We just ensure it's a string here
        q, p, n = str(item['query']), str(item['positive']), str(item['negative'])
        
        def tokenize(text):
            return self.tokenizer(text, max_length=self.max_length, padding='max_length', 
                                  truncation=True, return_tensors='pt')

        q_enc, p_enc, n_enc = tokenize(q), tokenize(p), tokenize(n)
        
        return {
            'q_ids': q_enc['input_ids'].squeeze(), 'q_mask': q_enc['attention_mask'].squeeze(),
            'p_ids': p_enc['input_ids'].squeeze(), 'p_mask': p_enc['attention_mask'].squeeze(),
            'n_ids': n_enc['input_ids'].squeeze(), 'n_mask': n_enc['attention_mask'].squeeze()
        }

# === 4. LOSS FUNCTION (Section 3.2.4, Eq 5) ===
def modified_infonce_loss(q_emb, p_emb, n_emb, temperature=0.1):
    q_emb, p_emb, n_emb = [nn.functional.normalize(e, p=2, dim=1) for e in [q_emb, p_emb, n_emb]]
    pos_sim = torch.sum(q_emb * p_emb, dim=1) / temperature
    neg_sim = torch.sum(q_emb * n_emb, dim=1) / temperature
    
    # Prob p+ with stability
    exp_pos = torch.exp(pos_sim)
    exp_neg = torch.exp(neg_sim)
    p_plus = exp_pos / (exp_pos + exp_neg + 1e-9)
    
    # Equation 5: -log(p+)(1 - p+)
    loss = -torch.log(p_plus + 1e-9) * (1 - p_plus)
    return loss.mean()

# === 5. TRAINING LOOP WITH FP16 (GPU ACCELERATION) ===
def train_model(train_file):
    # Hyperparameters from Appendix A.2
    BATCH_SIZE = 16 # Increased for RTX 3060
    LR = 1e-5       # Optimized Learning Rate
    EPOCHS = 5     # Sufficient for fine-tuning
    TEMP = 0.1
    SAVE_PATH = "./phobert_final_model"

    model = PhoBERTEmbedding().to(device)
    dataset = VNExpressDataset(train_file, model.tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    
    # Gradient Scaler for FP16 (Mixed Precision) - As mentioned in Report
    scaler = torch.cuda.amp.GradScaler()

    print(f"Starting Training: {EPOCHS} Epochs | Batch {BATCH_SIZE}")
    model.train()

    for epoch in range(EPOCHS):
        loop = tqdm(dataloader, leave=True)
        total_loss = 0
        for batch in loop:
            optimizer.zero_grad()
            
            # Move to device
            q_i, q_m = batch['q_ids'].to(device), batch['q_mask'].to(device)
            p_i, p_m = batch['p_ids'].to(device), batch['p_mask'].to(device)
            n_i, n_m = batch['n_ids'].to(device), batch['n_mask'].to(device)

            # Forward pass with Autocast (FP16)
            with torch.cuda.amp.autocast():
                q_emb = model(q_i, q_m)
                p_emb = model(p_i, p_m)
                n_emb = model(n_i, n_m)
                loss = modified_infonce_loss(q_emb, p_emb, n_emb, temperature=TEMP)

            # Backward pass with Scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} Avg Loss: {total_loss/len(dataloader):.4f}")

    # Save Final Model
    if not os.path.exists(SAVE_PATH): os.makedirs(SAVE_PATH)
    model.bert.save_pretrained(SAVE_PATH)
    model.tokenizer.save_pretrained(SAVE_PATH)
    print(f"Model saved to {SAVE_PATH}")

if __name__ == "__main__":
    if os.path.exists("train_phobert.csv"):
        train_model("train_phobert.csv")
    else:
        print("Error: Run File 2 first to get the CSV!")