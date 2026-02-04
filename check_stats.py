import pandas as pd
import os

# Set encoding for reading files
ENCODING = 'utf-8'

def check_dataset_statistics():
    raw_file = "vnexpress_raw.csv"
    train_file = "train_phobert.csv"
    test_file = "test_phobert.csv"

    print("\n" + "="*50)
    print("DATASET STATISTICS REPORT")
    print("="*50)

    # 1. RAW DATA STATS
    if os.path.exists(raw_file):
        df_raw = pd.read_csv(raw_file, encoding=ENCODING)
        total_articles = len(df_raw)
        
        print(f"\n[1] RAW DATA (from {raw_file})")
        print(f"Total articles crawled: {total_articles}")
        
        # Category distribution
        print("\nDistribution by Category:")
        cat_counts = df_raw['category'].value_counts()
        for cat, count in cat_counts.items():
            percentage = (count / total_articles) * 100
            print(f" - {cat}: {count} articles ({percentage:.2f}%)")
            
        # Length Statistics (Word count)
        df_raw['title_len'] = df_raw['query'].astype(str).apply(lambda x: len(x.split()))
        df_raw['content_len'] = df_raw['document'].astype(str).apply(lambda x: len(x.split()))
        
        print("\nText Length Statistics (Words):")
        print(f" - Average Title length: {df_raw['title_len'].mean():.1f} words")
        print(f" - Average Content length: {df_raw['content_len'].mean():.1f} words")
        print(f" - Max Content length: {df_raw['content_len'].max()} words")
    else:
        print(f"Warning: {raw_file} not found!")

    # 2. PROCESSED TRIPLET STATS
    print("\n" + "-"*50)
    print("[2] PROCESSED TRIPLETS FOR TRAINING")
    
    if os.path.exists(train_file) and os.path.exists(test_file):
        df_train = pd.read_csv(train_file, encoding=ENCODING)
        df_test = pd.read_csv(test_file, encoding=ENCODING)
        
        total_triplets = len(df_train) + len(df_test)
        print(f"Total triplets generated: {total_triplets}")
        print(f" - Training set: {len(df_train)} samples ({len(df_train)/total_triplets*100:.1f}%)")
        print(f" - Test set: {len(df_test)} samples ({len(df_test)/total_triplets*100:.1f}%)")
    else:
        print("Warning: Processed CSV files not found. Please run preprocessing script first.")

    print("="*50 + "\n")

if __name__ == "__main__":
    check_dataset_statistics()