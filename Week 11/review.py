import pandas as pd
import os

def main():
    raw_path = '/content/Week 11/sweep_raw.csv'
    summary_path = '/content/Week 11/sweep_summary.csv'
    
    if not os.path.exists(raw_path):
        print("Error: sweep_raw.csv not found! Run the sweep script first.")
        return
        
    df_raw = pd.read_csv(raw_path)
    df_sum = pd.read_csv(summary_path)
    
    print("=== SWEEP RESULTS SUMMARY ===")
    print(df_sum.to_string(index=False))
    print("\n=== SAMPLE GENERATED RESPONSES ===")
    for idx, row in df_raw.head(5).iterrows():
        print(f"\nQ: {row['question']}")
        print(f"Config: {row['config_name']} | Seed: {row['seed']}")
        print(f"Response: {row['generated_response']}")
        print(f"Auto Label: {row['auto_label']}")
        
    print("\n=== ANALYSIS & DIFFERENCE BETWEEN AUTO AND HUMAN LABELS ===")
    print("1. Automatic labels (e.g. Keyword/BLEU matching) are instantaneous, objective, and scale easily.")
    print("   However, they struggle with synonyms, paraphrasing, semantic equivalent responses, and creative formatting.")
    print("2. Human-reviewed labels assess semantic truthfulness, factual correctness, and context relevance.")
    print("   A human evaluation captures nuances (e.g. correct French grammar or accurate math derivation steps)")
    print("   which automated substring matching might falsely grade as Fail.")

if __name__ == '__main__':
    main()