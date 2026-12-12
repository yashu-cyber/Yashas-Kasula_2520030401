import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from evalkit import EvalKit

def run_sweep():
    # Configurations defined in prompt
    # 1. Greedy decoding (do_sample=False)
    # 2. Temperature = 0.3 (do_sample=True, temp=0.3)
    # 3. Temperature = 1.2 (do_sample=True, temp=1.2)
    # 4. Temperature = 1.2 with Top-K = 10
    # 5. Temperature = 1.2 with Top-P = 0.9
    configs = [
        {"name": "Greedy", "do_sample": False, "temp": None, "top_k": None, "top_p": None},
        {"name": "Temp_0.3", "do_sample": True, "temp": 0.3, "top_k": None, "top_p": None},
        {"name": "Temp_1.2", "do_sample": True, "temp": 1.2, "top_k": None, "top_p": None},
        {"name": "Temp_1.2_TopK_10", "do_sample": True, "temp": 1.2, "top_k": 10, "top_p": None},
        {"name": "Temp_1.2_TopP_0.9", "do_sample": True, "temp": 1.2, "top_k": None, "top_p": 0.9}
    ]
    
    seeds = [42, 100, 2024]
    
    with open('/content/Week 11/golden.json', 'r') as f:
        golden_data = json.load(f)
        
    evaluator = EvalKit()
    raw_results = []
    
    print("Starting experimental sweep...")
    for config in configs:
        cfg_name = config["name"]
        print(f"Executing Config: {cfg_name}")
        
        for item in golden_data:
            q_id = item["id"]
            question = item["question"]
            ref = item["reference_answer"]
            
            # For Greedy decoding, seeds do not affect outputs. We still save records to keep schema intact.
            run_seeds = [42] if not config["do_sample"] else seeds
            
            for s in run_seeds:
                response = evaluator.generate_response(
                    prompt=question,
                    temperature=config["temp"],
                    top_k=config["top_k"],
                    top_p=config["top_p"],
                    do_sample=config["do_sample"],
                    seed=s
                )
                
                # Automatic grading/evaluation logic:
                # Standard correctness evaluation checking for semantic keywords or exact similarity
                # Let's verify whether the main parts of reference match
                keywords = ref.lower().replace(".", "").replace(",", "").split()
                # Match rate based on how many keywords or essential tokens are captured
                match_score = sum(1 for kw in keywords if kw in response.lower()) / max(1, len(keywords))
                auto_label = "Pass" if match_score >= 0.25 or ref.lower() in response.lower() else "Fail"
                
                raw_results.append({
                    "question_id": q_id,
                    "question": question,
                    "reference_answer": ref,
                    "config_name": cfg_name,
                    "temperature": config["temp"],
                    "top_k": config["top_k"],
                    "top_p": config["top_p"],
                    "seed": s,
                    "generated_response": response,
                    "auto_label": auto_label,
                    "reviewed_label": "" # Keep manual review column blank
                })
                
    df_raw = pd.DataFrame(raw_results)
    df_raw.to_csv('/content/Week 11/sweep_raw.csv', index=False)
    print("Saved raw sweep records to sweep_raw.csv.")
    
    # Generate sweep summary metrics
    summary_rows = []
    for cfg_name in df_raw["config_name"].unique():
        cfg_subset = df_raw[df_raw["config_name"] == cfg_name]
        total = len(cfg_subset)
        passes = len(cfg_subset[cfg_subset["auto_label"] == "Pass"])
        fails = total - passes
        pass_rate = passes / total if total > 0 else 0.0
        
        summary_rows.append({
            "config_name": cfg_name,
            "total_evaluated": total,
            "passes": passes,
            "fails": fails,
            "pass_rate": pass_rate
        })
        
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv('/content/Week 11/sweep_summary.csv', index=False)
    print("Saved summary metrics to sweep_summary.csv.")
    
    # Generate pass_rate.png plot
    plt.figure(figsize=(10, 5))
    plt.bar(df_summary["config_name"], df_summary["pass_rate"], color=['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c'])
    plt.title('Pass Rates across Sampling Configurations')
    plt.xlabel('Configuration Name')
    plt.ylabel('Pass Rate (Automatic Label)')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for i, rate in enumerate(df_summary["pass_rate"]):
        plt.text(i, rate + 0.02, f"{rate*100:.1f}%", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig('/content/Week 11/pass_rate.png', dpi=300)
    plt.close()
    print("Saved visualization to pass_rate.png.")

if __name__ == "__main__":
    run_sweep()