import json
import os
from pathlib import Path

def load_all_results():
    """Load the Custom Classifier results."""
    results = {}
    path = 'results/classical_ml_results.json'
    
    if not os.path.exists(path):
        print(f"[ERROR] Could not find {path}")
        return {'custom_classifier': None}

    try:
        with open(path, 'r') as f:
            full_results = json.load(f)
            results['custom_classifier'] = full_results.get('CustomScoringClassifier')
    except Exception as e:
        print(f"[ERROR] Failed to load JSON: {e}")
        results['custom_classifier'] = None
    
    return results

def generate_final_report(results):
    """Generates the final report string."""
    report = ["=" * 70, "FINAL PROJECT REPORT: RULE-BASED LOGO CLASSIFIER", "=" * 70, "\n"]
    
    custom_results = results.get('custom_classifier')
    
    if not custom_results:
        report.append("ERROR: Custom Classifier results not found. Please run Step 2.")
        return "\n".join(report)

    metadata = custom_results.get('metadata', {})
    test_metrics = custom_results.get('test', {})
    
    # 1. Project Concept
    report.append("1. PROJECT CORE CONCEPT")
    report.append("-" * 68)
    report.append("  Model Type: Rule-Based Scoring Function")
    report.append(f"  Learned Threshold: {metadata.get('learned_threshold', 0):.4f}")
    
    # 2. Rule Set
    report.append("\n2. CUSTOM SCORING FUNCTION (THE RULE-SET)")
    report.append("-" * 68)
    report.append(f"{'Feature Name':<25} | {'Weight':^10} | Rationale")
    report.append("-" * 68)
    
    f_names = metadata.get('feature_names', [])
    weights = metadata.get('fixed_weights', [])
    
    for name, weight in zip(f_names, weights):
        rationale = "General indicator"
        if "StdDev" in name and weight > 0: rationale = "Color noise/inconsistency"
        elif "Edge_Density" in name and weight < 0: rationale = "Lack of sharp edges (blur)"
        
        report.append(f"{name:<25} | {weight:^10.2f} | {rationale}")
    
    # 3. Metrics
    report.append("\n3. PERFORMANCE METRICS")
    report.append("-" * 68)
    report.append(f"  Accuracy: {test_metrics.get('accuracy', 0):.4f}")
    report.append(f"  F1-Score: {test_metrics.get('f1_score', 0):.4f}")
    report.append(f"  AUC-ROC:  {test_metrics.get('auc_roc', 0):.4f}")
    
    return "\n".join(report)

def main():
    print("STEP 3: Final Reporting")
    results = load_all_results()
    report = generate_final_report(results)
    
    print(report)
    
    os.makedirs('results', exist_ok=True)
    with open('results/final_report.txt', 'w') as f:
        f.write(report)
    print("\n[OK] Final report saved to 'results/final_report.txt'")

if __name__ == "__main__":
    main()