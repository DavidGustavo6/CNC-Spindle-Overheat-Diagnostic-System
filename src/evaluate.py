import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import DataPreprocessor
from src.bayesian_network import SpindleFailureBN


def evaluate_bayesian_network(data_dir: str = "data",
                              model_path: str = "models/spindle_bn.pkl",
                              output_dir: str = "results") -> dict:
    """
    Comprehensive evaluation of Bayesian Network performance.
    
    Loads test data, runs predictions, computes classification metrics,
    generates visualizations, and saves results.
    """
    print("\n" + "="*60)
    print("BAYESIAN NETWORK EVALUATION")
    print("="*60)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("\n[1/5] Loading data...")
    preprocessor = DataPreprocessor(data_dir=data_dir)
    preprocessor.load_data()
    bn_data = preprocessor.create_bn_dataset()
    
    train_data, test_data = train_test_split(bn_data, test_size=0.2, random_state=42)
    print(f"  Test samples: {len(test_data)}")
    
    print("\n[2/5] Loading trained model...")
    bn = SpindleFailureBN()
    bn.load_model(model_path)
    
    print("\n[3/5] Making predictions on test set...")
    predictions = []
    true_labels = []
    probabilities = []
    
    for idx, row in test_data.iterrows():
        evidence = {
            'HighSpindleTemp': int(row['HighSpindleTemp']),
            'HighVibration': int(row['HighVibration']),
            'LowCoolantFlow': int(row['LowCoolantFlow'])
        }
        
        try:
            result = bn.infer_overheat_probability(evidence)
            prob = result['probability']
            pred = 1 if prob > 0.5 else 0
            
            predictions.append(pred)
            probabilities.append(prob)
            true_labels.append(int(row['SpindleOverheat']))
        except Exception as e:
            print(f"  Warning: Error on row {idx}: {e}")
            continue
    
    y_true = np.array(true_labels)
    y_pred = np.array(predictions)
    y_prob = np.array(probabilities)
    
    print("\n[4/5] Computing metrics...")
    
    cm = confusion_matrix(y_true, y_pred)
    
    report = classification_report(
        y_true, y_pred,
        target_names=['No Overheat', 'Overheat'],
        output_dict=True
    )
    
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
    avg_precision = average_precision_score(y_true, y_prob)
    
    print("\n" + "-"*60)
    print("CLASSIFICATION REPORT")
    print("-"*60)
    print(f"\nAccuracy: {report['accuracy']:.3f}")
    print(f"Precision (Overheat): {report['Overheat']['precision']:.3f}")
    print(f"Recall (Overheat): {report['Overheat']['recall']:.3f}")
    print(f"F1-Score (Overheat): {report['Overheat']['f1-score']:.3f}")
    print(f"ROC AUC: {roc_auc:.3f}")
    print(f"Average Precision: {avg_precision:.3f}")
    
    print("\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0,0]}")
    print(f"  False Positives: {cm[0,1]}")
    print(f"  False Negatives: {cm[1,0]}")
    print(f"  True Positives:  {cm[1,1]}")
    
    print("\n[5/5] Creating visualizations...")
    
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (15, 10)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['No Overheat', 'Overheat'],
        yticklabels=['No Overheat', 'Overheat'],
        ax=axes[0, 0]
    )
    axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label')
    axes[0, 0].set_xlabel('Predicted Label')
    
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                    label='Random Classifier')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(recall, precision, color='green', lw=2,
                    label=f'PR curve (AP = {avg_precision:.3f})')
    axes[1, 0].set_xlim([0.0, 1.0])
    axes[1, 0].set_ylim([0.0, 1.05])
    axes[1, 0].set_xlabel('Recall')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    axes[1, 0].legend(loc="lower left")
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].hist(y_prob[y_true == 0], bins=30, alpha=0.5, label='No Overheat',
                    color='blue', edgecolor='black')
    axes[1, 1].hist(y_prob[y_true == 1], bins=30, alpha=0.5, label='Overheat',
                    color='red', edgecolor='black')
    axes[1, 1].axvline(x=0.5, color='black', linestyle='--', linewidth=2,
                      label='Decision Threshold')
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Probability Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    eval_plot_path = output_dir / "evaluation_metrics.png"
    plt.savefig(eval_plot_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {eval_plot_path}")
    
    metrics_path = output_dir / "metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write("BAYESIAN NETWORK EVALUATION METRICS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Dataset Size: {len(test_data)} samples\n")
        f.write(f"Overheat Cases: {sum(y_true)} ({sum(y_true)/len(y_true)*100:.1f}%)\n\n")
        f.write(f"Accuracy: {report['accuracy']:.3f}\n")
        f.write(f"Precision (Overheat): {report['Overheat']['precision']:.3f}\n")
        f.write(f"Recall (Overheat): {report['Overheat']['recall']:.3f}\n")
        f.write(f"F1-Score (Overheat): {report['Overheat']['f1-score']:.3f}\n")
        f.write(f"ROC AUC: {roc_auc:.3f}\n")
        f.write(f"Average Precision: {avg_precision:.3f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write(f"  TN: {cm[0,0]}, FP: {cm[0,1]}\n")
        f.write(f"  FN: {cm[1,0]}, TP: {cm[1,1]}\n")
    
    print(f"  Saved: {metrics_path}")
    print("\nEvaluation complete!")
    print(f"\nResults saved to: {output_dir}/")
    
    return {
        'accuracy': report['accuracy'],
        'precision': report['Overheat']['precision'],
        'recall': report['Overheat']['recall'],
        'f1': report['Overheat']['f1-score'],
        'roc_auc': roc_auc,
        'avg_precision': avg_precision
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Bayesian Network")
    parser.add_argument('--data-dir', type=str, default='data', 
                       help='Path to data directory')
    parser.add_argument('--model-path', type=str, default='models/spindle_bn.pkl',
                       help='Path to trained model')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    try:
        metrics = evaluate_bayesian_network(
            data_dir=args.data_dir,
            model_path=args.model_path,
            output_dir=args.output_dir
        )
    except Exception as e:
        print(f"\nERROR: Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
