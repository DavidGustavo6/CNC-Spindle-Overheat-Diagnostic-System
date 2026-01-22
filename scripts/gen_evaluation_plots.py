"""
Evaluation Plots Generator for Presentation.

Generates confusion matrix, ROC curve, PR curve, and metrics summary.
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (confusion_matrix, classification_report, 
                            roc_curve, auc, precision_recall_curve, 
                            average_precision_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import DataPreprocessor
from src.bayesian_network import SpindleFailureBN


def generate_evaluation_plots(base_dir: Path, output_dir: Path):
    """
    Generate evaluation metric visualizations.
    
    Args:
        base_dir: Path to project root.
        output_dir: Path to output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    
    preprocessor = DataPreprocessor(data_dir=str(base_dir / "data"))
    preprocessor.load_data()
    bn_data = preprocessor.create_bn_dataset()
    
    train_data, test_data = train_test_split(bn_data, test_size=0.2, random_state=42)
    
    bn = SpindleFailureBN()
    bn.load_model(str(base_dir / "models" / "spindle_bn.pkl"))
    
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
        except:
            continue
    
    y_true = np.array(true_labels)
    y_pred = np.array(predictions)
    y_prob = np.array(probabilities)
    
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['Normal', 'Overheat'], output_dict=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    avg_precision = average_precision_score(y_true, y_prob)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Overheat'],
                yticklabels=['Normal', 'Overheat'],
                annot_kws={'size': 16}, ax=ax)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: confusion_matrix.png")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#1E88E5', lw=3, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='#757575', lw=2, linestyle='--', label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.3, color='#1E88E5')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: roc_curve.png")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color='#43A047', lw=3, label=f'PR curve (AP = {avg_precision:.3f})')
    ax.fill_between(recall, precision, alpha=0.3, color='#43A047')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: precision_recall_curve.png")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(y_prob[y_true == 0], bins=30, alpha=0.6, label='Normal', 
            color='#43A047', edgecolor='black')
    ax.hist(y_prob[y_true == 1], bins=30, alpha=0.6, label='Overheat', 
            color='#E53935', edgecolor='black')
    ax.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
    ax.set_xlabel('Predicted Probability of Overheat', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Probability Distribution by Class', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "probability_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: probability_distribution.png")
    
    metrics = {
        'test_samples': len(y_true),
        'overheat_samples': int(sum(y_true)),
        'accuracy': float(report['accuracy']),
        'precision_overheat': float(report['Overheat']['precision']),
        'recall_overheat': float(report['Overheat']['recall']),
        'f1_overheat': float(report['Overheat']['f1-score']),
        'roc_auc': float(roc_auc),
        'average_precision': float(avg_precision),
        'confusion_matrix': {
            'true_negative': int(cm[0, 0]),
            'false_positive': int(cm[0, 1]),
            'false_negative': int(cm[1, 0]),
            'true_positive': int(cm[1, 1])
        }
    }
    
    with open(output_dir / "metrics_summary.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved: metrics_summary.json")
    
    with open(output_dir / "classification_report.txt", 'w') as f:
        f.write("BAYESIAN NETWORK CLASSIFICATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(classification_report(y_true, y_pred, target_names=['Normal', 'Overheat']))
        f.write(f"\nROC AUC: {roc_auc:.3f}\n")
        f.write(f"Average Precision: {avg_precision:.3f}\n")
    print(f"  Saved: classification_report.txt")
    
    print(f"  Evaluation complete: Accuracy={report['accuracy']:.3f}, AUC={roc_auc:.3f}")
