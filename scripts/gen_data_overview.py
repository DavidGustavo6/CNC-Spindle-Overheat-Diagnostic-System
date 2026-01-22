"""
Data Overview Generator for Presentation.

Generates dataset statistics and distribution plots.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def generate_data_overview(data_dir: Path, output_dir: Path):
    """
    Generate data overview visualizations.
    
    Args:
        data_dir: Path to data directory.
        output_dir: Path to output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = {'primary': '#1E88E5', 'secondary': '#FFC107', 'danger': '#DC3545', 'success': '#28A745'}
    
    telemetry = pd.read_csv(data_dir / "telemetry.csv")
    labels = pd.read_csv(data_dir / "labels.csv")
    
    merged = pd.merge(telemetry, labels, on=['timestamp', 'machine_id'])
    
    stats = {
        'total_records': len(merged),
        'telemetry_columns': list(telemetry.columns),
        'overheat_events': int(merged['spindle_overheat'].sum()),
        'overheat_rate': float(merged['spindle_overheat'].mean()),
        'temp_stats': {
            'mean': float(telemetry['spindle_temp'].mean()),
            'std': float(telemetry['spindle_temp'].std()),
            'min': float(telemetry['spindle_temp'].min()),
            'max': float(telemetry['spindle_temp'].max())
        },
        'vibration_stats': {
            'mean': float(telemetry['vibration_rms'].mean()),
            'std': float(telemetry['vibration_rms'].std()),
            'min': float(telemetry['vibration_rms'].min()),
            'max': float(telemetry['vibration_rms'].max())
        },
        'coolant_stats': {
            'mean': float(telemetry['coolant_flow'].mean()),
            'std': float(telemetry['coolant_flow'].std()),
            'min': float(telemetry['coolant_flow'].min()),
            'max': float(telemetry['coolant_flow'].max())
        }
    }
    
    with open(output_dir / "dataset_statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved: dataset_statistics.json")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].hist(telemetry['spindle_temp'], bins=50, color=colors['danger'], alpha=0.7, edgecolor='black')
    axes[0].axvline(73.8, color='red', linestyle='--', linewidth=2, label='High threshold (73.8°C)')
    axes[0].set_xlabel('Spindle Temperature (°C)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Temperature Distribution')
    axes[0].legend()
    
    axes[1].hist(telemetry['vibration_rms'], bins=50, color=colors['primary'], alpha=0.7, edgecolor='black')
    axes[1].axvline(1.147, color='red', linestyle='--', linewidth=2, label='High threshold (1.147)')
    axes[1].set_xlabel('Vibration RMS')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Vibration Distribution')
    axes[1].legend()
    
    axes[2].hist(telemetry['coolant_flow'], bins=50, color=colors['success'], alpha=0.7, edgecolor='black')
    axes[2].axvline(0.416, color='red', linestyle='--', linewidth=2, label='Low threshold (0.416)')
    axes[2].set_xlabel('Coolant Flow Rate')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Coolant Flow Distribution')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "symptom_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: symptom_distribution.png")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    overheat_counts = merged['spindle_overheat'].value_counts().sort_index()
    labels = ['Normal' if idx == 0 else 'Overheat' for idx in overheat_counts.index]
    colors_pie = [colors['success'] if idx == 0 else colors['danger'] for idx in overheat_counts.index]
    explode = [0.05 if idx == 1 else 0 for idx in overheat_counts.index]
    
    ax.pie(
        overheat_counts.values, 
        labels=labels, 
        autopct='%1.1f%%',
        colors=colors_pie,
        explode=explode,
        shadow=True,
        startangle=90
    )
    ax.set_title('Spindle Overheat Event Distribution', fontsize=14, fontweight='bold')
    plt.savefig(output_dir / "overheat_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: overheat_distribution.png")
    
    print(f"  Data overview complete: {len(merged)} records, {stats['overheat_events']} overheats")
