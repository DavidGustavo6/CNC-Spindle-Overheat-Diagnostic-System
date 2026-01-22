"""
Scenario Demos Generator for Presentation.

Runs multiple diagnostic scenarios and generates comparison plots.
"""

import sys
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.integration import load_hybrid_system


def generate_scenario_demos(models_dir: Path, output_dir: Path):
    """
    Run diagnostic scenarios and generate visualizations.
    
    Args:
        models_dir: Path to models directory.
        output_dir: Path to output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    system = load_hybrid_system(
        bn_path=str(models_dir / "spindle_bn.pkl"),
        kg_path=str(models_dir / "ontology.ttl")
    )
    
    scenarios = {
        'all_symptoms': {
            'name': 'All Symptoms\n(Critical)',
            'evidence': {'HighSpindleTemp': 1, 'HighVibration': 1, 'LowCoolantFlow': 1},
            'description': 'High Temp + High Vibration + Low Coolant'
        },
        'no_symptoms': {
            'name': 'No Symptoms\n(Normal)',
            'evidence': {'HighSpindleTemp': 0, 'HighVibration': 0, 'LowCoolantFlow': 0},
            'description': 'All sensors within normal range'
        },
        'bearing_issue': {
            'name': 'Bearing Issue\n(High Vib)',
            'evidence': {'HighSpindleTemp': 0, 'HighVibration': 1, 'LowCoolantFlow': 0},
            'description': 'High Vibration only - suggests bearing wear'
        },
        'cooling_issue': {
            'name': 'Cooling Issue\n(Low Coolant)',
            'evidence': {'HighSpindleTemp': 0, 'HighVibration': 0, 'LowCoolantFlow': 1},
            'description': 'Low Coolant Flow only - suggests clogged filter'
        },
        'fan_issue': {
            'name': 'Temp Issue\n(High Temp)',
            'evidence': {'HighSpindleTemp': 1, 'HighVibration': 0, 'LowCoolantFlow': 0},
            'description': 'High Temperature only - suggests fan fault'
        }
    }
    
    results = {}
    
    for scenario_id, scenario in scenarios.items():
        diagnosis = system.diagnose_with_recommendations(scenario['evidence'])
        
        result = {
            'scenario_name': scenario['name'].replace('\n', ' '),
            'description': scenario['description'],
            'input_evidence': scenario['evidence'],
            'overheat_probability': float(diagnosis.overheat_probability),
            'risk_level': 'HIGH' if diagnosis.overheat_probability > 0.7 else 'MEDIUM' if diagnosis.overheat_probability > 0.4 else 'LOW',
            'expected_failure_cost': float(diagnosis.overheat_probability * 2000),
            'likely_causes': [{'cause': c, 'probability': float(p)} for c, p in diagnosis.likely_causes],
            'top_cause': diagnosis.likely_causes[0][0] if diagnosis.likely_causes else None,
            'recommended_action': diagnosis.recommended_procedures[0]['name'] if diagnosis.recommended_procedures and diagnosis.recommended_procedures[0]['cost_eur'] < diagnosis.overheat_probability * 2000 else 'Continue Operation',
            'recommended_procedures': diagnosis.recommended_procedures,
            'decision_explanation': diagnosis.decision_explanation
        }
        
        results[scenario_id] = result
        
        with open(output_dir / f"scenario_{scenario_id}.json", 'w') as f:
            json.dump(result, f, indent=2)
        print(f"  Saved: scenario_{scenario_id}.json")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [s['name'] for s in scenarios.values()]
    probs = [results[sid]['overheat_probability'] * 100 for sid in scenarios.keys()]
    
    colors = ['#E53935' if p > 70 else '#FFC107' if p > 40 else '#43A047' for p in probs]
    
    bars = ax.bar(names, probs, color=colors, edgecolor='black', linewidth=1.5)
    
    for bar, prob in zip(bars, probs):
        height = bar.get_height()
        ax.annotate(f'{prob:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.axhline(y=70, color='#E53935', linestyle='--', linewidth=2, alpha=0.7, label='High Risk (70%)')
    ax.axhline(y=40, color='#FFC107', linestyle='--', linewidth=2, alpha=0.7, label='Medium Risk (40%)')
    
    ax.set_ylabel('Overheat Probability (%)', fontsize=12)
    ax.set_title('Scenario Comparison: Overheat Risk by Symptom Combination', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / "scenarios_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: scenarios_comparison.png")
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(scenarios))
    width = 0.35
    
    failure_costs = [results[sid]['expected_failure_cost'] for sid in scenarios.keys()]
    
    procedure_costs = []
    for sid in scenarios.keys():
        procs = results[sid]['recommended_procedures']
        if procs:
            procedure_costs.append(procs[0]['cost_eur'])
        else:
            procedure_costs.append(0)
    
    bars1 = ax.bar(x - width/2, failure_costs, width, label='Expected Failure Cost', color='#E53935', edgecolor='black')
    bars2 = ax.bar(x + width/2, procedure_costs, width, label='Maintenance Cost', color='#43A047', edgecolor='black')
    
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'€{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax.annotate(f'€{height:.0f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Cost (€)', fontsize=12)
    ax.set_title('Cost-Benefit Analysis Across Scenarios', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([s['name'] for s in scenarios.values()], fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    max_val = max(max(failure_costs), max(procedure_costs)) * 1.2
    ax.set_ylim(0, max_val)
    
    plt.tight_layout()
    plt.savefig(output_dir / "cost_benefit_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: cost_benefit_analysis.png")
    
    print(f"  Scenario demos complete: {len(scenarios)} scenarios analyzed")
