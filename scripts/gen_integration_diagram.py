"""
Integration Diagram Generator for Presentation.

Generates pipeline flow diagram and step-by-step inference trace.
"""

import sys
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def generate_integration_diagram(output_dir: Path):
    """
    Generate integration pipeline visualization.
    
    Args:
        output_dir: Path to output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    boxes = {
        'input': {'pos': (0.08, 0.75), 'size': (0.15, 0.15), 'color': '#3498db', 'label': 'SENSOR INPUT\n\nTemperature\nVibration\nCoolant Flow'},
        'discretize': {'pos': (0.27, 0.75), 'size': (0.15, 0.15), 'color': '#9b59b6', 'label': 'DISCRETIZE\n\nHigh/Normal/Low\nThresholds'},
        'bn': {'pos': (0.46, 0.75), 'size': (0.18, 0.15), 'color': '#e74c3c', 'label': 'BAYESIAN NETWORK\n\nP(Overheat|Evidence)\nP(Cause|Evidence)'},
        'kg': {'pos': (0.68, 0.75), 'size': (0.15, 0.15), 'color': '#2ecc71', 'label': 'KNOWLEDGE GRAPH\n\nSPARQL Query\nProcedures'},
        'decision': {'pos': (0.46, 0.45), 'size': (0.18, 0.15), 'color': '#f39c12', 'label': 'DECISION LOGIC\n\nCost-Benefit\nAnalysis'},
        'output': {'pos': (0.46, 0.15), 'size': (0.18, 0.12), 'color': '#1abc9c', 'label': 'RECOMMENDATION\n\n"ReplaceBearing (6h, €600)"'}
    }
    
    for box_id, box in boxes.items():
        rect = mpatches.FancyBboxPatch(
            box['pos'], box['size'][0], box['size'][1],
            boxstyle="round,pad=0.02,rounding_size=0.02",
            facecolor=box['color'], edgecolor='#2c3e50', linewidth=2, alpha=0.9
        )
        ax.add_patch(rect)
        
        center_x = box['pos'][0] + box['size'][0] / 2
        center_y = box['pos'][1] + box['size'][1] / 2
        ax.text(center_x, center_y, box['label'], 
               ha='center', va='center', fontsize=9, fontweight='bold', color='white',
               wrap=True)
    
    arrows = [
        ((0.23, 0.825), (0.27, 0.825)),
        ((0.42, 0.825), (0.46, 0.825)),
        ((0.64, 0.825), (0.68, 0.825)),
        ((0.55, 0.75), (0.55, 0.60)),
        ((0.76, 0.75), (0.60, 0.55)),
        ((0.55, 0.45), (0.55, 0.27)),
    ]
    
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', color='#2c3e50', lw=2))
    
    ax.text(0.155, 0.65, '1', ha='center', va='center', fontsize=14, fontweight='bold',
           bbox=dict(boxstyle='circle', facecolor='white', edgecolor='#2c3e50'))
    ax.text(0.345, 0.65, '2', ha='center', va='center', fontsize=14, fontweight='bold',
           bbox=dict(boxstyle='circle', facecolor='white', edgecolor='#2c3e50'))
    ax.text(0.55, 0.65, '3', ha='center', va='center', fontsize=14, fontweight='bold',
           bbox=dict(boxstyle='circle', facecolor='white', edgecolor='#2c3e50'))
    ax.text(0.755, 0.65, '4', ha='center', va='center', fontsize=14, fontweight='bold',
           bbox=dict(boxstyle='circle', facecolor='white', edgecolor='#2c3e50'))
    ax.text(0.40, 0.50, '5', ha='center', va='center', fontsize=14, fontweight='bold',
           bbox=dict(boxstyle='circle', facecolor='white', edgecolor='#2c3e50'))
    ax.text(0.40, 0.21, '6', ha='center', va='center', fontsize=14, fontweight='bold',
           bbox=dict(boxstyle='circle', facecolor='white', edgecolor='#2c3e50'))
    
    ax.text(0.5, 0.98, 'Hybrid Diagnostic System Pipeline', 
           ha='center', va='top', fontsize=16, fontweight='bold', color='#2c3e50')
    ax.text(0.5, 0.94, 'Bayesian Network + Knowledge Graph Integration', 
           ha='center', va='top', fontsize=12, style='italic', color='#7f8c8d')
    
    legend_text = """
    Pipeline Steps:
    1. Read sensor data (Temperature, Vibration, Coolant)
    2. Discretize to categorical symptoms (High/Normal/Low)
    3. BN inference: P(Overheat) and P(Cause|Symptoms)
    4. KG query: SPARQL lookup for maintenance procedures
    5. Decision: Compare procedure cost vs expected failure cost
    6. Output: Actionable recommendation with explanation
    """
    ax.text(0.02, 0.35, legend_text, fontsize=9, verticalalignment='top',
           fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6', alpha=0.9))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / "pipeline_diagram.png", dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved: pipeline_diagram.png")
    
    example_trace = {
        'step_1_input': {
            'temperature': 85.2,
            'vibration_rms': 1.35,
            'coolant_flow': 0.32
        },
        'step_2_discretize': {
            'HighSpindleTemp': 1,
            'HighVibration': 1,
            'LowCoolantFlow': 1,
            'thresholds': {
                'temp_high': 73.8,
                'vibration_high': 1.147,
                'coolant_low': 0.416
            }
        },
        'step_3_bn_inference': {
            'overheat_probability': 0.889,
            'likely_causes': {
                'BearingWearHigh': 0.999,
                'LowCoolingEfficiency': 0.918,
                'CloggedFilter': 0.165,
                'FanFault': 0.131
            },
            'algorithm': 'Variable Elimination'
        },
        'step_4_kg_query': {
            'query': 'SELECT ?procedure WHERE { ?proc maint:mitigatesCause maint:BearingWearHigh }',
            'results': [
                {'name': 'ReplaceBearing', 'cost': 600, 'effort_hours': 6, 'risk': 3}
            ]
        },
        'step_5_decision': {
            'expected_failure_cost': 1778.10,
            'procedure_cost': 600,
            'decision': 'MAINTAIN',
            'rationale': 'Procedure cost (€600) < Expected failure cost (€1778)'
        },
        'step_6_output': {
            'recommendation': 'ReplaceBearing',
            'explanation': 'Because Vibration=high and CoolantFlow=low and Temp=high, the system estimates Overheat=88.9%. Likely cause is BearingWear. Recommended action: ReplaceBearing (6h, €600).'
        }
    }
    
    with open(output_dir / "example_trace.json", 'w') as f:
        json.dump(example_trace, f, indent=2)
    print(f"  Saved: example_trace.json")
    
    print(f"  Integration diagrams complete")
