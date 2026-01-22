"""
Bayesian Network Visualization Generator for Presentation.

Generates BN structure diagram, CPD tables, and latent variable visualization.
"""

import json
import pickle
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path


def generate_bn_visualizations(models_dir: Path, output_dir: Path):
    """
    Generate Bayesian Network visualizations.
    
    Args:
        models_dir: Path to models directory.
        output_dir: Path to output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(models_dir / "spindle_bn.pkl", 'rb') as f:
        data = pickle.load(f)
    model = data['model']
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    G = nx.DiGraph()
    G.add_edges_from(model.edges())
    
    latent_nodes = {'BearingWearHigh', 'FanFault', 'CloggedFilter', 'LowCoolingEfficiency'}
    symptom_nodes = {'HighSpindleTemp', 'HighVibration', 'LowCoolantFlow'}
    target_nodes = {'SpindleOverheat'}
    
    pos = {
        'BearingWearHigh': (0, 2),
        'FanFault': (1.5, 2),
        'CloggedFilter': (3, 2),
        'LowCoolingEfficiency': (4.5, 2),
        'HighVibration': (0.5, 1),
        'HighSpindleTemp': (2.25, 1),
        'LowCoolantFlow': (4, 1),
        'SpindleOverheat': (2.25, 0)
    }
    
    node_colors = []
    for node in G.nodes():
        if node in latent_nodes:
            node_colors.append('#FF6B6B')
        elif node in symptom_nodes:
            node_colors.append('#4ECDC4')
        else:
            node_colors.append('#FFE66D')
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=3000, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, 
                          arrowsize=20, connectionstyle="arc3,rad=0.1", ax=ax)
    
    legend_elements = [
        plt.scatter([], [], c='#FF6B6B', s=200, label='Latent Causes (Hidden)'),
        plt.scatter([], [], c='#4ECDC4', s=200, label='Observable Symptoms'),
        plt.scatter([], [], c='#FFE66D', s=200, label='Target Variable')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    ax.set_title('Bayesian Network Structure\nCNC Spindle Failure Diagnosis', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_dir / "bn_structure.png", dpi=150, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved: bn_structure.png")
    
    cpd_data = {}
    for cpd in model.get_cpds():
        cpd_data[cpd.variable] = {
            'variable': cpd.variable,
            'parents': list(cpd.get_evidence()) if cpd.get_evidence() else [],
            'cardinality': int(cpd.cardinality[0]),
            'values_shape': list(cpd.values.shape)
        }
    
    with open(output_dir / "cpd_tables.json", 'w') as f:
        json.dump(cpd_data, f, indent=2)
    print(f"  Saved: cpd_tables.json")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.add_patch(plt.Rectangle((0.5, 0.6), 3.5, 0.3, fill=True, facecolor='#FF6B6B', alpha=0.3, edgecolor='#FF6B6B', linewidth=2))
    ax.text(2.25, 0.75, 'LATENT CAUSES (Unobserved)', ha='center', va='center', fontsize=12, fontweight='bold', color='#CC5555')
    
    latent_names = ['BearingWear\nHigh', 'Fan\nFault', 'Clogged\nFilter', 'LowCooling\nEfficiency']
    for i, name in enumerate(latent_names):
        ax.add_patch(plt.Circle((0.8 + i*1, 0.45), 0.12, color='#FF6B6B'))
        ax.text(0.8 + i*1, 0.28, name, ha='center', va='top', fontsize=8)
    
    ax.add_patch(plt.Rectangle((0.5, 0.0), 3.5, 0.25, fill=True, facecolor='#4ECDC4', alpha=0.3, edgecolor='#4ECDC4', linewidth=2))
    ax.text(2.25, 0.125, 'OBSERVABLE SYMPTOMS (Sensors)', ha='center', va='center', fontsize=12, fontweight='bold', color='#3BA99C')
    
    symptom_names = ['HighSpindle\nTemp', 'High\nVibration', 'LowCoolant\nFlow']
    for i, name in enumerate(symptom_names):
        ax.add_patch(plt.Circle((1.1 + i*1.1, -0.1), 0.12, color='#4ECDC4'))
        ax.text(1.1 + i*1.1, -0.25, name, ha='center', va='top', fontsize=8)
    
    ax.annotate('', xy=(2.25, 0.0), xytext=(2.25, 0.3),
                arrowprops=dict(arrowstyle='->', lw=2, color='gray'))
    
    ax.set_xlim(0, 4.5)
    ax.set_ylim(-0.4, 1.0)
    ax.axis('off')
    ax.set_title('Latent vs Observable Variables', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "latent_vs_observed.png", dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved: latent_vs_observed.png")
    
    print(f"  BN visualizations complete: {len(model.nodes())} nodes, {len(model.edges())} edges")
