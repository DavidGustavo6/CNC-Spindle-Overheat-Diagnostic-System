"""
Knowledge Graph Analysis Generator for Presentation.

Generates KG statistics, SPARQL query results, and ontology diagram.
"""

import json
import matplotlib.pyplot as plt
from pathlib import Path
from rdflib import Graph, RDF, RDFS, Namespace


def generate_kg_analysis(models_dir: Path, output_dir: Path):
    """
    Generate Knowledge Graph analysis visualizations.
    
    Args:
        models_dir: Path to models directory.
        output_dir: Path to output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    g = Graph()
    g.parse(models_dir / "ontology.ttl", format='turtle')
    maint = Namespace("http://example.org/maintenance/")
    
    classes = {'Component': 0, 'Cause': 0, 'Symptom': 0, 'Procedure': 0}
    for class_name in classes.keys():
        classes[class_name] = len(list(g.subjects(RDF.type, maint[class_name])))
    
    stats = {
        'total_triples': len(g),
        'classes': classes,
        'total_instances': sum(classes.values()),
        'namespace': str(maint)
    }
    
    with open(output_dir / "kg_statistics.json", 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved: kg_statistics.json")
    
    causes = ['BearingWearHigh', 'FanFault', 'CloggedFilter', 'LowCoolingEfficiency']
    query_results = {}
    
    for cause in causes:
        query = f"""
        PREFIX maint: <http://example.org/maintenance/>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        
        SELECT ?proc ?name ?effort ?cost ?risk
        WHERE {{
            ?proc rdf:type maint:Procedure .
            ?proc rdfs:label ?name .
            ?proc maint:mitigatesCause ?causeURI .
            ?proc maint:effortHours ?effort .
            ?proc maint:spareCost ?cost .
            ?proc maint:riskRating ?risk .
            FILTER(STRENDS(STR(?causeURI), "{cause}"))
        }}
        """
        
        results = []
        for row in g.query(query):
            results.append({
                'procedure': str(row.name),
                'effort_hours': float(row.effort),
                'cost_eur': float(row.cost),
                'risk_rating': int(row.risk)
            })
        query_results[cause] = results
    
    with open(output_dir / "sparql_query_results.json", 'w') as f:
        json.dump(query_results, f, indent=2)
    print(f"  Saved: sparql_query_results.json")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    class_y = 0.75
    class_colors = {'Component': '#3498db', 'Cause': '#e74c3c', 'Symptom': '#2ecc71', 'Procedure': '#f39c12'}
    
    ax.add_patch(plt.Rectangle((0.3, class_y - 0.05), 0.4, 0.15, fill=True, 
                               facecolor='#ecf0f1', edgecolor='#2c3e50', linewidth=2))
    ax.text(0.5, class_y + 0.02, 'Thing', ha='center', va='center', fontsize=12, fontweight='bold')
    
    positions = {'Component': 0.1, 'Cause': 0.35, 'Symptom': 0.6, 'Procedure': 0.85}
    instance_y = 0.4
    
    for class_name, x_pos in positions.items():
        ax.add_patch(plt.Rectangle((x_pos - 0.08, class_y - 0.25), 0.16, 0.12, 
                                   fill=True, facecolor=class_colors[class_name], 
                                   edgecolor='#2c3e50', linewidth=2, alpha=0.8))
        ax.text(x_pos, class_y - 0.19, class_name, ha='center', va='center', 
               fontsize=10, fontweight='bold', color='white')
        
        ax.annotate('', xy=(x_pos, class_y - 0.25), xytext=(0.5, class_y - 0.05),
                   arrowprops=dict(arrowstyle='->', lw=1.5, color='#7f8c8d'))
        
        count = classes[class_name]
        ax.text(x_pos, class_y - 0.35, f'({count} instances)', ha='center', va='top', 
               fontsize=9, style='italic', color='#7f8c8d')
    
    ax.text(0.5, 0.15, 'Key SPARQL Query Pattern:', ha='center', va='center', 
           fontsize=11, fontweight='bold')
    query_text = "SELECT ?procedure WHERE {\n  ?proc maint:mitigatesCause maint:<cause> .\n  ?proc rdfs:label ?procedure .\n}"
    ax.text(0.5, 0.05, query_text, ha='center', va='center', fontsize=9, 
           family='monospace', style='italic',
           bbox=dict(boxstyle='round', facecolor='#f8f9fa', edgecolor='#dee2e6'))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1.0)
    ax.axis('off')
    ax.set_title('Knowledge Graph Ontology Structure', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "ontology_diagram.png", dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"  Saved: ontology_diagram.png")
    
    print(f"  KG analysis complete: {len(g)} triples, {sum(classes.values())} instances")
