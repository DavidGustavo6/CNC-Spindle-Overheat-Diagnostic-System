"""
Presentation Materials Generator - Main Orchestrator.

Runs all sub-generators to create complete presentation package.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.gen_data_overview import generate_data_overview
from scripts.gen_bn_visualizations import generate_bn_visualizations
from scripts.gen_kg_analysis import generate_kg_analysis
from scripts.gen_evaluation_plots import generate_evaluation_plots
from scripts.gen_scenario_demos import generate_scenario_demos
from scripts.gen_integration_diagram import generate_integration_diagram


def main():
    """Generate all presentation materials."""
    print("=" * 70)
    print("PRESENTATION MATERIALS GENERATOR")
    print("=" * 70)
    
    base_dir = Path(__file__).parent.parent
    output_dir = base_dir / "results" / "presentation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[1/6] Generating data overview...")
    generate_data_overview(base_dir / "data", output_dir / "01_data_overview")
    
    print("\n[2/6] Generating Bayesian Network visualizations...")
    generate_bn_visualizations(base_dir / "models", output_dir / "02_bayesian_network")
    
    print("\n[3/6] Generating Knowledge Graph analysis...")
    generate_kg_analysis(base_dir / "models", output_dir / "03_knowledge_graph")
    
    print("\n[4/6] Generating evaluation plots...")
    generate_evaluation_plots(base_dir, output_dir / "04_evaluation_metrics")
    
    print("\n[5/6] Generating scenario demos...")
    generate_scenario_demos(base_dir / "models", output_dir / "05_scenario_demos")
    
    print("\n[6/6] Generating integration diagrams...")
    generate_integration_diagram(output_dir / "06_integration_flow")
    
    print("\n" + "=" * 70)
    print("COMPLETE! All materials saved to:")
    print(f"  {output_dir}")
    print("=" * 70)
    
    file_count = sum(1 for _ in output_dir.rglob("*") if _.is_file())
    print(f"\nTotal files generated: {file_count}")


if __name__ == "__main__":
    main()
