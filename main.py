#!/usr/bin/env python3

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from src.train_models import train_bayesian_network_pipeline, build_knowledge_graph_from_data
from src.evaluate import evaluate_bayesian_network
from src.integration import load_hybrid_system


def save_result_to_json(result, evidence: dict, output_dir: Path) -> str:
    """
    Save diagnosis result to a timestamped JSON file.
    
    Creates a new file for each diagnosis.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"diagnosis_{timestamp}.json"
    filepath = output_dir / filename
    
    result_dict = {
        "timestamp": datetime.now().isoformat(),
        "input_evidence": evidence,
        "overheat_probability": float(result.overheat_probability),
        "overheat_risk_level": "HIGH" if result.overheat_probability > 0.7 else "MEDIUM" if result.overheat_probability > 0.4 else "LOW",
        "expected_failure_cost_eur": float(result.overheat_probability * 2000),
        "likely_causes": [
            {"cause": cause, "probability": float(prob)} 
            for cause, prob in result.likely_causes
        ],
        "recommended_procedures": result.recommended_procedures,
        "expected_cost_eur": float(result.expected_cost),
        "expected_effort_hours": float(result.expected_effort),
        "decision_explanation": result.decision_explanation
    }
    
    with open(filepath, 'w') as f:
        json.dump(result_dict, f, indent=2)
    
    return str(filepath)

def run_diagnosis(high_temp: int, high_vib: int, low_coolant: int, 
                  output_dir: Path, verbose: bool = True) -> dict:
    """
    Run diagnosis with specified symptom evidence.
    """
    system = load_hybrid_system()
    
    evidence = {
        'HighSpindleTemp': high_temp,
        'HighVibration': high_vib,
        'LowCoolantFlow': low_coolant
    }
    
    if verbose:
        print(f"\nScenario Input: {evidence}")
        print("Running diagnosis...")
    
    result = system.diagnose_with_recommendations(evidence)
    
    if verbose:
        print("\n" + "-"*40)
        print("SYSTEM OUTPUT / EXPLANATION")
        print("-" * 40)
        print(result.decision_explanation)
        print("-" * 40)
        
        print("\nDetailed Result:")
        print(f"  Overheat Prob: {result.overheat_probability:.1%}")
        print(f"  Expected Failure Cost: €{result.overheat_probability * 2000:.2f}")
        if result.recommended_procedures:
            top = result.recommended_procedures[0]
            print(f"  Top Recommendation: {top['name']} (€{top['cost_eur']})")
    
    json_path = save_result_to_json(result, evidence, output_dir)
    if verbose:
        print(f"\n  Result saved to: {json_path}")
    
    return result

def train_models(data_dir: Path, skip_if_exists: bool = False, use_em: bool = True):
    """
    Train Bayesian Network and build Knowledge Graph.
    """
    model_path = data_dir.parent / "models" / "spindle_bn.pkl"
    ontology_path = data_dir.parent / "models" / "ontology.ttl"
    
    if skip_if_exists and model_path.exists() and ontology_path.exists():
        print("Models already exist. Skipping training (use --force-train to retrain)")
        return
    
    print("\n" + "="*40)
    print(f"[PHASE 1] Training Models (Mode: {'EM/Hybrid' if use_em else 'MLE/Driven'})")
    print("="*40)
    
    train_bayesian_network_pipeline(data_dir=str(data_dir), use_em=use_em)
    build_knowledge_graph_from_data(data_dir=str(data_dir))

def evaluate_models(data_dir: Path, model_path: Path):
    """
    Evaluate Bayesian Network performance.
    """
    print("\n" + "="*40)
    print("[PHASE 2] Evaluating Models")
    print("="*40)
    
    evaluate_bayesian_network(
        data_dir=str(data_dir), 
        model_path=str(model_path)
    )

def main():
    """
    Main entry point with command-line argument parsing.
    
    Supports modes: --all, --train, --evaluate, --diagnose, --diagnose-only
    Supports parameters: --high-temp, --high-vib, --low-coolant
    """
    parser = argparse.ArgumentParser(
        description="TSI Hybrid Diagnostic System - CNC Spindle Overheat Diagnosis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --diagnose --high-temp 1 --high-vib 1 --low-coolant 0
  python main.py --train --evaluate
  python main.py --all
  python main.py --diagnose-only --high-temp 1 --high-vib 0 --low-coolant 1
        """
    )
    
    mode_group = parser.add_argument_group('Mode')
    mode_group.add_argument('--all', action='store_true',
                           help='Run full pipeline: train, evaluate, and demo diagnosis')
    mode_group.add_argument('--train', action='store_true',
                           help='Train BN and build KG')
    mode_group.add_argument('--use-mle', action='store_true',
                           help='Use Maximum Likelihood Estimation instead of EM (Default: EM)')
    mode_group.add_argument('--evaluate', action='store_true',
                           help='Evaluate BN performance')
    mode_group.add_argument('--diagnose', action='store_true',
                           help='Run diagnosis (requires trained models)')
    mode_group.add_argument('--diagnose-only', action='store_true',
                           help='Run diagnosis only (skip train/evaluate even with --all)')
    
    diag_group = parser.add_argument_group('Diagnosis Parameters')
    diag_group.add_argument('--high-temp', type=int, choices=[0, 1], default=1,
                           help='HighSpindleTemp symptom (0=no, 1=yes). Default: 1')
    diag_group.add_argument('--high-vib', type=int, choices=[0, 1], default=1,
                           help='HighVibration symptom (0=no, 1=yes). Default: 1')
    diag_group.add_argument('--low-coolant', type=int, choices=[0, 1], default=0,
                           help='LowCoolantFlow symptom (0=no, 1=yes). Default: 0')
    
    parser.add_argument('--force-train', action='store_true',
                       help='Force retraining even if models exist')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save diagnosis results (default: results)')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress verbose output')
    
    args = parser.parse_args()
    
    root_dir = Path(__file__).parent
    data_dir = root_dir / "data"
    model_path = root_dir / "models" / "spindle_bn.pkl"
    output_dir = root_dir / args.output_dir
    
    verbose = not args.quiet
    
    if not any([args.all, args.train, args.evaluate, args.diagnose, args.diagnose_only]):
        args.all = True
    
    if verbose:
        print("="*80)
        print("TSI PROJECT: Hybrid Diagnostic System")
        print("="*80)
    
    if args.all:
        train_models(data_dir, skip_if_exists=not args.force_train, use_em=not args.use_mle)
        evaluate_models(data_dir, model_path)
        if verbose:
            print("\n" + "="*40)
            print("[PHASE 3] Running Diagnostic Demo")
            print("="*40)
        run_diagnosis(args.high_temp, args.high_vib, args.low_coolant, 
                     output_dir, verbose)
    else:
        if args.train:
            train_models(data_dir, skip_if_exists=not args.force_train, use_em=not args.use_mle)
        
        if args.evaluate:
            evaluate_models(data_dir, model_path)
        
        if args.diagnose or args.diagnose_only:
            run_diagnosis(args.high_temp, args.high_vib, args.low_coolant,
                         output_dir, verbose)
    
    if verbose:
        print("\n[SUCCESS] Completed successfully.")

if __name__ == "__main__":
    main()
