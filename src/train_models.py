import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import DataPreprocessor
from src.bayesian_network import train_bayesian_network
from src.knowledge_graph import build_knowledge_graph
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_bayesian_network_pipeline(data_dir: str = "data", 
                                     use_em: bool = True, 
                                     save_path: str = "models/spindle_bn.pkl"):
    """
    Complete pipeline to train a Bayesian Network from raw data.
    
    Loads data, preprocesses it, trains the BN using EM algorithm,
    evaluates on test set, and saves the trained model.
    """
    print("\n[1/4] Loading and preprocessing data...")
    preprocessor = DataPreprocessor(data_dir=data_dir)
    preprocessor.load_data()
    
    print("\n[2/4] Creating Bayesian Network dataset...")
    bn_data = preprocessor.create_bn_dataset()
    train_data, test_data = train_test_split(bn_data, test_size=0.3, random_state=42)
    
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    
    print("\n[3/4] Training Bayesian Network...")
    bn = train_bayesian_network(train_data, use_em=use_em)
    
    print(f"\n[4/4] Saving model to {save_path}...")
    bn.save_model(save_path)

    X_test = test_data.drop(columns=['SpindleOverheat'])
    y_true = test_data['SpindleOverheat']

    y_pred_df = bn.model.predict(X_test)
    y_pred = y_pred_df['SpindleOverheat']

    print("\n--- Model Performance ---")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    
    test_evidence = {'HighSpindleTemp': 1, 'HighVibration': 1, 'LowCoolantFlow': 1}
    print(f"\nTest Evidence: {test_evidence}")
    
    try:
        print(bn.diagnose(test_evidence))
    except Exception as e:
        print(f"\nWARNING: Inference test skipped due to: {e}")
    
    test_evidence = {'HighSpindleTemp': 0, 'HighVibration': 0, 'LowCoolantFlow': 0}
    print(f"\nTest Evidence: {test_evidence}")
    
    try:
        print(bn.diagnose(test_evidence))
    except Exception as e:
        print(f"\nWARNING: Inference test skipped due to: {e}")
    
    print("\nBayesian Network training complete!")
    return bn

def build_knowledge_graph_from_data(data_dir: str = "data", 
                                     save_path: str = "models/ontology.ttl"):
    """
    Build and save a Knowledge Graph from CSV data files.
    
    Loads component, cause, symptom, procedure, and relation data,
    builds the RDF graph, tests SPARQL queries, and saves to Turtle format.
    """
    print("\n" + "="*60)
    print("BUILDING KNOWLEDGE GRAPH")
    print("="*60)
    
    print("\n[1/2] Building ontology from CSV files...")
    kg = build_knowledge_graph(data_dir)
    
    print(f"\n[2/2] Saving ontology to {save_path}...")
    kg.save_ontology(save_path)
    
    print("\n" + "-"*60)
    print("TESTING SPARQL QUERIES")
    print("-"*60)
    
    print("\nQuery: Procedures for BearingWearHigh")
    procedures = kg.query_procedures_for_cause("BearingWearHigh")
    if procedures:
        for i, proc in enumerate(procedures[:3], 1):
            print(f"  {i}. {proc['name']} - {proc['effort_hours']}h, €{proc['cost_eur']}")
    else:
        print("  (No procedures found)")
    
    print("\nQuery: All maintenance procedures")
    all_procs = kg.get_all_procedures()
    print(f"  Total procedures: {len(all_procs)}")
    
    print("\nKnowledge Graph building complete!")
    return kg

if __name__ == "__main__":
    bn = train_bayesian_network_pipeline(data_dir="data")