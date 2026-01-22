import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator, ExpectationMaximization, HillClimbSearch, BIC
from pgmpy.inference import VariableElimination
from pgmpy.metrics import structure_score
from typing import Dict
import pickle
from pathlib import Path


class SpindleFailureBN:
#Bayesian Network for spindle failure diagnosis.
    
    def __init__(self):
        """Initialize an empty SpindleFailureBN instance."""
        self.model = None
        self.inference = None
        self.structure_learned = False
        self.params_learned = False
        
    def create_structure(self, use_em: bool = True, data: pd.DataFrame = None) -> None:
        """
        Create the Bayesian Network structure.
        
        use_em: If True, use EM for parameter learning; otherwise MLE. Creates a different BN depending on the algorithm.
        data: DataFrame required for Hill Climb learning in MLE mode.
        """
        if use_em:
            # Domain-knowledge structure for latent variables
            edges = [
                ('BearingWearHigh', 'HighVibration'),
                ('FanFault', 'HighSpindleTemp'),
                ('CloggedFilter', 'LowCoolantFlow'),
                ('LowCoolingEfficiency', 'HighSpindleTemp'),
                ('HighVibration', 'SpindleOverheat'),
                ('HighSpindleTemp', 'SpindleOverheat'),
                ('LowCoolantFlow', 'SpindleOverheat'),
            ]
            latents = {'BearingWearHigh', 'FanFault', 'CloggedFilter', 'LowCoolingEfficiency'}
            print(f"Created Hybrid structure with {len(edges)} edges and {len(latents)} latent variables")
            
        else:
            # Observable-only structure learning using Hill Climb (MLE mode)
            if data is not None:
                print("Learning structure using Hill Climb Search (MLE mode)...")
                try:
                    hc = HillClimbSearch(data)
                    model_struct = hc.estimate(scoring_method=BIC(data))
                    edges = list(model_struct.edges())
                    print(f"Hill Climb discovered {len(edges)} edges: {edges}")

                except Exception as e:
                    print(f"Hill Climb failed ({e}), falling back to naive structure")
                    edges = [
                        ('HighVibration', 'SpindleOverheat'),
                        ('HighSpindleTemp', 'SpindleOverheat'),
                        ('LowCoolantFlow', 'SpindleOverheat'),
                    ]
            else:
                print("No data provided for Hill Climb, using naive structure")
                edges = [
                    ('HighVibration', 'SpindleOverheat'),
                    ('HighSpindleTemp', 'SpindleOverheat'),
                    ('LowCoolantFlow', 'SpindleOverheat'),
                ]
            latents = set()
            
        self.model = DiscreteBayesianNetwork(edges, latents=latents)
        self.structure_learned = True
        
    def learn_parameters_mle(self, data: pd.DataFrame) -> None:
        """
        Learn CPD parameters using Maximum Likelihood Estimation.
        data: Training DataFrame with columns matching observable nodes.
        """
        print("\nLearning parameters using MLE...")
        data = data.copy()
        
        try:
            mle = MaximumLikelihoodEstimator(self.model, data)
            params = mle.get_parameters()
            self.params_learned = True
            self.model.add_cpds(*params)
        except Exception as e:
            print(f"MLE learning error: {e}")
    
    def learn_parameters_em(self, data: pd.DataFrame) -> None:
        """
        Learn CPD parameters using Expectation-Maximization algorithm.
        
        EM is used because the network has latent (unobserved) variables
        that cannot be directly estimated from data.
        
        data: Training DataFrame with columns matching observable nodes.
        """
        if not self.structure_learned:
            raise ValueError("Create structure first!")
        
        print("\nLearning parameters using EM algorithm.")  
        try:
            em_estimator = ExpectationMaximization(self.model, data)
            params = em_estimator.get_parameters(
                latent_card={
                    'BearingWearHigh': 2, 
                    'FanFault': 2, 
                    'CloggedFilter': 2, 
                    'LowCoolingEfficiency': 2
                }
            )
            
            print("EM completed!")
            self.params_learned = True
            self.model.add_cpds(*params)
        except Exception as e:
            print(f"EM learning error: {e}")
    
    def initialize_inference(self) -> None:
        """
        Initialize the Variable Elimination inference engine.
        
        ValueError: If parameters have not been learned.
        """
        if not self.params_learned:
            raise ValueError("Learn parameters first!")
        
        self.inference = VariableElimination(self.model)
        print("Inference engine initialized")
    
    def infer_overheat_probability(self, evidence: Dict[str, int]) -> Dict:
        """
        Infer the probability of spindle overheat given observed symptoms.
        
        evidence: Dictionary mapping symptom names to observed values (0 or 1).
                     Example: {'HighVibration': 1, 'HighSpindleTemp': 1}
        """
        if self.inference is None:
            self.initialize_inference()
        
        try:
            result = self.inference.query(
                variables=['SpindleOverheat'],
                evidence=evidence
            )
            
            prob_overheat = result.get_value(SpindleOverheat=1)
            
            return {
                'probability': prob_overheat,
                'evidence': evidence,
                'prediction': 1 if prob_overheat > 0.7 else 0
            }
        except Exception as e:
            print(f"Inference error: {e}")
            return {'probability': 0.5, 'evidence': evidence, 'prediction': 0}
    
    def infer_likely_causes(self, evidence: Dict[str, int]) -> Dict[str, float]:
        """
        Infer the probability of each latent cause given observed symptoms.
        
        evidence: Dictionary mapping symptom names to observed values.
        """
        if self.inference is None:
            self.initialize_inference()
        
        causes = ['BearingWearHigh', 'FanFault', 'CloggedFilter', 'LowCoolingEfficiency']
        cause_probs = {}
        
        for cause in causes:
            try:
                result = self.inference.query(
                    variables=[cause],
                    evidence=evidence
                )
                cause_probs[cause] = result.values[1]
            except:
                cause_probs[cause] = 0.0
        
        cause_probs = dict(sorted(cause_probs.items(), key=lambda x: x[1], reverse=True))
        return cause_probs
    
    def diagnose(self, symptoms: Dict[str, int]) -> Dict:
        """
        Perform complete diagnosis: overheat probability and likely causes.
        
        symptoms: Dictionary mapping symptom names to observed values.
        """
        overheat_result = self.infer_overheat_probability(symptoms)
        likely_causes = self.infer_likely_causes(symptoms)
        top_cause = max(likely_causes, key=likely_causes.get)
        
        return {
            'overheat_probability': overheat_result['probability'],
            'overheat_prediction': overheat_result['prediction'],
            'likely_causes': likely_causes,
            'top_cause': top_cause,
            'top_cause_probability': likely_causes[top_cause],
            'symptoms': symptoms
        }
    
    def save_model(self, filepath: str = "models/bn_model.pkl") -> None:
        """
        Save the trained model to a pickle file.
        
        filepath: Path where the model will be saved.
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'structure_learned': self.structure_learned,
                'params_learned': self.params_learned
            }, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str = "models/bn_model.pkl") -> None:
        """
        Load a trained model from a pickle file.
        
        filepath: Path to the saved model file.
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.structure_learned = data['structure_learned']
        self.params_learned = data['params_learned']
        
        if self.params_learned:
            self.initialize_inference()
        
        print(f"Model loaded from {filepath}")

def train_bayesian_network(train_data: pd.DataFrame, use_em: bool = False) -> SpindleFailureBN:
    """
    Train a Bayesian Network on the provided data.
    
    train_data: DataFrame with symptom and target columns.
    use_em: If True, use EM algorithm; otherwise use MLE.
    """
    bn = SpindleFailureBN()
    
    # Use latents only with EM
    bn.create_structure(use_em=use_em, data=train_data)
    
    if use_em:
        bn.learn_parameters_em(train_data)
    else:
        bn.learn_parameters_mle(train_data)
    
    if bn.params_learned:
        print("\nModel training completed successfully")
        bn.initialize_inference()
    else:
        print("\nModel training failed")
    
    return bn
