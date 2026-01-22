import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from .bayesian_network import SpindleFailureBN
from .knowledge_graph import MaintenanceKnowledgeGraph


@dataclass
class DiagnosisResult:
    overheat_probability: float
    likely_causes: List[Tuple[str, float]]
    symptoms: Dict[str, str]
    recommended_procedures: List[Dict]
    decision_explanation: str
    expected_cost: float
    expected_effort: float


class HybridDiagnosticSystem:
    """
    Hybrid system combining Bayesian Network and Knowledge Graph.
    
    Uses BN for probabilistic inference of causes and KG for 
    procedure lookup, then applies cost-benefit analysis for recommendations.
    """
    
    def __init__(self, bn_model: Optional[SpindleFailureBN] = None, 
                 kg: Optional[MaintenanceKnowledgeGraph] = None):
        self.bn = bn_model
        self.kg = kg

    def diagnose_with_recommendations(self, evidence: Dict[str, str]) -> DiagnosisResult:
        """
        Perform complete diagnosis with maintenance recommendations.
        
        Workflow:
            1. Run BN inference to get overheat probability and likely causes.
            2. Query KG for procedures that address identified causes.
            3. Calculate expected failure cost (probability × €2000).
            4. Apply cost-benefit analysis to recommend action.
            5. Generate human-readable explanation.
        
        evidence: Dictionary mapping symptom names to values (0/1 or 'yes'/'no').
        """
        if self.bn is None:
            raise ValueError("Bayesian Network not loaded")
        if self.kg is None:
            raise ValueError("Knowledge Graph not loaded")
        
        bn_diagnostic = self.bn.diagnose(evidence)
        
        procedures = []
        for cause in bn_diagnostic["likely_causes"].keys():
            procedures.extend(self.kg.query_procedures_for_cause(cause))
        
        FAILURE_COST = 2000.0
        overheat_prob = bn_diagnostic["overheat_probability"]
        expected_failure_cost = overheat_prob * FAILURE_COST
        
        explanation = self._generate_explanation(
            evidence, overheat_prob, bn_diagnostic["likely_causes"], 
            procedures, expected_failure_cost
        )
        
        best_proc = None
        if procedures:
            best_proc = procedures[0]
            
            if best_proc['cost_eur'] < expected_failure_cost:
                expected_cost = best_proc['cost_eur']
                expected_effort = best_proc['effort_hours']
            else:
                expected_cost = expected_failure_cost
                expected_effort = 0
                best_proc = None
        else:
            expected_cost = expected_failure_cost
            expected_effort = 0
        
        return DiagnosisResult(
            overheat_probability=bn_diagnostic["overheat_probability"],
            likely_causes=list(bn_diagnostic["likely_causes"].items()),
            symptoms=evidence,
            recommended_procedures=procedures,
            decision_explanation=explanation,
            expected_cost=expected_cost,
            expected_effort=expected_effort
        )

    def _generate_explanation(self,
                             evidence: Dict[str, str],
                             overheat_prob: float,
                             causes: Dict[str, float],
                             procedures: List[Dict],
                             expected_failure_cost: float) -> str:
       
        #Generate a human-readable explanation of the diagnosis.
        symptoms = [k for k, v in evidence.items() if v == 'yes' or v == 1]
        symptom_str = ", ".join(symptoms) if symptoms else "no specific symptoms"
        
        explanation_parts = []
        
        explanation_parts.append(f"**Observed Symptoms:** {symptom_str}")
        
        risk_level = "HIGH" if overheat_prob > 0.7 else "MEDIUM" if overheat_prob > 0.4 else "LOW"
        explanation_parts.append(f"\n**Overheat Risk:** {risk_level} ({overheat_prob:.1%} probability)")
        explanation_parts.append(f"**Expected Failure Cost:** €{expected_failure_cost:.2f} (Risk * €2000)")
        
        if causes:
            cause_lines = []
            for cause, prob in causes.items():
                cause_lines.append(f"  - {cause}: {prob:.1%}")
            explanation_parts.append(f"\n**Likely Root Causes:**\n" + "\n".join(cause_lines))
        
        if procedures:
            top_proc = procedures[0]
            
            if top_proc['cost_eur'] < expected_failure_cost:
                explanation_parts.append(
                    f"\n**Recommended Action:** {top_proc['name']}\n"
                    f"  - Reason: Procedure cost (€{top_proc['cost_eur']:.2f}) < Expected failure cost (€{expected_failure_cost:.2f})\n"
                    f"  - Target: {top_proc['component']}\n"
                    f"  - Estimated Effort: {top_proc['effort_hours']:.1f} hours\n"
                    f"  - Risk Level: {top_proc['risk']}/10\n"
                    f"  - Addresses: {top_proc['cause']} (prob: {causes[top_proc['cause']]:.1%})"
                )
            else:
                explanation_parts.append(
                    f"\n**Recommended Action:** Continue Operation / Monitor\n"
                    f"  - Reason: Risk is low. Expected failure cost (€{expected_failure_cost:.2f}) is lower than maintenance (€{top_proc['cost_eur']:.2f})."
                )
            
            if len(procedures) > 1:
                alt_lines = []
                for i, proc in enumerate(procedures[1:3], 2):
                    alt_lines.append(f"  {i}. {proc['name']} - {proc['effort_hours']:.1f}h, €{proc['cost_eur']:.2f}")
                if alt_lines:
                    explanation_parts.append(f"\n**Alternatives:**\n" + "\n".join(alt_lines))
        else:
            if expected_failure_cost > 500:
                explanation_parts.append(
                    "\n**Recommended Action:** Consult maintenance expert immediately. High risk but no standard procedures found."
                )
            else:
                explanation_parts.append(
                    "\n**Recommended Action:** Continue Operation. Low risk and no specific procedures required."
                )
        
        return "\n".join(explanation_parts)


def load_hybrid_system(bn_path: str = "models/spindle_bn.pkl", 
                       kg_path: str = "models/ontology.ttl") -> HybridDiagnosticSystem:
    
    #Load a complete hybrid diagnostic system from saved models.
    
    bn = SpindleFailureBN()
    bn.load_model(bn_path)
    
    kg = MaintenanceKnowledgeGraph()
    kg.load_ontology(kg_path)
    
    return HybridDiagnosticSystem(bn, kg)