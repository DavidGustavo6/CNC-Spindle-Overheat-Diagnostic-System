from rdflib import Graph, Namespace, Literal, RDF, RDFS
from rdflib.namespace import XSD
import pandas as pd
from pathlib import Path
from typing import Dict, List


class MaintenanceKnowledgeGraph:
    """
    RDF Knowledge Graph for machine maintenance domain knowledge.
    
    Stores information about components, causes, symptoms, procedures,
    and their relationships. Supports SPARQL queries for procedure lookup.
    """
    
    def __init__(self):
        """Initialize an empty Knowledge Graph with namespace bindings."""
        self.graph = Graph()
        self.base = Namespace("http://example.org/maintenance/")
        self.graph.bind("maint", self.base)
        self.graph.bind("rdf", RDF)
        self.graph.bind("rdfs", RDFS)
    
    def add_components(self, components_df: pd.DataFrame) -> None:
        """
        Add machine components to the knowledge graph.
        """
        print("Adding components to KG...")
        
        for _, row in components_df.iterrows():
            comp_id = row['component_id']
            comp_uri = self.base[comp_id]
            
            self.graph.add((comp_uri, RDF.type, self.base.Component))
            self.graph.add((comp_uri, RDFS.label, Literal(row['name'])))
            self.graph.add((comp_uri, self.base.hasFunction, Literal(row['function'])))
            
            if pd.notna(row['parent_component']):
                parent_uri = self.base[row['parent_component']]
                self.graph.add((comp_uri, self.base.isPartOf, parent_uri))
                self.graph.add((parent_uri, self.base.hasPart, comp_uri))
        
        print(f"  Added {len(components_df)} components")
    
    def add_causes(self, causes_df: pd.DataFrame) -> None:
        """
        Add failure causes to the knowledge graph.
        """
        print("Adding causes to KG...")
        
        for _, row in causes_df.iterrows():
            cause_id = row['cause_id']
            cause_uri = self.base[cause_id]
            
            self.graph.add((cause_uri, RDF.type, self.base.Cause))
            self.graph.add((cause_uri, RDFS.label, Literal(row['name'])))
        
        print(f"  Added {len(causes_df)} causes")
    
    def add_symptoms(self, symptoms_df: pd.DataFrame) -> None:
        """
        Add observable symptoms to the knowledge graph.
        """
        print("Adding symptoms to KG...")
        
        for _, row in symptoms_df.iterrows():
            symptom_id = row['symptom_id']
            symptom_uri = self.base[symptom_id]
            
            self.graph.add((symptom_uri, RDF.type, self.base.Symptom))
            self.graph.add((symptom_uri, RDFS.label, Literal(row['name'])))
        
        print(f"  Added {len(symptoms_df)} symptoms")
    
    def add_procedures(self, procedures_df: pd.DataFrame) -> None:
        """
        Add maintenance procedures to the knowledge graph.
        """
        print("Adding procedures to KG...")
        
        for _, row in procedures_df.iterrows():
            proc_id = row['proc_id']
            proc_uri = self.base[proc_id]
            
            self.graph.add((proc_uri, RDF.type, self.base.Procedure))
            self.graph.add((proc_uri, RDFS.label, Literal(row['name'])))
            self.graph.add((proc_uri, self.base.targetsComponent, self.base[row['targets_component']]))
            self.graph.add((proc_uri, self.base.mitigatesCause, self.base[row['mitigates_cause']]))
            self.graph.add((proc_uri, self.base.effortHours, Literal(row['effort_h'], datatype=XSD.float)))
            self.graph.add((proc_uri, self.base.spareCost, Literal(row['spare_parts_cost_eur'], datatype=XSD.float)))
            self.graph.add((proc_uri, self.base.riskRating, Literal(row['risk_rating'], datatype=XSD.integer)))
        
        print(f"  Added {len(procedures_df)} procedures")
    
    def add_relations(self, relations_df: pd.DataFrame) -> None:
        """
        Add causal relationships between causes, symptoms, and components.
        """
        print("Adding relations to KG...")
        
        for _, row in relations_df.iterrows():
            subj = self.base[row['subj']]
            pred = row['pred']
            obj = self.base[row['obj']]
            
            if pred == 'causesSymptom':
                self.graph.add((subj, self.base.causesSymptom, obj))
            elif pred == 'affectsComponent':
                self.graph.add((subj, self.base.affectsComponent, obj))
        
        print(f"  Added {len(relations_df)} relations")
    
    def build_from_csv(self, data_dir: str = "data") -> None:
        """
        Build the complete knowledge graph from CSV files.
        """
        print("\nBuilding Knowledge Graph from CSV data...")
        data_dir = Path(data_dir)
        
        components = pd.read_csv(data_dir / "components.csv")
        causes = pd.read_csv(data_dir / "causes.csv")
        symptoms = pd.read_csv(data_dir / "symptoms.csv")
        procedures = pd.read_csv(data_dir / "procedures.csv")
        relations = pd.read_csv(data_dir / "relations.csv")
        
        self.add_components(components)
        self.add_causes(causes)
        self.add_symptoms(symptoms)
        self.add_procedures(procedures)
        self.add_relations(relations)
        
        print(f"\nKnowledge Graph built: {len(self.graph)} triples")
    
    def query_procedures_for_cause(self, cause: str) -> List[Dict]:
        """
        Query maintenance procedures that mitigate a specific cause.
        
        Uses SPARQL to find procedures linked to the given cause.
        
        Args:
            cause: Cause identifier (e.g., 'BearingWearHigh').
        
        Returns:
            List of dicts with keys: procedure_uri, name, component, 
            effort_hours, cost_eur, risk, cause.
        """
        query = f"""
        PREFIX maint: <http://example.org/maintenance/>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        
        SELECT ?proc ?name ?comp ?component ?effort ?cost ?risk
        WHERE {{
            ?proc rdf:type maint:Procedure .
            ?proc rdfs:label ?name .
            ?proc maint:mitigatesCause ?causeURI .
            ?proc maint:targetsComponent ?comp .
            ?proc maint:effortHours ?effort .
            ?proc maint:spareCost ?cost .
            ?proc maint:riskRating ?risk .
            
            OPTIONAL {{ ?comp rdfs:label ?component }}
            
            FILTER(STRENDS(STR(?causeURI), "{cause}") || CONTAINS(STR(?causeURI), "#{cause}"))
        }}
        ORDER BY ?risk ?cost
        """
        
        results = []
        for row in self.graph.query(query):
            comp_name = str(row.component) if row.component else str(row.comp).split('#')[-1]
            results.append({
                'procedure_uri': str(row.proc),
                'name': str(row.name),
                'component': comp_name,
                'effort_hours': float(row.effort),
                'cost_eur': float(row.cost),
                'risk': int(row.risk),
                "cause": cause
            })
        
        return results
    
    def get_all_procedures(self) -> List[Dict]:
        """
        Query all maintenance procedures from the knowledge graph.
        
        Returns:
            List of dicts with procedure details.
        """
        query = """
        PREFIX maint: <http://example.org/maintenance/>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        
        SELECT ?proc ?name ?comp ?component ?effort ?cost ?risk ?cause
        WHERE {
            ?proc rdf:type maint:Procedure .
            ?proc rdfs:label ?name .
            ?proc maint:mitigatesCause ?causeURI .
            ?proc maint:targetsComponent ?comp .
            ?proc maint:effortHours ?effort .
            ?proc maint:spareCost ?cost .
            ?proc maint:riskRating ?risk .
            
            OPTIONAL { ?comp rdfs:label ?component }
            OPTIONAL { ?causeURI rdfs:label ?cause }
        }
        ORDER BY ?risk ?cost
        """
        
        results = []
        for row in self.graph.query(query):
            comp_name = str(row.component) if row.component else str(row.comp).split('/')[-1]
            cause_name = str(row.cause) if row.cause else 'Unknown'
            results.append({
                'procedure_uri': str(row.proc),
                'name': str(row.name),
                'component': comp_name,
                'effort_hours': float(row.effort),
                'cost_eur': float(row.cost),
                'risk': int(row.risk),
                'cause': cause_name
            })
        
        return results
       
    def save_ontology(self, filepath: str = "models/ontology.ttl") -> None:
        """
        Save the knowledge graph to a Turtle file.
        
        Args:
            filepath: Path where the ontology will be saved.
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(filepath, format='turtle')
        print(f"Ontology saved to {filepath}")
    
    def load_ontology(self, filepath: str = "models/ontology.ttl") -> None:
        """
        Load a knowledge graph from a Turtle file.
        
        Args:
            filepath: Path to the saved ontology file.
        """
        self.graph.parse(filepath, format='turtle')
        print(f"Ontology loaded from {filepath}")
        print(f"Loaded {len(self.graph)} triples")

def build_knowledge_graph(data_dir: str = "data") -> MaintenanceKnowledgeGraph:
    """
    Build and return a complete knowledge graph from CSV data.
    """
    kg = MaintenanceKnowledgeGraph()
    kg.build_from_csv(data_dir)
    return kg
