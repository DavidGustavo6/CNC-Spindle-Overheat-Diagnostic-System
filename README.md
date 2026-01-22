# CNC Spindle Overheat Diagnostic System

**Hybrid AI System combining Bayesian Networks and Knowledge Graphs for Industrial Equipment Failure Diagnosis**

---

## Overview

This project implements an intelligent diagnostic system for CNC milling machine spindle overheat detection. It combines two AI approaches:

1. **Bayesian Network (BN)**: Probabilistic reasoning for causal inference with latent variables
2. **Knowledge Graph (KG)**: Domain knowledge representation using RDF/SPARQL

The system provides:
- Real-time overheat probability estimation
- Root cause identification (even for hidden/latent causes)
- Cost-benefit optimized maintenance recommendations
- Explainable AI decisions

---

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the System

**Option A: Interactive Web App (Streamlit)**
```bash
streamlit run app.py
```
Opens at http://localhost:8501 with:
- Slider controls for sensor inputs
- Preset diagnostic scenarios
- Visual risk gauge and charts
- Cost-benefit analysis display

**Option B: Command Line Interface**
```bash
# Full pipeline: train, evaluate, and run diagnosis
python main.py --all

# Run specific diagnosis with custom parameters
python main.py --diagnose --high-temp 1 --high-vib 1 --low-coolant 0

# Train models only
python main.py --train

# Evaluate model only
python main.py --evaluate

# Force retrain existing models
python main.py --all --force-train
```

### 3. Generate Presentation Materials
```bash
python scripts/generate_presentation_materials.py
```
Outputs to `results/presentation/` with plots for evaluation metrics, scenarios, BN structure, etc.

---

## Project Structure

```
TSI_PROJ/
├── data/                       # CSV datasets
│   ├── telemetry.csv           # 103,680 sensor readings
│   ├── labels.csv              # Ground truth labels
│   ├── components.csv          # Spindle component hierarchy
│   ├── causes.csv              # Failure cause definitions
│   ├── symptoms.csv            # Observable symptoms
│   ├── procedures.csv          # Maintenance procedures
│   └── relations.csv           # Causal relationships
│
├── src/                        # Core modules
│   ├── data_preprocessing.py   # Data loading & discretization
│   ├── bayesian_network.py     # BN creation, learning, inference
│   ├── knowledge_graph.py      # RDF graph & SPARQL queries
│   ├── integration.py          # Hybrid diagnostic system
│   ├── train_models.py         # Training pipeline
│   └── evaluate.py             # Model evaluation & metrics
│
├── scripts/                    # Utility scripts
│   ├── generate_presentation_materials.py
│   ├── gen_data_overview.py
│   ├── gen_bn_visualizations.py
│   ├── gen_kg_analysis.py
│   ├── gen_evaluation_plots.py
│   ├── gen_scenario_demos.py
│   └── gen_integration_diagram.py
│
├── models/                     # Trained models (generated)
│   ├── spindle_bn.pkl          # Bayesian Network
│   └── ontology.ttl            # Knowledge Graph
│
├── results/                    # Output files
│   ├── presentation/           # Plots for slides
│   └── diagnosis_*.json        # Saved diagnoses
│
├── app.py                      # Streamlit web interface
├── main.py                     # CLI entry point
├── requirements.txt
└── README.md
```

---

## System Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Sensor Input   │     │  Discretize to  │
│  (Temp, Vib,    │────▶│  Symptoms       │
│   Coolant)      │     │  (High/Low)     │
└─────────────────┘     └────────┬────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
          ┌─────────────────┐       ┌─────────────────┐
          │ Bayesian Network│       │ Knowledge Graph │
          │ • P(Overheat)   │       │ • SPARQL Query  │
          │ • P(Cause|Symp) │       │ • Procedures    │
          └────────┬────────┘       └────────┬────────┘
                   │                          │
                   └────────────┬─────────────┘
                                ▼
                    ┌─────────────────────┐
                    │   Decision Logic    │
                    │ Cost-Benefit        │
                    │ (Proc Cost vs       │
                    │  Failure×€2000)     │
                    └──────────┬──────────┘
                               ▼
                    ┌─────────────────────┐
                    │   Recommendation    │
                    │ "ReplaceBearing     │
                    │  (6h, €600)"        │
                    └─────────────────────┘
```

---

## Bayesian Network Details

### Structure
- **Latent Variables (Hidden)**: BearingWearHigh, FanFault, CloggedFilter, LowCoolingEfficiency
- **Observable Symptoms**: HighSpindleTemp, HighVibration, LowCoolantFlow
- **Target**: SpindleOverheat

### Learning Algorithms
- **EM (Expectation-Maximization)**: For latent variable parameter learning
- **MLE (Maximum Likelihood)**: For observable variables

### Inference
- **Variable Elimination**: Exact probabilistic inference
- Computes P(Overheat | evidence) and P(Cause | symptoms)

---

## Knowledge Graph Details

- **Format**: RDF/Turtle with SPARQL queries
- **Classes**: Component, Cause, Symptom, Procedure
- **71 triples** defining domain knowledge

### Example SPARQL Query
```sparql
SELECT ?procedure WHERE {
    ?proc maint:mitigatesCause maint:BearingWearHigh .
    ?proc rdfs:label ?procedure .
}
```

---

## Model Performance

| Metric | Value |
|--------|-------|
| ROC AUC | 0.938 |
| Accuracy | 86.5% |
| Recall (Overheat) | 88.1% |
| F1-Score | 0.754 |

---

## Example Output

```
Scenario: High Temp + High Vibration

**Overheat Risk:** HIGH (79.3% probability)
**Expected Failure Cost:** €1586.95

**Likely Causes:**
  - BearingWearHigh: 99.9%
  - FanFault: 98.6%

**Recommended Action:** ReplaceBearing
  - Cost: €600 < Expected failure €1587
  - Effort: 6.0 hours
  - Risk: 3/10
```

---

## Technology Stack

- **Bayesian Networks**: pgmpy
- **Knowledge Graphs**: rdflib (RDF/SPARQL)
- **Data Processing**: pandas, numpy
- **Evaluation**: scikit-learn
- **Visualization**: matplotlib, seaborn, plotly
- **Web Interface**: Streamlit

---

## Authors

- **David Gustavo de Campos Carvalho**
- **Nelson José de Oliveira Neto**
- **Gabriel Boia Amaral Cardoso de Oliveira**

Master's in Artificial Intelligence - TSI Course

