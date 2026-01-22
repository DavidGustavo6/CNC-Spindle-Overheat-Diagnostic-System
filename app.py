import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import sys
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from src.bayesian_network import SpindleFailureBN
from src.knowledge_graph import MaintenanceKnowledgeGraph
from src.integration import HybridDiagnosticSystem
from src.train_models import train_bayesian_network_pipeline, build_knowledge_graph_from_data

st.set_page_config(
    page_title="CNC Spindle Diagnostic System",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "system" not in st.session_state:
    st.session_state.system = None

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .risk-high { color: #ff4444; font-weight: bold; }
    .risk-medium { color: #ffaa00; font-weight: bold; }
    .risk-low { color: #00aa00; font-weight: bold; }
    .recommendation-box {
        background-color: #f0f7ff;
        border-left: 4px solid #1E88E5;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    .cause-item {
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 4px;
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
@st.cache_resource
def load_system(use_em: bool = True):
    """
    Load or train the hybrid diagnostic system.
    """
    try:
        app_dir = Path(__file__).parent
        
        bn = SpindleFailureBN()
        bn_path = app_dir / "models" / "spindle_bn.pkl"
        kg_path = app_dir / "models" / "ontology.ttl"
    
        with st.spinner(f"Training new model..."):
            train_bayesian_network_pipeline(data_dir=str(app_dir / "data"), use_em=use_em)
            build_knowledge_graph_from_data(data_dir=str(app_dir / "data"))
        
        # Reload fresh
        bn = SpindleFailureBN()
        bn.load_model(str(bn_path))
        kg = MaintenanceKnowledgeGraph()
        kg.load_ontology(str(kg_path))
        return HybridDiagnosticSystem(bn, kg), f"✅ {'Hybrid' if use_em else 'MLE'} Model trained & loaded"
            
    except Exception as e:
        st.error(f"Error loading system: {e}")
        return None, str(e)

def save_diagnosis_result(result, evidence: dict) -> str:
    """Save diagnosis to JSON file."""
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = output_dir / f"diagnosis_{timestamp}.json"
    
    result_dict = {
        "timestamp": datetime.now().isoformat(),
        "input_evidence": evidence,
        "overheat_probability": float(result.overheat_probability),
        "likely_causes": [{"cause": c, "probability": float(p)} for c, p in result.likely_causes],
        "recommended_procedures": result.recommended_procedures,
        "expected_cost_eur": float(result.expected_cost),
    }
    
    with open(filepath, 'w') as f:
        json.dump(result_dict, f, indent=2)
    
    return str(filepath)

def create_gauge_chart(probability: float) -> go.Figure:
    """Create a gauge chart for overheat probability."""
    color = "#ff4444" if probability > 0.7 else "#ffaa00" if probability > 0.4 else "#00aa00"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        number={'suffix': "%", 'font': {'size': 40}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': color},
            'bgcolor': "white",
            'steps': [
                {'range': [0, 40], 'color': '#e8f5e9'},
                {'range': [40, 70], 'color': '#fff3e0'},
                {'range': [70, 100], 'color': '#ffebee'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 2},
                'thickness': 0.75,
                'value': probability * 100
            }
        },
        title={'text': "Overheat Risk", 'font': {'size': 16}}
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': "Arial"}
    )
    return fig

def create_causes_chart(causes: list) -> go.Figure:
    """Create a horizontal bar chart for cause probabilities."""
    df = pd.DataFrame(causes, columns=['Cause', 'Probability'])
    df['Probability'] = df['Probability'] * 100
    df = df.sort_values('Probability', ascending=True)
    
    colors = ['#ff4444' if p > 70 else '#ffaa00' if p > 40 else '#4CAF50' for p in df['Probability']]
    
    fig = go.Figure(go.Bar(
        x=df['Probability'],
        y=df['Cause'],
        orientation='h',
        marker_color=colors,
        text=[f"{p:.1f}%" for p in df['Probability']],
        textposition='outside'
    ))
    
    fig.update_layout(
        title="Root Cause Analysis",
        xaxis_title="Probability (%)",
        yaxis_title="",
        height=300,
        margin=dict(l=20, r=100, t=40, b=40),
        xaxis=dict(range=[0, 120]),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def create_cost_comparison_chart(procedures: list, expected_failure_cost: float) -> go.Figure:
    """Create a cost comparison chart."""
    if not procedures:
        return None
    
    names = [p['name'] for p in procedures[:4]]
    costs = [p['cost_eur'] for p in procedures[:4]]
    
    names.append("Do Nothing (Risk)")
    costs.append(expected_failure_cost)
    
    colors = ['#4CAF50' if c < expected_failure_cost else '#ff9800' for c in costs[:-1]]
    colors.append('#f44336')
    
    fig = go.Figure(go.Bar(
        x=names,
        y=costs,
        marker_color=colors,
        text=[f"€{c:.0f}" for c in costs],
        textposition='outside'
    ))
    
    max_cost = max(costs) * 1.25
    
    fig.update_layout(
        title="Cost-Benefit Analysis",
        xaxis_title="Action",
        yaxis_title="Cost (€)",
        height=300,
        margin=dict(l=20, r=20, t=60, b=80),
        yaxis=dict(range=[0, max_cost]),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig

def main():
    st.markdown('<p class="main-header">🔧 CNC Spindle Diagnostic System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Hybrid AI: Bayesian Network + Knowledge Graph for Intelligent Maintenance Decisions</p>', unsafe_allow_html=True)
    
    st.sidebar.title("Configuration")
    model_mode = st.sidebar.radio(
        "Training Method",
        ["EM (Hybrid - Latents)", "MLE (Data-Driven)"],
        help="EM uses latent variables (Complete Model). MLE uses only observed data (Simplified Model)."
    )

    use_em = True if "EM" in model_mode else False
    status = None

    if st.sidebar.button("Confirm",type="primary"):
        with st.spinner(f"Loading {model_mode} system..."):
            st.session_state.system, status = load_system(use_em=use_em)
    
        if status:
            st.sidebar.success(status)
        
        if st.session_state.system is None:
            st.error("Failed to load system. Please check the models.")
            return
    
    st.sidebar.title("Sensor Inputs")
    st.sidebar.markdown("---")
    
    st.sidebar.subheader("📊 Preset Scenarios")
    
    preset = st.sidebar.selectbox(
        "Select a scenario:",
        [
            "Custom Input",
            "🔴 Critical: All Symptoms (PDF Example)",
            "🟢 Normal: No Symptoms",
            "🟡 Bearing Issue: High Vibration",
            "🟡 Cooling Issue: Low Coolant Flow",
            "🟡 Fan/Temp Issue: High Temperature Only"
        ]
    )
    
    if preset == "🔴 Critical: All Symptoms (PDF Example)":
        temp_val, vib_val, cool_val = 85, 1.5, 0.3
        st.sidebar.info("📄 **PDF Example:** Vibration=high, CoolantFlow=low → Overheat≈0.72, Cause: BearingWear")
    elif preset == "🟢 Normal: No Symptoms":
        temp_val, vib_val, cool_val = 55, 0.6, 0.8
    elif preset == "🟡 Bearing Issue: High Vibration":
        temp_val, vib_val, cool_val = 65, 1.5, 0.7
    elif preset == "🟡 Cooling Issue: Low Coolant Flow":
        temp_val, vib_val, cool_val = 70, 0.6, 0.3
    elif preset == "🟡 Fan/Temp Issue: High Temperature Only":
        temp_val, vib_val, cool_val = 85, 0.6, 0.7
    else:
        temp_val, vib_val, cool_val = 65, 0.8, 0.6
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎛️ Manual Controls")
    
    temp_value = st.sidebar.slider(
        "🌡️ Spindle Temperature (°C)",
        min_value=40, max_value=100, value=int(temp_val),
        help="High: >73.8°C | Normal: 62.36-73.8°C | Low: <62.36°C"
    )
    
    vibration_value = st.sidebar.slider(
        "📳 Vibration Level (RMS)",
        min_value=0.2, max_value=2.0, value=float(vib_val), step=0.01,
        help="High: >1.147 | Normal: 0.837-1.147 | Low: <0.837"
    )
    
    coolant_value = st.sidebar.slider(
        "💧 Coolant Flow Rate",
        min_value=0.1, max_value=1.3, value=float(cool_val), step=0.01,
        help="Low: <0.416 | Normal: 0.416-0.643 | High: >0.643"
    )
    
    high_temp = 1 if temp_value >= 73.8 else 0
    high_vib = 1 if vibration_value >= 1.147 else 0
    low_coolant = 1 if coolant_value <= 0.416 else 0
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Detected Symptoms:**")
    
    symptoms_text = []
    if high_temp:
        symptoms_text.append("🔴 High Temperature")
    if high_vib:
        symptoms_text.append("🔴 High Vibration")
    if low_coolant:
        symptoms_text.append("🔴 Low Coolant Flow")
    
    if symptoms_text:
        for s in symptoms_text:
            st.sidebar.markdown(s)
    else:
        st.sidebar.markdown("🟢 All sensors normal")
    
    st.sidebar.markdown("---")
    run_diagnosis = st.sidebar.button("🔍 Run Diagnosis", type="primary")
    
    if run_diagnosis:
        evidence = {
            'HighSpindleTemp': high_temp,
            'HighVibration': high_vib,
            'LowCoolantFlow': low_coolant
        }
        
        with st.spinner("Analyzing sensor data..."):
            diagnosis = st.session_state.system.diagnose_with_recommendations(evidence)
        
        json_path = save_diagnosis_result(diagnosis, evidence)
        
        risk_level = "HIGH" if diagnosis.overheat_probability > 0.7 else "MEDIUM" if diagnosis.overheat_probability > 0.4 else "LOW"
        risk_class = f"risk-{risk_level.lower()}"
        expected_failure_cost = diagnosis.overheat_probability * 2000
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.plotly_chart(create_gauge_chart(diagnosis.overheat_probability), use_container_width=True)
        
        with col2:
            st.metric("Risk Level", risk_level, 
                     delta="Action Required" if risk_level == "HIGH" else "Monitor" if risk_level == "MEDIUM" else "Normal")
            st.metric("Expected Failure Cost", f"€{expected_failure_cost:.2f}",
                     help="Risk × €2000 (typical failure cost)")
        
        with col3:
            if diagnosis.recommended_procedures:
                top = diagnosis.recommended_procedures[0]
                if top['cost_eur'] < expected_failure_cost:
                    st.metric("Recommended Action", top['name'])
                    st.metric("Action Cost", f"€{top['cost_eur']:.0f}", 
                             delta=f"Saves €{expected_failure_cost - top['cost_eur']:.0f}", delta_color="normal")
                else:
                    st.metric("Recommended Action", "Continue Operation")
                    st.metric("Reason", "Low risk - monitoring advised")
        
        st.markdown("---")
        
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.plotly_chart(create_causes_chart(diagnosis.likely_causes), use_container_width=True)
        
        with col_right:
            cost_chart = create_cost_comparison_chart(diagnosis.recommended_procedures, expected_failure_cost)
            if cost_chart:
                st.plotly_chart(cost_chart, use_container_width=True)
        
        st.markdown("---")
        st.subheader("📋 Detailed Diagnosis Report")
        
        active_symptoms = [k for k, v in evidence.items() if v == 1]
        symptom_display = ", ".join(active_symptoms) if active_symptoms else "No abnormal symptoms detected"
        
        report_col1, report_col2 = st.columns(2)
        
        with report_col1:
            st.markdown("#### 🔍 Input Analysis")
            st.markdown(f"""
            **Observed Symptoms:** {symptom_display}
            
            **Sensor Readings:**
            - Temperature: {temp_value}°C {'🔴' if high_temp else '🟢'}
            - Vibration: {vibration_value} RMS {'🔴' if high_vib else '🟢'}
            - Coolant Flow: {coolant_value} {'🔴' if low_coolant else '🟢'}
            """)
            
            st.markdown("#### 🎯 Root Cause Ranking")
            for i, (cause, prob) in enumerate(diagnosis.likely_causes, 1):
                emoji = "🔴" if prob > 0.7 else "🟡" if prob > 0.3 else "🟢"
                st.markdown(f"{i}. {emoji} **{cause}**: {prob:.1%}")
        
        with report_col2:
            st.markdown("#### 💡 Recommendation")
            
            if diagnosis.recommended_procedures:
                top = diagnosis.recommended_procedures[0]
                if top['cost_eur'] < expected_failure_cost:
                    st.success(f"""
                    **Action:** {top['name']}
                    
                    - **Target Component:** {top['component'].split('/')[-1]}
                    - **Effort:** {top['effort_hours']:.1f} hours
                    - **Cost:** €{top['cost_eur']:.0f}
                    - **Risk Level:** {top['risk']}/10
                    - **Addresses:** {top['cause']}
                    
                    **Rationale:** Procedure cost (€{top['cost_eur']:.0f}) < Expected failure cost (€{expected_failure_cost:.0f})
                    """)
                else:
                    st.info(f"""
                    **Action:** Continue Operation / Monitor
                    
                    **Rationale:** Current risk level is acceptable. Expected failure cost (€{expected_failure_cost:.0f}) 
                    is lower than maintenance cost (€{top['cost_eur']:.0f}).
                    """)
            
            st.markdown("#### 🔧 Available Procedures")
            if diagnosis.recommended_procedures:
                proc_df = pd.DataFrame([{
                    'Procedure': p['name'],
                    'Hours': p['effort_hours'],
                    'Cost (€)': p['cost_eur'],
                    'Risk': f"{p['risk']}/10",
                    'Addresses': p['cause']
                } for p in diagnosis.recommended_procedures])
                st.dataframe(proc_df, hide_index=True, width='stretch')
        
        st.caption(f"💾 Result saved to: `{json_path}`")
    
    else:
        st.info("👈 Configure sensor inputs in the sidebar and click **Run Diagnosis** to analyze the spindle condition.")
        
        with st.expander("ℹ️ About This System", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                ### 🧠 Bayesian Network
                - **Purpose:** Probabilistic reasoning under uncertainty
                - **Latent Variables:** BearingWear, FanFault, CloggedFilter, CoolingEfficiency
                - **Observable:** Temperature, Vibration, Coolant Flow
                - **Training:** Expectation-Maximization (EM) algorithm
                - **Inference:** Variable Elimination
                """)
            
            with col2:
                st.markdown("""
                ### 📊 Knowledge Graph
                - **Format:** RDF/Turtle with SPARQL queries
                - **Contains:** Components, Causes, Symptoms, Procedures
                - **Procedures:** ReplaceBearing, RepairFan, CleanFilter, FlushCoolant
                - **Attributes:** Effort (hours), Cost (€), Risk rating
                """)
            
            st.markdown("""
            ### 🔄 Integration Pipeline
            1. **Sensor Input** → Discretize to symptoms (High/Normal/Low)
            2. **BN Inference** → Overheat probability + likely causes
            3. **KG Query** → Lookup procedures for top causes
            4. **Decision Logic** → Cost-benefit analysis (procedure cost vs. expected failure cost €2000)
            5. **Recommendation** → Actionable, explainable output
            """)

if __name__ == "__main__":
    main()
