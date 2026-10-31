from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
AI4I_FEATURES = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
NASA_FEATURES = ["RMS", "Kurtosis", "Dominant Frequency (Hz)"]

st.set_page_config(page_title="MachineGuard | Predictive Intelligence", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")

# ---------- Visual system ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#08111f; --panel:#101d2e; --panel2:#13243a; --line:#20344c; --muted:#8ea3bb; --text:#edf4fb; --cyan:#45d6d0; --blue:#5c9dff; }
html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #122844 0%, #08111f 48%, #07101c 100%); color:var(--text); }
.block-container { max-width:1450px; padding-top:1.4rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1929,#091321); border-right:1px solid #20344c; }
[data-testid="stSidebar"] * { color:#dce8f5; }
h1,h2,h3 { letter-spacing:-.04em; color:#f4f8fc; }
p, label, .stMarkdown { color:#d5e1ee; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,#14263b,#0e1b2b); border:1px solid #263e58; padding:17px 18px; border-radius:16px; }
div[data-testid="stMetricLabel"] { color:#93aac2; }
div[data-testid="stMetricValue"] { color:#f5fbff; }
.stButton>button, .stDownloadButton>button { border-radius:11px; border:1px solid #3a647d; background:linear-gradient(90deg,#167d86,#245b9c); color:white; font-weight:800; min-height:44px; }
.stButton>button:hover, .stDownloadButton>button:hover { border-color:#55e2db; color:white; }
div[data-testid="stForm"] { background:#101d2e; border:1px solid #263e58; border-radius:18px; padding:20px; }
div[data-testid="stExpander"] { background:#101d2e; border:1px solid #263e58; border-radius:14px; }
.stTabs [data-baseweb="tab"] { color:#b7c9dc; font-weight:700; }
.stTabs [aria-selected="true"] { color:#55e2db !important; }
div[data-testid="stDataFrame"] { border:1px solid #263e58; border-radius:12px; overflow:hidden; }
hr { border-color:#243a52; }
.smallcaps { color:#69dcd5; font-family:'DM Mono',monospace; font-size:11px; letter-spacing:2px; text-transform:uppercase; }
.hero { background:linear-gradient(110deg,rgba(20,48,72,.96),rgba(12,29,47,.96)); border:1px solid #2b4c68; border-radius:22px; padding:27px 30px; margin-bottom:18px; }
.hero-title { font-size:36px; font-weight:800; line-height:1.12; color:#f5fbff; letter-spacing:-1.8px; }
.hero-sub { color:#a9bfd4; font-size:14px; margin-top:8px; }
.pill { display:inline-block; padding:5px 10px; border-radius:99px; border:1px solid #376078; background:#112d42; color:#77e4dd; font-size:11px; font-family:'DM Mono',monospace; letter-spacing:.7px; margin-right:6px; }
.panel { background:linear-gradient(145deg,#122238,#0e1a2a); border:1px solid #263e58; border-radius:17px; padding:18px 20px; }
.panel-title { color:#8ea9c4; font-size:11px; letter-spacing:1.5px; text-transform:uppercase; font-family:'DM Mono',monospace; }
.panel-value { color:#f4f9ff; font-size:25px; font-weight:800; margin-top:7px; }
.panel-note { color:#8fa8c1; font-size:12px; margin-top:3px; }
.status-normal { color:#58dfae; }
.status-failure { color:#ff6d7a; }
.status-alert { color:#ffc36a; }
</style>
""", unsafe_allow_html=True)

# ---------- Data / model utilities ----------
@st.cache_resource(show_spinner=False)
def load_model(path_str):
    return joblib.load(path_str)

def model_at(filename):
    path = MODEL_DIR / filename
    return load_model(str(path)) if path.exists() else None

def class_one_score(model, frame):
    if model is None or not hasattr(model, "predict_proba") or 1 not in list(model.classes_):
        return None
    return float(model.predict_proba(frame)[0][list(model.classes_).index(1)])

def chart_layout(fig, height=340):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope", color="#d8e5f2", size=12),
        margin=dict(l=15,r=15,t=55,b=20), legend=dict(orientation="h",y=1.12,x=0),
        xaxis=dict(gridcolor="#20344c", zerolinecolor="#20344c"),
        yaxis=dict(gridcolor="#20344c", zerolinecolor="#20344c"),
    )
    return fig

def section_title(kicker, title, subtitle=None):
    st.markdown(f'<div class="smallcaps">{kicker}</div><h2 style="margin:3px 0 2px 0">{title}</h2>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)

def kpi(label, value, note):
    st.markdown(f'<div class="panel"><div class="panel-title">{label}</div><div class="panel-value">{value}</div><div class="panel-note">{note}</div></div>', unsafe_allow_html=True)

METRICS = pd.DataFrame([
    {"Dataset":"AI4I 2020","Algorithm":"Random Forest","Accuracy":.9810,"Precision":.7273,"Recall":.7059,"F1-score":.7164,"ROC-AUC":.9727,"PR-AUC":.7737},
    {"Dataset":"AI4I 2020","Algorithm":"Isolation Forest","Accuracy":.8795,"Precision":.0939,"Recall":.2941,"F1-score":.1423,"ROC-AUC":.8162,"PR-AUC":.1244},
    {"Dataset":"NASA IMS","Algorithm":"Random Forest","Accuracy":.8333,"Precision":.5701,"Recall":.7011,"F1-score":.6289,"ROC-AUC":.9129,"PR-AUC":.6955},
    {"Dataset":"NASA IMS","Algorithm":"Isolation Forest","Accuracy":.7639,"Precision":.1739,"Recall":.0460,"F1-score":.0727,"ROC-AUC":.6053,"PR-AUC":.2736},
])
CONFUSION = {
    "AI4I 2020 · Random Forest": np.array([[1914,18],[20,48]]),
    "AI4I 2020 · Isolation Forest": np.array([[1739,193],[48,20]]),
    "NASA IMS · Random Forest": np.array([[299,46],[26,61]]),
}
FEATURE_IMPORTANCE = {
    "AI4I 2020": pd.DataFrame({"Feature":["Torque","Air temperature","Rotational speed","Process temperature","Tool wear"],"Importance":[2.4205,1.7487,1.7357,-1.1989,.8723]}),
}

# ---------- Header / navigation ----------
ai_rf = model_at("ai4i_random_forest.pkl")
nasa_rf = model_at("nasa_random_forest.pkl")
pages = ["Command Center", "Live Diagnostics", "Model Intelligence", "Batch Inspection", "Project Architecture"]
with st.sidebar:
    st.markdown('<div class="smallcaps">MACHINEGUARD / CONTROL</div>', unsafe_allow_html=True)
    st.markdown("## ⚙️ MachineGuard")
    st.caption("Predictive maintenance intelligence")
    page = st.radio("WORKSPACE", pages, label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="smallcaps">MODEL SERVICES</div>', unsafe_allow_html=True)
    st.markdown(f"**AI4I Random Forest**  {'🟢 Online' if ai_rf is not None else '⚪ Offline'}")
    st.markdown(f"**NASA Random Forest**  {'🟢 Online' if nasa_rf is not None else '⚪ Offline'}")
    st.markdown("**Evaluation models**  🟢 4 / 4")
    st.divider()
    st.caption("MACHINEGUARD • ML SYSTEMS LAB")
    st.caption("Build · Observe · Diagnose")

st.markdown('<div class="hero"><div class="smallcaps">INDUSTRIAL ANALYTICS PLATFORM&nbsp;&nbsp; / &nbsp;&nbsp; PREDICTIVE MAINTENANCE</div><div class="hero-title">MachineGuard</div><div class="hero-sub">Machine-condition intelligence through supervised classification, anomaly detection and interactive analytics.</div><div style="margin-top:15px"><span class="pill">AI4I 2020</span><span class="pill">NASA IMS</span><span class="pill">4 MODEL EXPERIMENTS</span><span class="pill">STREAMLIT + PLOTLY</span></div></div>', unsafe_allow_html=True)

# ---------- Pages ----------
if page == "Command Center":
    section_title("01 / SYSTEM OVERVIEW", "Command center", "A consolidated view of the four model experiments and current inference services.")
    a,b,c,d = st.columns(4)
    with a: kpi("MODEL EXPERIMENTS","04","2 algorithms × 2 datasets")
    with b: kpi("DATA SOURCES","02","AI4I 2020 · NASA IMS")
    with c: kpi("TOP AI4I ACCURACY","98.10%","AI4I Random Forest")
    with d: kpi("TOP AI4I ROC–AUC","0.973","AI4I Random Forest")
    st.write("")
    left,right = st.columns([1.35,1])
    with left:
        st.markdown('<div class="panel-title">MODEL PERFORMANCE SNAPSHOT</div>', unsafe_allow_html=True)
        metric = st.selectbox("Choose performance metric", ["Accuracy","Precision","Recall","F1-score","ROC-AUC","PR-AUC"], key="overview_metric")
        fig = px.bar(METRICS, x="Dataset", y=metric, color="Algorithm", barmode="group", text_auto=".3f",
                     color_discrete_sequence=["#4bd4cd","#6199f5"], title=f"{metric} across all four experiments")
        fig.update_yaxes(range=[0,1], tickformat=".0%")
        st.plotly_chart(chart_layout(fig,380), use_container_width=True)
    with right:
        st.markdown('<div class="panel-title">MODEL PORTFOLIO</div>', unsafe_allow_html=True)
        for ds, alg, desc in [
            ("AI4I 2020","Random Forest","Supervised failure classification"),
            ("AI4I 2020","Isolation Forest","Unsupervised anomaly detection"),
            ("NASA IMS","Random Forest","Supervised degradation classification"),
            ("NASA IMS","Isolation Forest","Unsupervised vibration anomaly detection")]:
            st.markdown(f'<div class="panel" style="padding:12px 15px;margin:9px 0"><div style="display:flex;justify-content:space-between"><b>{alg}</b><span class="pill">{ds}</span></div><div class="panel-note">{desc}</div></div>',unsafe_allow_html=True)
    st.divider()
    section_title("02 / WORKFLOW", "From sensor signal to maintenance insight")
    steps = st.columns(5)
    labels = [("01","DATA INGESTION","AI4I + NASA IMS"),("02","PREPROCESSING","Cleaning & feature prep"),("03","MODEL TRAINING","RF + Isolation Forest"),("04","EVALUATION","Metrics & diagnostics"),("05","DECISION SUPPORT","Interactive dashboard")]
    for col,(num,title,desc) in zip(steps,labels):
        with col:
            st.markdown(f'<div class="panel"><div class="smallcaps">{num}</div><b>{title}</b><div class="panel-note">{desc}</div></div>',unsafe_allow_html=True)
    st.caption("The AI4I and NASA datasets are analysed independently; their feature spaces and labels are not merged.")

elif page == "Live Diagnostics":
    section_title("03 / LIVE DIAGNOSTICS", "Machine health test", "Enter operating and vibration features to run the available supervised models.")
    tab_ai, tab_nasa = st.tabs(["AI4I · Operating parameters","NASA IMS · Vibration features"])
    with tab_ai:
        with st.form("ai4i_form"):
            st.markdown("#### Machine operating conditions")
            c1,c2,c3 = st.columns(3)
            air = c1.number_input("Air temperature (K)",250.0,350.0,298.5,.1)
            process = c1.number_input("Process temperature (K)",250.0,400.0,308.5,.1)
            rpm = c2.number_input("Rotational speed (rpm)",0,10000,1500,10)
            torque = c2.number_input("Torque (Nm)",0.0,200.0,40.0,1.0)
            wear = c3.number_input("Tool wear (min)",0,1000,100,5)
            submit_ai = st.form_submit_button("ANALYSE AI4I CONDITION",use_container_width=True)
        if submit_ai:
            if ai_rf is None:
                st.info("Place ai4i_random_forest.pkl in the models folder to enable inference.")
            else:
                X = pd.DataFrame([[air,process,rpm,torque,wear]],columns=AI4I_FEATURES)
                pred = int(ai_rf.predict(X)[0]); score = class_one_score(ai_rf,X)
                label = "FAILURE CLASS" if pred == 1 else "NORMAL CLASS"
                color = "#ff6d7a" if pred == 1 else "#58dfae"
                st.markdown(f'<div class="panel"><div class="panel-title">AI4I RANDOM FOREST OUTPUT</div><div class="panel-value" style="color:{color}">{label}</div><div class="panel-note">Predicted class: {pred}</div></div>',unsafe_allow_html=True)
                m1,m2 = st.columns(2)
                m1.metric("Predicted class",pred)
                m2.metric("Class-1 model score",f"{score:.1%}" if score is not None else "Not available")
                st.plotly_chart(chart_layout(px.bar(pd.DataFrame({"Feature":AI4I_FEATURES,"Value":[air,process,rpm,torque,wear]}),x="Feature",y="Value",color="Feature",title="Submitted AI4I feature values"),300),use_container_width=True)
    with tab_nasa:
        with st.form("nasa_form"):
            st.markdown("#### Vibration-derived features")
            n1,n2,n3 = st.columns(3)
            rms = n1.number_input("Vibration RMS",0.0,1000.0,.16,format="%.5f")
            kurt = n2.number_input("Kurtosis",-100.0,1000.0,3.0,format="%.4f")
            freq = n3.number_input("Dominant frequency (Hz)",0.0,10240.0,1011.0,1.0)
            submit_nasa = st.form_submit_button("ANALYSE NASA VIBRATION",use_container_width=True)
        if submit_nasa:
            if nasa_rf is None:
                st.info("Place nasa_random_forest.pkl in the models folder to enable inference.")
            else:
                X = pd.DataFrame([[rms,kurt,freq]],columns=NASA_FEATURES)
                pred = int(nasa_rf.predict(X)[0]); score = class_one_score(nasa_rf,X)
                label = "PROVISIONAL DEGRADATION CLASS" if pred == 1 else "BASELINE CLASS"
                color = "#ffc36a" if pred == 1 else "#58dfae"
                st.markdown(f'<div class="panel"><div class="panel-title">NASA RANDOM FOREST OUTPUT</div><div class="panel-value" style="color:{color}">{label}</div><div class="panel-note">Predicted class: {pred}</div></div>',unsafe_allow_html=True)
                m1,m2 = st.columns(2)
                m1.metric("Predicted class",pred)
                m2.metric("Class-1 model score",f"{score:.1%}" if score is not None else "Not available")
                st.plotly_chart(chart_layout(px.bar(pd.DataFrame({"Feature":NASA_FEATURES,"Value":[rms,kurt,freq]}),x="Feature",y="Value",color="Feature",title="Submitted NASA vibration features"),300),use_container_width=True)
    st.caption("AI4I and NASA inference are displayed independently. Class scores are model outputs, not calibrated real-world failure probabilities.")

elif page == "Model Intelligence":
    section_title("04 / MODEL INTELLIGENCE", "Compare the four experiments", "Interactive evaluation explorer with metric comparison and diagnostic matrices.")
    c1,c2 = st.columns([1,1])
    with c1: ds_filter = st.multiselect("Dataset",["AI4I 2020","NASA IMS"],default=["AI4I 2020","NASA IMS"])
    with c2: metric_filter = st.selectbox("Primary metric",["Accuracy","Precision","Recall","F1-score","ROC-AUC","PR-AUC"])
    view = METRICS[METRICS.Dataset.isin(ds_filter)]
    fig = px.bar(view,x="Algorithm",y=metric_filter,color="Dataset",barmode="group",text_auto=".3f",
                 color_discrete_sequence=["#4bd4cd","#6199f5"],title=f"{metric_filter} comparison")
    fig.update_yaxes(range=[0,1],tickformat=".0%")
    st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    st.markdown("#### Full evaluation matrix")
    fmt = METRICS.copy()
    for col in ["Accuracy","Precision","Recall","F1-score","ROC-AUC","PR-AUC"]: fmt[col] = fmt[col].map(lambda x:f"{x:.3f}")
    st.dataframe(fmt,use_container_width=True,hide_index=True)
    st.divider()
    left,right = st.columns([1,1])
    with left:
        st.markdown("#### Metric profile")
        chosen = st.selectbox("Select model",METRICS.apply(lambda r:f'{r["Dataset"]} · {r["Algorithm"]}',axis=1).tolist())
        row = METRICS[METRICS.apply(lambda r:f'{r["Dataset"]} · {r["Algorithm"]}'==chosen,axis=1)].iloc[0]
        profile = pd.DataFrame({"Metric":["Accuracy","Precision","Recall","F1-score","ROC-AUC","PR-AUC"],"Score":[row[x] for x in ["Accuracy","Precision","Recall","F1-score","ROC-AUC","PR-AUC"]]})
        fig = px.line_polar(profile,r="Score",theta="Metric",line_close=True,range_r=[0,1],title=chosen)
        fig.update_traces(fill="toself",line_color="#4bd4cd")
        st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    with right:
        st.markdown("#### Confusion matrix explorer")
        cm_name = st.selectbox("Available recorded matrices",list(CONFUSION.keys()))
        cm = CONFUSION[cm_name]
        fig = go.Figure(data=go.Heatmap(z=cm,x=["Predicted normal","Predicted positive"],y=["Actual normal","Actual positive"],text=cm,texttemplate="%{text}",colorscale=[[0,"#12243a"],[.5,"#216c83"],[1,"#55d8ce"]],showscale=False))
        fig.update_layout(title=cm_name+" · Confusion matrix")
        st.plotly_chart(chart_layout(fig,390),use_container_width=True)
    st.divider()
    st.markdown("#### Feature contribution")
    ai_imp = FEATURE_IMPORTANCE["AI4I 2020"].sort_values("Importance")
    fig = px.bar(ai_imp,x="Importance",y="Feature",orientation="h",text_auto=".3f",title="AI4I Random Forest feature importance",color="Importance",color_continuous_scale=["#426b9b","#4bd4cd"])
    st.plotly_chart(chart_layout(fig,320),use_container_width=True)
    st.caption("NASA labels in this experiment were generated using a timestamp-based degradation assumption. Interpret NASA metrics as provisional experimental results.")

elif page == "Batch Inspection":
    section_title("05 / BATCH INSPECTION", "Analyse a machine-record file", "Upload a CSV containing the feature columns for both model pipelines.")
    st.markdown('<div class="panel"><div class="panel-title">REQUIRED CSV FIELDS</div><div class="panel-note">AI4I: Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]<br>NASA: RMS, Kurtosis, Dominant Frequency (Hz)</div></div>',unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload CSV file",type=["csv"],label_visibility="collapsed")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.markdown("#### File preview")
            st.dataframe(data.head(8),use_container_width=True)
            chosen_models = st.multiselect("Select inference pipelines",["AI4I Random Forest","NASA Random Forest"],default=["AI4I Random Forest","NASA Random Forest"])
            if st.button("RUN BATCH ANALYSIS",type="primary",use_container_width=True):
                result = data.copy()
                ran = False
                if "AI4I Random Forest" in chosen_models and ai_rf is not None:
                    missing = [x for x in AI4I_FEATURES if x not in result.columns]
                    if not missing:
                        result["AI4I_RF_Prediction"] = ai_rf.predict(result[AI4I_FEATURES]).astype(int); ran=True
                if "NASA Random Forest" in chosen_models and nasa_rf is not None:
                    missing_n = [x for x in NASA_FEATURES if x not in result.columns]
                    if not missing_n:
                        result["NASA_RF_Provisional_Prediction"] = nasa_rf.predict(result[NASA_FEATURES]).astype(int); ran=True
                if ran:
                    st.session_state["batch_result"] = result
                    st.success(f"Analysis complete · {len(result):,} records processed")
                else:
                    st.info("The selected model files or their required feature columns are not available in this workspace.")
            if "batch_result" in st.session_state:
                out = st.session_state["batch_result"]
                st.markdown("#### Prediction results")
                st.dataframe(out,use_container_width=True)
                pred_cols = [c for c in out.columns if c.endswith("_Prediction")]
                if pred_cols:
                    chart_data = out[pred_cols].apply(pd.Series.value_counts).fillna(0).T
                    chart_data.index = [x.replace("_Prediction","").replace("_"," ") for x in chart_data.index]
                    chart_data = chart_data.rename(columns={0:"Class 0",1:"Class 1"}).reset_index(names="Model")
                    long = chart_data.melt(id_vars="Model",var_name="Predicted class",value_name="Records")
                    st.plotly_chart(chart_layout(px.bar(long,x="Model",y="Records",color="Predicted class",barmode="group",text_auto=True,title="Predicted class distribution"),340),use_container_width=True)
                st.download_button("DOWNLOAD ENRICHED CSV",out.to_csv(index=False).encode("utf-8"),"machineguard_predictions.csv","text/csv",use_container_width=True)
        except Exception as exc:
            st.error(f"Unable to read this CSV: {exc}")

elif page == "Project Architecture":
    section_title("06 / SYSTEM DESIGN", "Project architecture", "A structured view of the end-to-end MachineGuard workflow.")
    stages = [
        ("01","DATA SOURCES","AI4I 2020 operating-condition records<br>NASA IMS bearing vibration records"),
        ("02","FEATURE ENGINEERING","AI4I: temperature, speed, torque, tool wear<br>NASA: RMS, kurtosis, dominant frequency"),
        ("03","MODEL LAYER","Random Forest · supervised classification<br>Isolation Forest · unsupervised anomaly detection"),
        ("04","EVALUATION LAYER","Accuracy · Precision · Recall · F1<br>ROC-AUC · PR-AUC · Confusion matrices"),
        ("05","APPLICATION LAYER","Streamlit interface · Plotly analytics<br>Single-record inference · Batch CSV inspection"),
    ]
    for i,(num,title,desc) in enumerate(stages):
        st.markdown(f'<div class="panel" style="margin:12px 0;display:flex;gap:20px;align-items:center"><div style="font-family:DM Mono;color:#53d9d1;font-size:22px">{num}</div><div style="min-width:220px;font-weight:800">{title}</div><div class="panel-note">{desc}</div></div>',unsafe_allow_html=True)
        if i < len(stages)-1: st.markdown('<div style="margin-left:22px;color:#4bd4cd">↓</div>',unsafe_allow_html=True)
    st.divider()
    st.markdown("#### Model and dataset mapping")
    mapping = pd.DataFrame([
        ["AI4I 2020","Random Forest","Supervised","5 operating-condition features"],
        ["AI4I 2020","Isolation Forest","Unsupervised","5 operating-condition features"],
        ["NASA IMS","Random Forest","Supervised","3 vibration-derived features"],
        ["NASA IMS","Isolation Forest","Unsupervised","3 vibration-derived features"],
    ],columns=["Dataset","Algorithm","Learning approach","Input representation"])
    st.dataframe(mapping,use_container_width=True,hide_index=True)
    st.markdown("#### Current inference services")
    st.write("The interactive single-record and batch inference controls connect to the exported AI4I Random Forest and NASA Random Forest files. All four trained experiments are represented in Model Intelligence.")
