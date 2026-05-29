import streamlit as st
import numpy as np
import joblib
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor | AdaBoost",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #784212 0%, #d35400 55%, #e67e22 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(211,84,0,0.28);
    }
    .main-header h1 { color: white; margin: 0; font-size: 2rem; font-weight: 700; }
    .main-header p  { color: rgba(255,255,255,0.85); margin: 0.4rem 0 0; font-size: 1rem; }

    .result-positive {
        background: linear-gradient(135deg, #fef9f0, #fdebd0);
        border-left: 6px solid #d35400;
        padding: 1.8rem 2rem;
        border-radius: 14px;
        margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(211,84,0,0.15);
    }
    .result-negative {
        background: linear-gradient(135deg, #f0fff4, #d5f5e3);
        border-left: 6px solid #27ae60;
        padding: 1.8rem 2rem;
        border-radius: 14px;
        margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(39,174,96,0.15);
    }
    .result-positive h3 { color: #784212; margin: 0 0 0.5rem; font-size: 1.3rem; }
    .result-negative h3 { color: #1a5e32; margin: 0 0 0.5rem; font-size: 1.3rem; }
    .result-positive p, .result-negative p { margin: 0; color: #555; font-size: 0.95rem; }

    .prob-wrap {
        background: #f0f0f0; border-radius: 8px;
        height: 14px; margin: 0.5rem 0; overflow: hidden;
    }
    .prob-fill { height: 100%; border-radius: 8px; }

    .metric-card {
        background: white; border: 1px solid #fdebd0;
        border-radius: 12px; padding: 1.1rem;
        text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .metric-card .val { font-size: 1.7rem; font-weight: 700; color: #d35400; }
    .metric-card .lbl { font-size: 0.75rem; color: #888; margin-top: 0.2rem; }

    .boost-info {
        background: #fef9f0; border: 1px solid #fdebd0;
        border-radius: 10px; padding: 1rem 1.2rem;
        margin-top: 1rem; font-size: 0.88rem; color: #555;
    }

    .stage-row {
        display: flex; align-items: center;
        gap: 0.7rem; margin-bottom: 0.3rem;
    }
    .stage-label { font-size: 0.78rem; color: #888; min-width: 75px; }
    .stage-bar-wrap {
        flex: 1; background: #f0f0f0; border-radius: 6px;
        height: 10px; overflow: hidden;
    }
    .stage-bar-fill {
        height: 100%; border-radius: 6px;
        background: linear-gradient(90deg, #d35400, #e67e22, #f0a500);
    }
    .stage-val { font-size: 0.78rem; color: #555; min-width: 45px; text-align: right; }

    .stButton > button {
        background: linear-gradient(135deg, #784212, #d35400) !important;
        color: white !important; border: none !important;
        border-radius: 10px !important; padding: 0.65rem 2.5rem !important;
        font-size: 1rem !important; font-weight: 600 !important;
        width: 100% !important;
        box-shadow: 0 4px 15px rgba(211,84,0,0.3) !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(211,84,0,0.45) !important;
    }

    div[data-testid="metric-container"] {
        background: white; border: 1px solid #fdebd0;
        border-radius: 10px; padding: 0.8rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model  = joblib.load(os.path.join(BASE_DIR, "models", "ada_model.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"⚠️ Could not load model: {e}")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⚡ Heart Disease Predictor</h1>
    <p>AdaBoost Classifier · Adaptive Boosting with Decision Stump base learners · Heart Disease Dataset</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📋 Patient Information")

    st.markdown("### 🧬 Demographics")
    age = st.slider("Age (years)", 20, 80, 50)
    sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")

    st.markdown("### 🫀 Cardiac Symptoms")
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3],
                      format_func=lambda x: {0:"Typical Angina", 1:"Atypical Angina",
                                              2:"Non-Anginal Pain", 3:"Asymptomatic"}[x])
    thalach = st.slider("Max Heart Rate Achieved (bpm)", 60, 220, 150)
    exang   = st.selectbox("Exercise-Induced Angina", [0, 1],
                            format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 7.0, 1.0, step=0.1)
    slope   = st.selectbox("Slope of ST Segment", [0, 1, 2],
                            format_func=lambda x: {0:"Upsloping", 1:"Flat", 2:"Downsloping"}[x])

    st.markdown("### 🩸 Lab Results")
    trestbps = st.slider("Resting Blood Pressure (mmHg)", 80, 200, 120)
    chol     = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 200)
    fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1],
                             format_func=lambda x: "No" if x == 0 else "Yes")
    restecg  = st.selectbox("Resting ECG", [0, 1, 2],
                             format_func=lambda x: {0:"Normal", 1:"ST-T Abnormality",
                                                    2:"LV Hypertrophy"}[x])

    st.markdown("### 🔬 Other Tests")
    ca   = st.selectbox("Major Vessels Colored by Fluoroscopy", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia", [1, 2, 3],
                         format_func=lambda x: {1:"Normal", 2:"Fixed Defect",
                                                3:"Reversible Defect"}[x])

# ── Summary Cards ──────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.markdown(f'<div class="metric-card"><div class="val">{age}</div><div class="lbl">Age</div></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-card"><div class="val">{thalach}</div><div class="lbl">Max Heart Rate</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-card"><div class="val">{chol}</div><div class="lbl">Cholesterol</div></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-card"><div class="val">{trestbps}</div><div class="lbl">Blood Pressure</div></div>', unsafe_allow_html=True)

st.markdown("---")

# ── Input Summary ──────────────────────────────────────────────────────────────
with st.expander("📊 Full Input Summary", expanded=False):
    import pandas as pd
    feat_names = ['age','sex','cp','trestbps','chol','fbs','restecg',
                  'thalach','exang','oldpeak','slope','ca','thal']
    feat_vals  = [age, sex, cp, trestbps, chol, fbs, restecg,
                  thalach, exang, oldpeak, slope, ca, thal]
    st.dataframe(pd.DataFrame({'Feature': feat_names, 'Value': feat_vals}),
                 use_container_width=True, hide_index=True)

# ── Predict ────────────────────────────────────────────────────────────────────
st.markdown("### 🔮 Prediction")
predict_btn = st.button("Analyse Risk with AdaBoost →")

if predict_btn:
    if not model_loaded:
        st.error("Model not loaded. Check the models/ folder.")
    else:
        input_arr    = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                   thalach, exang, oldpeak, slope, ca, thal]])
        input_scaled = scaler.transform(input_arr)
        prediction   = model.predict(input_scaled)[0]
        probability  = model.predict_proba(input_scaled)[0]

        prob_pos = probability[1] * 100
        prob_neg = probability[0] * 100

        if prediction == 1:
            st.markdown(f"""
            <div class="result-positive">
                <h3>⚠️ High Risk of Heart Disease Detected</h3>
                <p>AdaBoost predicts <strong>presence of heart disease</strong> with
                <strong>{prob_pos:.1f}% confidence</strong>. Please consult a cardiologist promptly.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-negative">
                <h3>✅ Low Risk — No Heart Disease Detected</h3>
                <p>AdaBoost predicts <strong>absence of heart disease</strong> with
                <strong>{prob_neg:.1f}% confidence</strong>. Continue healthy lifestyle habits.</p>
            </div>
            """, unsafe_allow_html=True)

        # Probability bars
        st.markdown("#### Prediction Confidence")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**No Disease — {prob_neg:.1f}%**")
            st.markdown(f"""
            <div class="prob-wrap">
                <div class="prob-fill" style="width:{prob_neg:.1f}%;
                background:linear-gradient(90deg,#27ae60,#2ecc71);"></div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"**Heart Disease — {prob_pos:.1f}%**")
            st.markdown(f"""
            <div class="prob-wrap">
                <div class="prob-fill" style="width:{prob_pos:.1f}%;
                background:linear-gradient(90deg,#d35400,#e67e22);"></div>
            </div>""", unsafe_allow_html=True)

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction",          "Disease" if prediction == 1 else "No Disease")
        m2.metric("Disease Probability", f"{prob_pos:.1f}%")
        m3.metric("Confidence Level",
                  "High"     if max(prob_pos, prob_neg) > 70 else
                  "Moderate" if max(prob_pos, prob_neg) > 55 else "Low")

        # Staged accuracy convergence
        st.markdown("#### ⚡ Boosting Convergence — Accuracy per Round")
        staged_preds = list(model.staged_predict(input_scaled))
        n_stages  = len(staged_preds)
        milestones = [0, n_stages//4, n_stages//2, 3*n_stages//4, n_stages - 1]
        labels     = ["Round 1", f"Round {n_stages//4}", f"Round {n_stages//2}",
                      f"Round {3*n_stages//4}", f"Final ({n_stages})"]
        milestone_preds = [staged_preds[i][0] for i in milestones]

        # Show how the class prediction evolved
        pred_labels = ["Disease" if p == 1 else "No Disease" for p in milestone_preds]
        cols = st.columns(5)
        for col, lbl, pred_lbl in zip(cols, labels, pred_labels):
            color = "#d35400" if pred_lbl == "Disease" else "#27ae60"
            col.markdown(f"""
            <div style="text-align:center;padding:0.5rem;background:#fef9f0;
                        border-radius:8px;border:1px solid #fdebd0;">
                <div style="font-size:0.72rem;color:#888;">{lbl}</div>
                <div style="font-size:0.9rem;font-weight:600;color:{color};margin-top:0.2rem;">
                    {pred_lbl}
                </div>
            </div>""", unsafe_allow_html=True)

        # Staged probability bars
        st.markdown("<div style='margin-top:0.8rem;'><strong>Disease probability across rounds:</strong></div>",
                    unsafe_allow_html=True)
        staged_probs = [p[0][1] * 100 for p in model.staged_predict_proba(input_scaled)]
        for idx, lbl in zip(milestones, labels):
            pct = staged_probs[idx]
            bar_color = "#d35400" if pct >= 50 else "#27ae60"
            st.markdown(f"""
            <div class="stage-row">
                <span class="stage-label">{lbl}</span>
                <div class="stage-bar-wrap">
                    <div style="height:100%;border-radius:6px;width:{pct:.1f}%;
                    background:{bar_color};"></div>
                </div>
                <span class="stage-val">{pct:.1f}%</span>
            </div>""", unsafe_allow_html=True)

        # Boost info panel
        st.markdown(f"""
        <div class="boost-info">
            ⚡ <strong>AdaBoost Info</strong> &nbsp;|&nbsp;
            Estimators: <strong>{model.n_estimators}</strong> &nbsp;·&nbsp;
            Base Learner: <strong>Decision Stump (depth=1)</strong> &nbsp;·&nbsp;
            Learning Rate: <strong>{model.learning_rate}</strong> &nbsp;·&nbsp;
            Final Prediction: <strong>{'Disease' if prediction == 1 else 'No Disease'}</strong>
        </div>
        """, unsafe_allow_html=True)

        st.info("⚠️ **Disclaimer**: This tool is for educational purposes only and does not replace professional medical diagnosis.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#aaa;font-size:0.8rem;'>"
    "Built with Streamlit · AdaBoost Classifier · Heart Disease Dataset"
    "</p>", unsafe_allow_html=True
)
