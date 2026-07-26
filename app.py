import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ============================================================================
# PAGE CONFIG & STYLING
# ============================================================================
st.set_page_config(
    page_title="Dry Bean Classifier — Neural Network",
    page_icon="🫘",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
.main-header {
    background: linear-gradient(90deg, #d35400 0%, #f39c12 100%);
    padding: 2rem 2rem 1.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    color: white;
}
.main-header h1 {
    color: white;
    margin-bottom: 0.2rem;
    font-size: 2.3rem;
}
.main-header p {
    color: rgba(255,255,255,0.9);
    font-size: 1.05rem;
    margin: 0;
}
.big-result {
    background: linear-gradient(135deg, #3e2412 0%, #7a4a1e 50%, #d35400 100%);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    color: white;
    margin: 1rem 0;
}
.big-result h1 {
    font-size: 2.6rem;
    margin: 0.3rem 0;
    color: #ffe0b3;
}
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    margin-top: 0.5rem;
    margin-bottom: 0.8rem;
    color: #1f2937;
}
.arch-box {
    background: #fff7ed;
    border: 1px solid #fed7aa;
    border-radius: 12px;
    padding: 1rem 1.3rem;
    font-family: monospace;
    font-size: 0.92rem;
    line-height: 1.9;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================================
# LOAD ARTIFACTS (pure numpy weights — no tensorflow required)
# ============================================================================
@st.cache_resource
def load_artifacts():
    w = np.load("nn_weights.npz")
    weights = {k: w[k] for k in w.files}
    scaler = joblib.load("bean_scaler.pkl")
    feature_names = joblib.load("bean_features.pkl")
    class_names = joblib.load("bean_classes.pkl")
    with open("bean_metrics.json") as f:
        metrics = json.load(f)
    with open("training_history.json") as f:
        history = json.load(f)
    return weights, scaler, feature_names, class_names, metrics, history

@st.cache_data
def load_insights():
    class_avg = pd.read_csv("insight_class_avg.csv")
    class_counts = pd.read_csv("insight_class_counts.csv")
    scatter = pd.read_csv("insight_scatter.csv")
    corr = pd.read_csv("insight_correlation.csv", index_col=0)
    return class_avg, class_counts, scatter, corr

weights, scaler, feature_names, class_names, metrics, history = load_artifacts()
class_avg_df, class_counts_df, scatter_df, corr_df = load_insights()

# Sensible default values pulled from a real sample, so sliders start somewhere realistic
SAMPLE_DEFAULTS = {
    "Area": 28395, "Perimeter": 610.291, "MajorAxisLength": 208.178117,
    "MinorAxisLength": 173.888747, "AspectRation": 1.197191, "Eccentricity": 0.549812,
    "ConvexArea": 28715, "EquivDiameter": 190.141097, "Extent": 0.763923,
    "Solidity": 0.988856, "roundness": 0.958027, "Compactness": 0.913358,
    "ShapeFactor1": 0.007332, "ShapeFactor2": 0.003147, "ShapeFactor3": 0.834222,
    "ShapeFactor4": 0.998724
}


def relu(x):
    return np.maximum(0, x)

def batchnorm(x, gamma, beta, mean, var, eps):
    return gamma * (x - mean) / np.sqrt(var + eps) + beta

def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def nn_forward(x_scaled, w):
    """Reimplements the trained Keras network's forward pass in pure numpy.
    Dropout is skipped since it's an identity operation at inference time."""
    h = relu(x_scaled @ w["W1"] + w["b1"])
    h = batchnorm(h, w["gamma1"], w["beta1"], w["mean1"], w["var1"], w["bn_epsilon"])
    h = relu(h @ w["W2"] + w["b2"])
    h = relu(h @ w["W3"] + w["b3"])
    logits = h @ w["W4"] + w["b4"]
    return softmax(logits)


# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="main-header">
    <h1>🫘 Dry Bean Classifier — Neural Network</h1>
    <p>A deep learning classifier distinguishing 7 dry bean varieties from their morphological measurements.</p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Test Accuracy", f"{metrics['accuracy']*100:.1f}%")
with m2:
    st.metric("Bean Varieties", f"{len(class_names)}")
with m3:
    st.metric("Training Epochs Run", f"{len(history['loss'])}")

tab_predict, tab_training, tab_insights, tab_about = st.tabs(
    ["🔮 Predict", "📉 Training Performance", "📈 Data Insights", "ℹ️ About the Model"]
)

# ============================================================================
# TAB 1 — PREDICT
# ============================================================================
with tab_predict:
    st.markdown('<div class="section-title">📏 Bean Measurements</div>', unsafe_allow_html=True)
    st.caption("Sliders start at a real sample's values — adjust any you like, then predict.")

    cols = st.columns(3)
    user_inputs = {}
    for i, feat in enumerate(feature_names):
        default_val = SAMPLE_DEFAULTS.get(feat, 0.0)
        with cols[i % 3]:
            user_inputs[feat] = st.number_input(feat, value=float(default_val), format="%.6f")

    predict_clicked = st.button("🔍 Classify Bean", type="primary", use_container_width=True)

    if predict_clicked:
        input_row = [[user_inputs[feat] for feat in feature_names]]
        input_df = pd.DataFrame(input_row, columns=feature_names)
        x_scaled = scaler.transform(input_df)

        probs = nn_forward(x_scaled, weights)[0]
        pred_idx = np.argmax(probs)
        pred_class = class_names[pred_idx]
        confidence = probs[pred_idx]

        st.markdown(f"""
        <div class="big-result">
            <div style="font-size:1.1rem; opacity:0.85;">Predicted Bean Class</div>
            <h1>{pred_class}</h1>
            <div style="opacity:0.85;">{confidence*100:.1f}% confidence</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title">📊 Class probabilities</div>', unsafe_allow_html=True)
        prob_df = pd.DataFrame({
            "Class": class_names,
            "Probability": probs
        }).sort_values("Probability", ascending=True)

        fig = px.bar(
            prob_df, x="Probability", y="Class", orientation="h",
            color="Probability", color_continuous_scale="Oranges", text="Probability"
        )
        fig.update_traces(texttemplate='%{text:.1%}', textposition='outside')
        fig.update_layout(showlegend=False, height=380, margin=dict(l=0, r=10, t=10, b=0),
                          xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Adjust the measurements above and click **Classify Bean** to see the prediction.")

# ============================================================================
# TAB 2 — TRAINING PERFORMANCE
# ============================================================================
with tab_training:
    epochs = list(range(1, len(history["loss"]) + 1))

    st.markdown('<div class="section-title">Accuracy curve</div>', unsafe_allow_html=True)
    acc_fig = go.Figure()
    acc_fig.add_trace(go.Scatter(x=epochs, y=history["accuracy"], name="Training Accuracy",
                                  line=dict(color="#d35400", width=2)))
    acc_fig.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"], name="Validation Accuracy",
                                  line=dict(color="#f39c12", width=2)))
    acc_fig.update_layout(height=350, margin=dict(l=0, r=10, t=10, b=0),
                          xaxis_title="Epoch", yaxis_title="Accuracy", yaxis_tickformat=".0%")
    st.plotly_chart(acc_fig, use_container_width=True)

    st.markdown('<div class="section-title">Loss curve</div>', unsafe_allow_html=True)
    loss_fig = go.Figure()
    loss_fig.add_trace(go.Scatter(x=epochs, y=history["loss"], name="Training Loss",
                                   line=dict(color="#d35400", width=2)))
    loss_fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"], name="Validation Loss",
                                   line=dict(color="#f39c12", width=2)))
    loss_fig.update_layout(height=350, margin=dict(l=0, r=10, t=10, b=0),
                           xaxis_title="Epoch", yaxis_title="Categorical Crossentropy Loss")
    st.plotly_chart(loss_fig, use_container_width=True)

    st.info(f"Training ran for **{len(history['loss'])} epochs** before early stopping "
            f"(patience=15 on validation loss) restored the best-performing weights.")

# ============================================================================
# TAB 3 — DATA INSIGHTS
# ============================================================================
with tab_insights:
    st.markdown('<div class="section-title">Bean variety distribution</div>', unsafe_allow_html=True)
    fig1 = px.bar(class_counts_df, x="Class", y="Count", color="Class",
                  color_discrete_sequence=px.colors.qualitative.Safe)
    fig1.update_layout(height=340, margin=dict(l=0, r=10, t=10, b=0), showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown('<div class="section-title">Area vs. Perimeter by class</div>', unsafe_allow_html=True)
    fig2 = px.scatter(scatter_df, x="Area", y="Perimeter", color="Class", opacity=0.6,
                      color_discrete_sequence=px.colors.qualitative.Safe)
    fig2.update_layout(height=420, margin=dict(l=0, r=10, t=10, b=0))
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div class="section-title">Average feature values by class</div>', unsafe_allow_html=True)
    feature_pick = st.selectbox("Feature to compare", options=[c for c in class_avg_df.columns if c != "Class"])
    fig3 = px.bar(class_avg_df, x="Class", y=feature_pick, color="Class",
                  color_discrete_sequence=px.colors.qualitative.Safe)
    fig3.update_layout(height=360, margin=dict(l=0, r=10, t=10, b=0), showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown('<div class="section-title">Correlation heatmap</div>', unsafe_allow_html=True)
    fig4 = px.imshow(corr_df, text_auto=".2f", color_continuous_scale="Oranges", aspect="auto")
    fig4.update_layout(height=500, margin=dict(l=0, r=10, t=10, b=0))
    st.plotly_chart(fig4, use_container_width=True)

# ============================================================================
# TAB 4 — ABOUT
# ============================================================================
with tab_about:
    st.markdown(f"""
    ### About this model
    This dashboard classifies dry beans into **{len(class_names)} varieties**
    ({", ".join(class_names)}) based on 16 morphological measurements
    (area, perimeter, axis lengths, shape factors, etc.) extracted from bean images.

    **Pipeline:**
    - Duplicate rows removed
    - Features scaled with StandardScaler
    - Target encoded with LabelEncoder
    - Stratified train/test split to preserve class balance
    """)

    st.markdown('<div class="section-title">Network architecture</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="arch-box">
    Input (16 features)<br>
    → Dense(64, ReLU) → BatchNorm → Dropout(0.2)<br>
    → Dense(32, ReLU)<br>
    → Dense(16, ReLU)<br>
    → Dense({len(class_names)}, Softmax) — class probabilities
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")
    st.markdown("""
    **Training setup:** Adam optimizer · sparse categorical crossentropy loss ·
    up to 100 epochs with early stopping (patience 15) · batch size 32 ·
    20% validation split.

    **Note on deployment:** this app performs inference using the trained
    weights re-implemented in plain NumPy (verified to match the original
    Keras model's output to within floating-point precision), so the live
    site doesn't need TensorFlow installed — it stays fast and lightweight.

    **Tech stack:** Python · TensorFlow/Keras (training) · NumPy (inference) ·
    scikit-learn · Streamlit · Plotly
    """)
