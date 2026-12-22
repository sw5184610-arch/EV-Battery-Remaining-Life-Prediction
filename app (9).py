"""Animated dashboard. Run with: python -m streamlit run app.py"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="EV Battery Life", page_icon="🔋", layout="wide")
st.markdown(f"<style>{(HERE / 'style.css').read_text()}</style>", unsafe_allow_html=True)

df = pd.read_csv(HERE / "battery_cycles.csv")
results = pd.read_csv(HERE / "results.csv")
bundle = joblib.load(HERE / "model.joblib")


def cards(items):
    html = "".join(f'<div class="card"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


st.markdown('<div class="title">⚡ EV Battery Remaining Life Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="note">Uses SIMULATED data for learning, not real battery measurements.</div>',
            unsafe_allow_html=True)

predict_tab, metrics_tab, why_tab, data_tab, qa_tab = st.tabs(
    ["🔋 Prediction", "📊 Model metrics", "🧠 Feature importance", "🗂️ Dataset", "🎓 Interview Q&A"])

with predict_tab:
    battery = st.selectbox("Battery", df["battery"].unique())
    data = df[df["battery"] == battery]
    cycle = st.slider("Cycle", 1, int(data["cycle"].max()), 1)
    row = data[data["cycle"] == cycle]
    health = row["health_percent"].iloc[0]
    predicted = max(0, bundle["models"][battery].predict(row[bundle["features"]])[0])

    colour = "#34d399" if health > 85 else "#fbbf24" if health > 77 else "#f87171"
    st.markdown(f'<div class="battery"><div class="charge" style="width:{min(health, 100):.1f}%;'
                f'background:{colour}"></div></div>', unsafe_allow_html=True)
    cards([("Health", f"{health:.1f}%"),
           ("Predicted cycles left", f"{predicted:.0f}"),
           ("Actual cycles left", int(row["remaining_life"].iloc[0])),
           ("Model used", bundle["name"])])
    low = max(0, predicted + bundle["low"])
    high = max(0, predicted + bundle["high"])
    st.info(f"Likely range (about 80% of past errors): {low:.0f} to {high:.0f} cycles")
    if predicted < 20:
        st.error("🔴 Replace soon")
    elif predicted < 50:
        st.warning("🟡 Plan a service check")
    else:
        st.success("🟢 Battery OK")
    st.subheader("Capacity over time (Ah)")
    st.line_chart(data.set_index("cycle")["capacity"])

with metrics_tab:
    best = results.iloc[0]
    st.subheader(f"🏆 Best model: {best['model']}")
    cards([(m, f"{best[m]:.3f}" if "R2" in m else f"{best[m]:.2f}")
           for m in ["MAE", "MSE", "RMSE", "R2", "Adjusted R2"]])
    st.dataframe(results.round(3), hide_index=True)
    metric = st.selectbox("Compare models by", ["MAE", "MSE", "RMSE", "R2", "Adjusted R2"])
    st.bar_chart(results.set_index("model")[metric])
    st.caption("Errors (MAE, MSE, RMSE): lower is better. R2 and Adjusted R2: higher is better.")
    st.image(str(HERE / "predicted_vs_actual.png"), width=600)

with why_tab:
    st.subheader("Which inputs matter most to the model?")
    st.bar_chart(pd.read_csv(HERE / "importance.csv").set_index("feature")["importance"])
    st.caption("Extra error (cycles) when an input is shuffled. This is overall importance, "
               "not cause and effect, and related inputs can share credit.")

with data_tab:
    cards([("Rows", len(df)), ("Columns", df.shape[1]), ("Batteries", df["battery"].nunique())])
    st.dataframe(df.head(200), hide_index=True)

QUESTIONS = [
    ("What is regression, and how is it different from classification?",
     "Regression predicts a number, such as the cycles a battery has left. "
     "Classification predicts a category, such as healthy or faulty."),
    ("What are the main assumptions of linear regression?",
     "A linear relationship, independent errors, constant error variance and no severe "
     "multicollinearity. Normally distributed errors matter mainly for confidence intervals and tests."),
    ("Explain MAE, MSE and RMSE.",
     "MAE is the average absolute error. MSE is the average squared error, so large mistakes "
     "count more. RMSE is the square root of MSE, in the same unit as the target."),
    ("What is the difference between R² and Adjusted R²?",
     "R² measures how much better the model is than always predicting the mean, as a share of "
     "variation explained. Adjusted R² also penalises extra inputs that add little. "
     "R² can be negative on test data."),
    ("What are overfitting and underfitting?",
     "Overfitting: the model learns noise, so it does well on training data but poorly on new data. "
     "Underfitting: the model is too simple and does poorly on both."),
    ("What is the difference between Ridge and Lasso?",
     "Ridge uses an L2 penalty that shrinks weights. Lasso uses an L1 penalty that can make "
     "weights exactly zero, which acts as feature selection."),
    ("What is multicollinearity and how do you handle it?",
     "It means input features are strongly related, which makes linear weights unstable. "
     "Check correlations or VIF, then remove or combine features, or use Ridge."),
    ("What is the difference between Bagging and Boosting?",
     "Bagging trains models independently on resampled data and averages them, mainly reducing "
     "variance. Boosting trains them one after another to fix earlier errors, mainly reducing bias. "
     "Random Forest is bagging with random feature selection available at each split."),
    ("Why is feature scaling needed, and for which models?",
     "KNN and SVR depend on distances, and Ridge and Lasso penalise weight sizes, so feature units "
     "matter. Tree-based models usually do not need scaling."),
    ("What is cross-validation, and how did you use it?",
     "The data is split into folds and each fold is used once for testing. I used 5-fold GroupKFold "
     "by battery, so rows from one battery never appear in both training and testing."),
]

with qa_tab:
    st.subheader("10 important regression interview questions")
    for number, (question, answer) in enumerate(QUESTIONS, start=1):
        with st.expander(f"Q{number}. {question}"):
            st.write(answer)
