import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"
TELCO = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

@st.cache_resource
def load_model():
    train = pd.read_csv(BANK)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                          LogisticRegression(C=10, max_iter=2000))
    return model.fit(train.text, train.category)

@st.cache_data
def load_churn():
    df = pd.read_csv(TELCO)
    df["Churned"] = (df.Churn == "Yes").astype(int)
    return df

st.title("ML Projects Demo")
tab1, tab2 = st.tabs(["Ticket Classifier", "Churn Dashboard"])

with tab1:
    text = st.text_input("Customer message", "My card has not arrived yet")
    if text.strip():
        model = load_model()
        probs = pd.Series(model.predict_proba([text])[0], index=model.classes_)
        st.subheader("Top 3 intents")
        st.bar_chart(probs.nlargest(3))

with tab2:
    df = load_churn()
    a, b = st.columns(2)
    a.metric("Customers", f"{len(df):,}")
    b.metric("Churn rate", f"{df.Churned.mean():.1%}")
    by = st.selectbox("Churn rate by", ["Contract", "InternetService", "PaymentMethod"])
    st.bar_chart(df.groupby(by).Churned.mean() * 100)
    st.caption("Values are churn percentages.")
