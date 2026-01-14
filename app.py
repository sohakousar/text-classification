import streamlit as st
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

nltk.download("stopwords")

st.title("SMS Spam Detection System")
st.write("Classify SMS messages as Spam or Not Spam (Ham)")

@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    return df

df = load_data()

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join([w for w in text.split() if w not in stop_words])

df["clean_message"] = df["message"].apply(clean_text)
df["label"] = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"], df["label"], test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC()
}

results = {}

for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)

    results[name] = {
        "model": model,
        "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
        "Precision (%)": round(precision_score(y_test, preds) * 100, 2),
        "Recall (%)": round(recall_score(y_test, preds) * 100, 2),
        "F1-Score (%)": round(f1_score(y_test, preds) * 100, 2),
        "Confusion Matrix": confusion_matrix(y_test, preds),
        "Classification Report": classification_report(y_test, preds, output_dict=True)
    }

st.subheader("Model Evaluation Metrics")

metrics_df = pd.DataFrame([
    {
        "Model": name,
        "Accuracy (%)": values["Accuracy (%)"],
        "Precision (%)": values["Precision (%)"],
        "Recall (%)": values["Recall (%)"],
        "F1-Score (%)": values["F1-Score (%)"]
    }
    for name, values in results.items()
])

st.dataframe(metrics_df)

st.subheader("Model Accuracy Comparison")

fig, ax = plt.subplots()
ax.bar(metrics_df["Model"], metrics_df["Accuracy (%)"])
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

for i, v in enumerate(metrics_df["Accuracy (%)"]):
    ax.text(i, v + 0.5, f"{v}%", ha="center")

st.pyplot(fig)

st.subheader("Detailed Evaluation")

selected_model = st.selectbox("Select Model", list(results.keys()))

cm = results[selected_model]["Confusion Matrix"]
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", ax=ax_cm, cmap="Blues",
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
st.pyplot(fig_cm)

report_df = pd.DataFrame(results[selected_model]["Classification Report"]).transpose()
st.dataframe(report_df)

st.subheader("Test an SMS Message")

user_text = st.text_area("Enter an SMS message")

if st.button("Predict"):
    if user_text.strip():
        cleaned = clean_text(user_text)
        vectorized = tfidf.transform([cleaned])
        prediction = results[selected_model]["model"].predict(vectorized)[0]

        if prediction == 1:
            st.error("  SPAM")
        else:
            st.success(" NOT SPAM (Ham)")
    else:
        st.warning("Please enter a message to classify.")
