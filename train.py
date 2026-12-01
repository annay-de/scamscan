"""Train and export ScamScan's offline language classifier."""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
TOKEN = re.compile(r"[^\W_]{2,}")
FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]


def tokens(text):
    return TOKEN.findall(text)


def write_json(filename, data):
    (ROOT / filename).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    jobs = pd.read_csv(ROOT / "data/fake_job_postings.csv")
    texts = jobs[FIELDS].fillna("").agg(" ".join, axis=1)
    labels = jobs["fraudulent"]
    train, test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    vectorizer = TfidfVectorizer(
        tokenizer=tokens, token_pattern=None, max_features=5000, sublinear_tf=True
    )
    classifier = LogisticRegression(class_weight="balanced", max_iter=2000, C=4)
    classifier.fit(vectorizer.fit_transform(train), y_train)
    matrix = vectorizer.transform(test)
    predictions = classifier.predict(matrix)
    probabilities = classifier.predict_proba(matrix)[:, 1]
    metrics = {
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    metrics = {name: round(float(value), 5) for name, value in metrics.items()}
    for name, value in metrics.items():
        print(f"{name}: {value:.5f}")
    model = {
        "vocab": {word: int(index) for word, index in vectorizer.vocabulary_.items()},
        "idf": [round(float(value), 5) for value in vectorizer.idf_],
        "coef": [round(float(value), 5) for value in classifier.coef_[0]],
        "intercept": round(float(classifier.intercept_[0]), 5),
        "metrics": metrics,
    }
    write_json("model.json", model)
    page = ROOT / "index.html"
    if page.exists():
        source = page.read_text(encoding="utf-8")
        payload = (ROOT / "model.json").read_text(encoding="utf-8").strip()
        page.write_text(re.sub(
            r'(<script id="language-model" type="application/json">).*?(</script>)',
            lambda match: match[1] + payload + match[2],
            source,
            count=1,
            flags=re.DOTALL,
        ), encoding="utf-8")
    # Use ten holdout examples from each class to exercise both ends of the score.
    indices = [i for label in (0, 1) for i, value in enumerate(y_test) if value == label]
    negative_count = int((y_test == 0).sum())
    indices = indices[:10] + indices[negative_count:negative_count + 10]
    write_json("test_rows.json", [
        {"text": test.iloc[i], "probability": round(float(probabilities[i]), 5)}
        for i in indices
    ])


if __name__ == "__main__":
    main()
