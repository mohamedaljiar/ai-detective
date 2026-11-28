"""تدريب موديلين: (1) كشف الكذب في الأقوال، (2) ترتيب المشتبه فيهم."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline

from generate_data import FEATURES, generate

df = generate()
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
tr_idx, te_idx = next(gss.split(df, groups=df.case_id))  # التقسيم بالقضية مش بالصف
train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()

# ---- الموديل 1: كشف الكذب في الأقوال (NLP) ----
stmt_model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2),
    LogisticRegression(max_iter=1000),
)
# out-of-fold على التدريب عشان منسرّبش الإجابة للموديل التاني
train["lie_score"] = cross_val_predict(
    stmt_model, train.statement, train.stmt_lie, cv=5, method="predict_proba")[:, 1]
stmt_model.fit(train.statement, train.stmt_lie)
test["lie_score"] = stmt_model.predict_proba(test.statement)[:, 1]
print("== كشف الكذب في الأقوال ==")
print(classification_report(test.stmt_lie, test.lie_score > 0.5, digits=3))

# ---- الموديل 2: مين القاتل؟ ----
cols = FEATURES + ["lie_score"]
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0)
rf.fit(train[cols], train.is_culprit)
lr = make_pipeline(__import__("sklearn.preprocessing", fromlist=["StandardScaler"]).StandardScaler(),
                   LogisticRegression(max_iter=1000)).fit(train[cols], train.is_culprit)


def top1_accuracy(model, d):
    """نسبة القضايا اللي الموديل جاب فيها القاتل صح (الصدفة = 20%)."""
    d = d.copy()
    d["p"] = model.predict_proba(d[cols])[:, 1]
    hits = d.loc[d.groupby("case_id")["p"].idxmax()].is_culprit
    return float(hits.mean())


metrics = {"random_baseline": 0.2,
           "random_forest_top1": top1_accuracy(rf, test),
           "logistic_top1": top1_accuracy(lr, test),
           "stmt_accuracy": float(((test.lie_score > 0.5) == test.stmt_lie).mean())}
print("== مين القاتل؟ (Top-1 على قضايا الاختبار) ==")
print(json.dumps(metrics, indent=2, ensure_ascii=False))
print("Confusion matrix (قاتل/برئ):")
print(confusion_matrix(test.is_culprit, rf.predict(test[cols])))

importance = dict(zip(cols, map(float, rf.feature_importances_)))
print("Feature importance:", importance)

joblib.dump({"stmt_model": stmt_model, "rf": rf, "cols": cols,
             "means": {c: float(train[c].mean()) for c in cols},
             "importance": importance, "metrics": metrics}, "model.joblib")
print("تم حفظ model.joblib")
