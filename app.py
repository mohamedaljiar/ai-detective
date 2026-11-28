import joblib
import numpy as np
import pandas as pd
import streamlit as st

from generate_data import make_case

st.set_page_config(page_title="المحقق الآلي", page_icon="🕵️", layout="wide")
bundle = joblib.load("model.joblib")
COLS, MEANS = bundle["cols"], bundle["means"]

CLUES = {
    "statement": "🗣️ الأقوال",
    "motive": "💰 الدافع",
    "alibi": "🕐 قوة الألبي",
    "opportunity": "📍 كان قريب من المكان؟",
    "weapon": "🔪 معاه وصول للسلاح؟",
    "closeness": "🤝 قرب علاقته بالضحية",
}


def new_game():
    st.session_state.case = make_case()
    st.session_state.revealed = set()
    st.session_state.done = False
    for s in st.session_state.case:  # لاعب الـ AI بيحسب قوة الكذب من النص
        s["lie_score"] = float(bundle["stmt_model"].predict_proba([s["statement"]])[0, 1])


if "case" not in st.session_state:
    new_game()
case, revealed = st.session_state.case, st.session_state.revealed


def model_probs():
    """احتمال كل مشتبه، باستخدام بس الأدلة اللي اتكشفت (الباقي = المتوسط)."""
    rows = []
    for s in case:
        r = {}
        for c in COLS:
            clue = "statement" if c == "lie_score" else c
            r[c] = s[c] if clue in revealed else MEANS[c]
        rows.append(r)
    p = bundle["rf"].predict_proba(pd.DataFrame(rows)[COLS])[:, 1]
    return p / p.sum()


st.title("🕵️ المحقق الآلي")
st.caption("في قاتل واحد من 5 مشتبه فيهم. افتح الأدلة وشوف الموديل بيفكر إزاي، وبعدين اتهم واحد.")

left, right = st.columns([3, 2])
with left:
    st.subheader("الأدلة")
    cols = st.columns(3)
    for i, (k, label) in enumerate(CLUES.items()):
        if cols[i % 3].button(label, disabled=k in revealed or st.session_state.done,
                              use_container_width=True):
            revealed.add(k)
            st.rerun()

    table = {}
    for s in case:
        row = {}
        for k, label in CLUES.items():
            if k in revealed:
                v = s[k]
                row[label] = v if k == "statement" else (("✅" if v else "❌") if k in ("opportunity", "weapon") else v)
            else:
                row[label] = "❓"
        table[s["name"]] = row
    st.dataframe(pd.DataFrame(table).T, use_container_width=True)

with right:
    st.subheader("تفكير الموديل 🤖")
    probs = model_probs()
    st.bar_chart(pd.Series(probs, index=[s["name"] for s in case]))
    st.caption("الاحتمالات بتتغير مع كل دليل بتكشفه.")
    if revealed:
        imp = pd.Series(bundle["importance"]).sort_values()
        st.write("أهم الميزات عند الموديل (Feature Importance):")
        st.bar_chart(imp)

st.divider()
if not st.session_state.done:
    guess = st.selectbox("مين القاتل في رأيك؟", [s["name"] for s in case])
    if st.button("اتهم 🔎", type="primary"):
        st.session_state.guess = guess
        st.session_state.done = True
        st.session_state.final_probs = probs
        st.rerun()
else:
    culprit = next(s["name"] for s in case if s["is_culprit"])
    model_guess = case[int(np.argmax(st.session_state.final_probs))]["name"]
    st.success(f"القاتل الحقيقي: **{culprit}**")
    c1, c2 = st.columns(2)
    c1.metric("اختيارك", st.session_state.guess, "صح ✅" if st.session_state.guess == culprit else "غلط ❌")
    c2.metric("اختيار الموديل", model_guess, "صح ✅" if model_guess == culprit else "غلط ❌")
    st.info(f"عدد الأدلة اللي كشفتها: {len(revealed)} من {len(CLUES)}")
    if st.button("قضية جديدة"):
        new_game()
        st.rerun()

with st.expander("📊 مقاييس الموديل على قضايا الاختبار"):
    st.json(bundle["metrics"])
