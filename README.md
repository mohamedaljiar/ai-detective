# المحقق الآلي 🕵️

## التشغيل
```
pip install -r requirements.txt
python train.py        # يولّد الداتا ويدرّب الموديلين ويطلع model.joblib
streamlit run app.py
```

## الملفات
- `generate_data.py` : توليد القضايا الاصطناعية
- `train.py` : موديل كشف الكذب (TF-IDF + LogReg) وموديل ترتيب المشتبه فيهم (Random Forest) والتقييم
- `app.py` : لعبة Streamlit
