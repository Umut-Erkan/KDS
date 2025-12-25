from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Modeli yükle (modelinizin kaydedildiği yer)
try:
    model = joblib.load('cvd_model.pkl')
    scaler = joblib.load('scaler_lgbm.pkl')
    print("Model başarıyla yüklendi!")
except:
    print("Model yüklenemedi! cvd_model.pkl dosyasını kontrol edin.")
    model = None


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Form verilerini al
        data = request.form
        
        # Yaş, boy, kilo...
        age = int(data['age'])
        age_years = round(age) 
        height = int(data['height'])
        weight = float(data['weight'])
        gender_ui = int(data['gender'])     
        gender = gender_ui + 1      # Gender veri setinde 1-2 ile gösterilmiş
        ap_hi = int(data['ap_hi'])
        ap_lo = int(data['ap_lo'])
        cholesterol = int(data['cholesterol'])
        gluc = int(data['gluc'])
        smoke = int(data['Sigara'])
        active = int(data['Spor'])
        alco = int(data['alkol'])
        Genetik = float(data['genetik'])
        
        # BMI hesapla
        bmi = weight / ((height / 100) ** 2)

        if (height<130 or height>200):
            return ("130-200 arası boy girin")
        
        if (weight<40 or weight>110):
            return ("40-110 arası kilo girin")
        
        if (age<6 or age>99):
            return ("6-99 arası yaş girin")
        
        # Feature array oluştur (modelinizin beklediği sıralamaya göre)
        features = np.array([[age_years, gender, height, weight,
                      ap_hi, ap_lo, cholesterol, gluc,
                      smoke, alco, active, bmi, Genetik]])

        features_scaled = scaler.transform(features) #Sayıların yüksek olması modeli etkilemesin die
        
        # Tahmin yap
        prediction = int(model.predict(features_scaled)[0])
        
        # Sonuç sayfasına veri gönder
        result_data = {
            'prediction': prediction,
            'age': age,
            'gender': 'Kadın' if gender == 1 else 'Erkek',
            'height': height,
            'weight': weight,
            'bmi': round(bmi, 1),
            'ap_hi': ap_hi,
            'ap_lo': ap_lo,
            'cholesterol': cholesterol,
            'gluc': gluc,
            'smoke': 'Evet' if smoke == 1 else 'Hayır',
            'active': 'Evet' if active == 1 else 'Hayır',
            'alco': 'Evet' if alco == 1 else 'Hayır'
        }
        
        return render_template('result.html', data=result_data)
        
    except Exception as e:
        return f"Hata oluştu: {str(e)}", 400

if __name__ == '__main__':
    app.run(debug=True)