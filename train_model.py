import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Veri setini yükle
data = pd.read_csv('cardio_train.csv', delimiter=';')

# BMI hesapla
data['bmi'] = data['weight'] / ((data['height'] / 100) ** 2)

# Yaş (gün) cinsinden olduğu için yıla çevirme (Modelin daha iyi anlamasına yardımcı olabilir)
data['age_years'] = (data['age'] / 365.25).round().astype(int) 

# 2. Boy ve Kilo Anomalileri
data = data[(data['height'] >= 130) & (data['height'] <= 200)]
data = data[(data['weight'] >= 40) & (data['weight'] <= 110)]

# 3. BMI Anomalileri 
data = data[(data['bmi'] >= 15) & (data['bmi'] <= 50)]


data["smoke"] = data["smoke"].apply(lambda x: 1 if x == 0 else (0 if x == 1 else x)) # 0 -> 1 ve 1-> 0 yapıldı smoke için


conditions = [
    ((data["ap_hi"] >= 130) & (data["ap_hi"] <= 139) & (data["ap_lo"] >= 85) & (data["ap_lo"] <= 89)),
    ((data["ap_hi"] >= 140) & (data["ap_hi"] <= 159) & (data["ap_lo"] >= 90) & (data["ap_lo"] <= 99)),
    ((data["ap_hi"] >= 160) & (data["ap_hi"] <= 179) & (data["ap_lo"] >= 100) & (data["ap_lo"] <= 109)),
    ((data["ap_hi"] >= 180) & (data["ap_lo"] >= 110))
]
values = [0, 1, 2, 3]
data["blood pressure"] = np.select(conditions, values)

data.drop(columns=["ap_hi" ,"ap_lo"])


eklenecek_degerler = [0.2, 0.6, 0.8]
data['Genetik'] = np.random.choice(eklenecek_degerler, size=len(data) , p=[0.33 , 0.34 , 0.33])

prob_map = {
    0.2: 0.30,   
    0.6: 0.50,   
    0.8: 0.70    
}

data['target'] = data['Genetik'].apply(lambda g: np.random.rand() < prob_map[g]).astype(int)







# Özellikler ve hedef değişken (Yeni age_years özelliğini kullanıyoruz)
features = ['age_years', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
            'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'bmi','Genetik']

X = data[features]
y = data['cardio']  # 0: hastalık yok, 1: hastalık var

# Veriyi ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ölçeklendirme (LightGBM için kritik değil ancak tutarlılık için yapıldı)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)




# ----------------------------------------------------
# LightGBM Modeli ve Eğitimi
# ----------------------------------------------------

print("Model eğitiliyor...")

# LightGBM Classifier 
model = HistGradientBoostingClassifier( max_depth=None,
    max_leaf_nodes=34,
    learning_rate=0.1,  
    max_iter=100,
    min_samples_leaf=20,
    l2_regularization=1.0,)


model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

# Değerlendirme
print("\n=== Model Performansı ===")

print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Model ve scaler'ı kaydet
print("\nModel kaydediliyor...")
joblib.dump(model, 'cvd_model.pkl')
joblib.dump(scaler, 'scaler_lgbm.pkl')
print("Model başarıyla kaydedildi: cvd_model_lgbm.pkl, scaler_lgbm.pkl")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, precision_score

# ----------------------------------------------------
# KLİNİK PERFORMANS METRİKLERİ HESAPLAMA
# ----------------------------------------------------

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

# 2. Metriklerin Hesaplanması
sensitivity = tp / (tp + fn) #gerçekte hasta olanların ne kadarını yakaladım
specificity = tn / (tn + fp) #hastaların ne kadarı gerçekten hasta
f1 = f1_score(y_test, y_pred)
auc_score = roc_auc_score(y_test, proba) 
precision = precision_score(y_test, y_pred) 

# 3. Sonuçların Raporlanması
print("\n" + "="*40)
print("   DETAYLI KLİNİK PERFORMANS RAPORU")
print("="*40)
print(f"TP (Doğru Pozitif): {tp} \t FP (Yanlış Alarm): {fp}")
print(f"TN (Doğru Negatif): {tn} \t FN (Kaçırılan):    {fn}")
print("-" * 40)
print(f"AUC (Alan Altındaki Eğri): {auc_score:.4f}  (Hedef > 0.80)")
print(f"Sensitivity (Duyarlılık):  {sensitivity:.4f}  (Hastaları yakalama gücü)")
print(f"Specificity (Özgüllük):    {specificity:.4f}  (Sağlıklıları ayırma gücü)")
print(f"F1-Score:                  {f1:.4f}  (Denge Skoru)")
print(f"Precision (Kesinlik):      {precision:.4f}")
print("="*40)


metrics_df = pd.DataFrame({
    'Metrik': ['AUC', 'Sensitivity', 'Specificity', 'F1-Score', 'Accuracy'],
    'Değer': [auc_score, sensitivity, specificity, f1, accuracy_score(y_test, y_pred)]
})
print("\nÖzet Tablo:")
print(metrics_df)