# 📉 Müşteri Terk (Churn) Tahmini — Stacking Ensemble & Açıklanabilir Yapay Zeka

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM-CatBoost-orange)
![SHAP](https://img.shields.io/badge/XAI-SHAP-green)
![Gradio](https://img.shields.io/badge/Demo-Gradio-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Telekomünikasyon sektöründe müşteri kaybını (churn) önceden tahmin eden, üç güçlü gradient boosting modelini birleştiren bir **Stacking Ensemble** sistemidir. Model kararları **SHAP** ile açıklanabilir hale getirilmiş ve son kullanıcı için **Gradio** tabanlı interaktif bir risk arayüzü geliştirilmiştir.

> **Furkan Topçu** · İMÜ Bilgisayar Mühendisliği Kongresi 2026

---

## 📌 Proje Konusu ve Önemi

Telekomünikasyon, bankacılık ve abonelik tabanlı işletmelerde yeni müşteri kazanmanın maliyeti, mevcut müşteriyi elde tutmaktan çok daha yüksektir. Bu nedenle **terk edecek müşterilerin önceden tespit edilmesi** kritik bir iş problemidir. Bu projede, churn problemine yönelik yüksek başarımlı ve **kararları açıklanabilir** bir tahmin sistemi kurulmuştur.

---

## 🧠 Yöntem ve Mimari

| Bileşen | Yöntem | Gerekçe |
|---------|--------|---------|
| Dengeleme | SMOTE (her fold içinde) | Veri sızıntısını (data leakage) önler |
| Ölçekleme | RobustScaler | Aykırı değerlere karşı dayanıklı |
| Temel Öğreniciler | XGBoost + LightGBM + CatBoost | Birbirini tamamlayan güçler |
| Meta-Öğrenici | Lojistik Regresyon | `predict_proba` üzerinden birleştirme |
| Eşik Optimizasyonu | Fbeta (β = 1.5) | Recall ağırlıklı denge (yanlış negatif daha maliyetli) |
| Açıklanabilirlik | SHAP (TreeExplainer) | Küresel + bireysel açıklama |
| Arayüz | Gradio | İnteraktif risk analizi |

### Neden Stacking Ensemble?
Tek bir model yerine **XGBoost, LightGBM ve CatBoost** modellerinin tahmin olasılıkları bir **Lojistik Regresyon** meta-öğrenicisiyle birleştirilir. Böylece her modelin güçlü yönü korunurken bireysel zayıflıklar dengelenir.

### Neden Fbeta (β=1.5)?
Müşteri kaybında **yanlış negatif** (terk edecek bir müşteriyi kaçırmak), yanlış pozitiften daha maliyetlidir. β=1.5 ile recall, precision'dan 1.5 kat daha önemli kabul edilerek karar eşiği optimize edilmiştir.

---

## 📊 Sonuçlar

| Metrik | Değer |
|--------|-------|
| Çapraz Doğrulama ROC-AUC | **0.93 ± 0.005** |
| Test ROC-AUC | **0.83** |
| Recall | **%83+** |
| Şampiyon Model | Stacking Ensemble |

- SHAP analizi ile sözleşme tipi, aylık ücret ve müşteri kıdemi gibi terk riskini en çok etkileyen faktörler görselleştirilmiştir.
- Gradio arayüzünde müşteri bilgileri girildiğinde, model anlık olarak **terk riski + SHAP açıklaması** üretir.

---

## 🛠️ Kullanılan Teknolojiler

`Python` · `scikit-learn` · `XGBoost` · `LightGBM` · `CatBoost` · `imbalanced-learn (SMOTE)` · `SHAP` · `Gradio` · `Matplotlib` · `Seaborn` · `Pandas` · `NumPy`

---

## 🚀 Kurulum ve Çalıştırma

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost imbalanced-learn shap gradio matplotlib seaborn
```

1. Repoyu klonlayın veya notebook'u Google Colab'de açın.
2. Hücreleri sırasıyla çalıştırın.
3. Son hücredeki Gradio arayüzü ile interaktif risk tahmini yapın.

---

## 📂 Proje Akışı

1. Veri Yükleme (Telco Churn veri seti)
2. EDA (Keşifsel Veri Analizi)
3. Ön İşleme & Özellik Mühendisliği
4. Temel Modeller & Stacking Ensemble
5. Fbeta Eşik Optimizasyonu
6. Model Karşılaştırma Paneli
7. Şampiyon Model Detay Analizi
8. SHAP — Açıklanabilir Yapay Zeka
9. Gradio — İnteraktif Risk Arayüzü
10. Sonuç Özeti

---

## 📄 Lisans

Bu proje MIT lisansı ile lisanslanmıştır.

## 📫 İletişim
**Furkan Topçu** — [GitHub](https://github.com/furkantopcuu)
