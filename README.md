# telco-churn-ml-llm
ML+LLM  ve yerel LLM (Ollama) ile hibrit müşteri kaybı analizi ve tutundurma sistemi
# Telco Customer Churn: Hibrit ML + Yerel LLM Karar Destek Sistemi

Bu proje, telekomünikasyon sektöründeki müşteri kaybını (churn) tahmin etmek ve yalnızca yüksek riskli müşteriler için yerel bir Büyük Dil Modeli (LLM) aracılığıyla kişiselleştirilmiş tutundurma (retention) teklifleri üretmek amacıyla geliştirilmiş hibrit bir yapay zeka sistemidir.

## Projenin Amacı ve Yaklaşımı
Tüm müşteri tabanı için LLM çalıştırmak yüksek zaman ve işlem maliyeti doğurur. Bu projede iki aşamalı bir filtreleme mimarisi kullanılmıştır:
1. **Makine Öğrenmesi (ML) Katmanı:** Test setindeki **1.407 müşteri** analiz edilir ve churn riski yüksek olan **352 müşteri** filtrelenir.
2. **Yerel LLM Katmanı (Ollama / qwen3:8b):** Sadece yüksek riskli olarak işaretlenen müşteriler modele gönderilerek kişiselleştirilmiş SMS/tutundurma önerileri üretilir. Bu yaklaşım **yaklaşık %75 zaman ve maliyet tasarrufu** sağlar.

## Kullanılan Teknolojiler ve Modeller
* **Veri İşleme & Görselleştirme:** Python, Pandas, NumPy, Matplotlib, Seaborn
* **Makine Öğrenmesi:** Scikit-learn (Lojistik Regresyon, Karar Ağaçları)
* **Yerel LLM:** Ollama (`qwen3:8b` tabanlı özel `churn-asistan` Modelfile)
* **Geliştirme Ortamı:** Visual Studio Code, Jupyter Notebook

## Proje Dosyaları
* `customer_churn.ipynb` — Veri analizi, model eğitimi, performans metrikleri ve hibrit akış
* `Modelfile` — Ollama üzerinde `churn-asistan` modelini oluşturmak için yapılandırma dosyası

## Kurulum ve Çalıştırma
1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
