# Kitle Kaynaklı Yol Hasarı Tespitinde Yanlış Alarmların Azaltılması

**Tasarım Çalışması I**, Bilecik Şeyh Edebali Üniversitesi, Bilgisayar Mühendisliği Bölümü
**Öğrenci:** Zehra İPEK  **Danışman:** Prof. Dr. Cihan KARAKUZU

Bu depo, TÜBİTAK 2209-A projesinin birinci katmanının (tek geçişli sınıflandırma) kodlarını, sonuçlarını ve raporunu içerir. Açık PVS veri setinde eşik yöntemi; ELM, SVM, Rastgele Orman ve KNN ile, bir aracın tamamen test için ayrıldığı düzende karşılaştırılmıştır.

## Ana sonuç

Bozuk yolların yaklaşık %90'ının yakalandığı ortak çalışma noktasında:

| Yöntem | Yakalama (R) | Yanlış alarm oranı (FAR) | Yanlış alarm sayısı |
|---|---|---|---|
| Eşik | 0,878 | 0,219 | 917 |
| ELM | 0,861 | 0,015 | 64 |
| SVM | 0,925 | 0,018 | 75 |
| RF | 0,933 | 0,016 | 65 |
| KNN | 0,893 | 0,010 | 43 |

Ayrıntılar için rapora bakınız: [`Tasarim1_Raporu_Zehra_IPEK.pdf`](Tasarim1_Raporu_Zehra_IPEK.pdf)

## Dosyalar

| Dosya | İçerik |
|---|---|
| `deney1.py` | Pencereleme, 27 özellik, eşik yöntemi ve Rastgele Orman (Deney 1) |
| `deney2.py` | Beş yöntem, ızgara araması (grid search), iç içe araç bazlı test (Deney 2) |
| `istatistik.py`, `deney2_kayit.py` | McNemar testi ve blok bootstrap güven aralıkları |
| `sekiller.py`, `tablolar.py` | Rapordaki şekilleri ve tabloları üreten betikler |
| `sonuc_*.json` | Deneylerin sonuç dosyaları |
| `rapor.tex` | Raporun LaTeX kaynağı (şekillerle aynı klasörde derlenir) |
| `*.pdf`, `*.png` | Rapordaki şekiller |
| `Tasarim1_Raporu_Zehra_IPEK.pdf` | Derlenmiş rapor |

## Çalıştırma

Gerekli kütüphaneler:

```
pip install numpy pandas scipy scikit-learn matplotlib
```

Veri seti: [PVS - Passive Vehicular Sensors Datasets (Kaggle)](https://www.kaggle.com/datasets/jefmenegazzo/pvs-passive-vehicular-sensors-datasets). PVS 1, 2, 3, 4 ve 7 sürüşlerinin `dataset_gps_mpu_left.csv` ve `dataset_labels.csv` dosyaları `data/` klasörüne `pvs1_mpu.csv`, `pvs1_labels.csv` biçiminde konulmalıdır. Veri seti lisansı gereği bu depoda paylaşılmamıştır.

```
python deney1.py data sonuc_arac arac       # Deney 1, araç bazlı test
python deney1.py data sonuc_surus surus     # Deney 1, sürüş bazlı test
python deney2.py data sonuc2                # Deney 2, ana deney
python deney2.py data sonuc2_durma --durma  # Sınama 1: durma pencereleri çıkarılmış
python deney2.py data sonuc2_yuzey --yuzey  # Sınama 2: yalnız parke ve toprak yollar
```

Tüm rastgelelik kaynakları sabit tohumla (42) başlatıldığından sonuçlar her çalıştırmada aynıdır.
