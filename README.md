# Vision Studio AI: Autonomous Defect Detection

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-yellow.svg)
![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey.svg)

Endüstri 4.0 standartlarında, üretim bandından çıkan metal kapaklardaki kalite kontrol hatalarını (leke, çizik, ezik) **%100 otonom** olarak tespit eden yapay zeka destekli bilgisayarlı görü (Computer Vision) projesi.

## 🚀 Özellikler

- **YOLOv8 Object Detection:** Eski nesil sınıflandırma algoritmaları yerine, en modern nesne tespiti modeli olan YOLOv8 kullanılmıştır.
- **Nokta Atışı Tespit:** Hatalı bölgeyi "Isı Haritası" ile tahmin etmek yerine, milimetrik **Bounding Box (Kırmızı Kare)** ile kesin olarak işaretler.
- **Özel Etiketleme Aracı:** Proje içerisinde veri setini saniyeler içinde hazırlamayı sağlayan, tamamen özel yazılmış bir OpenCV etiketleme aracı (`etiket_yapici.py`) bulunur.
- **Modern Web Arayüzü:** Flask tabanlı, Endüstriyel kullanım için tasarlanmış, sade ve şık bir Dashboard.

## 📁 Proje Yapısı

- `app.py`: Ana web sunucusu ve YOLOv8 entegrasyonu.
- `etiket_yapici.py`: Fabrikadan gelen ham görüntüleri eğitim için etiketlemeye yarayan özel araç.
- `yolo_hazirlik.py`: Veri setini Train/Val (%80 - %20) olarak bölen otomatik veri mimarı.
- `yolo_egit.py`: YOLOv8 modelini kendi verilerimizle eğiten ana eğitim scripti.
- `templates/index.html`: Kullanıcı dostu, animasyonlu web arayüzü.

## ⚙️ Kurulum ve Çalıştırma

1. Gerekli kütüphaneleri kurun:
```bash
pip install ultralytics flask opencv-python numpy
```

2. Sistemi başlatın:
```bash
python app.py
```

3. Tarayıcınızda `http://127.0.0.1:5000` adresine giderek sistemi kullanmaya başlayın.

## 🧠 Model Eğitimi (Kendi Verilerinizle)

Eğer kendi fabrikanızdaki veya projenizdeki farklı parçaları eğitmek isterseniz:
1. Resimleri klasöre koyun.
2. `python etiket_yapici.py` ile kutuları çizin.
3. `python yolo_hazirlik.py` ile veriyi parçalayın.
4. `python yolo_egit.py` diyerek kendi yapay zekanızı eğitin!

---
*Bu proje staj dönemi boyunca Endüstriyel Kalite Kontrol süreçlerini otomatize etmek amacıyla geliştirilmiştir.*
