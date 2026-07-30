import cv2
import numpy as np
import glob
import os
import random

islenmis_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\islenmis_kapaklar'
nok_resimleri = glob.glob(os.path.join(islenmis_klasor, 'NOK', '*.jpg')) + glob.glob(os.path.join(islenmis_klasor, 'NOK', '*.JPG'))
ok_resimleri = glob.glob(os.path.join(islenmis_klasor, 'OK', '*.jpg')) + glob.glob(os.path.join(islenmis_klasor, 'OK', '*.JPG'))

# Hizi test etmek icin rastgele kucuk bir orneklem alabiliriz, ama tamamini test edecegiz.
print(f"Test basliyor: {len(ok_resimleri)} OK, {len(nok_resimleri)} NOK")

def kapak_test_et(img):
    # Parametreler (Ayarlanacak)
    ic_yaricap = 205        # Dis oluklari yoksaymak icin maksimum yaricap
    bulaniklik = 11         # Median blur kerneli
    hassasiyet = 25         # Diff threshold
    min_leke_alani = 5      # Pikseller
    halka_sisme = 13        # Ring pull mask genislemesi
    
    # 1. Sabit Dis Maske (Kapak her zaman merkezde)
    ic_maske = np.zeros_like(img)
    cv2.circle(ic_maske, (250, 250), ic_yaricap, 255, -1)
    
    # 2. Acma Halkasini Bul (Daha guvenilir bulmak icin Blur uygula)
    blur_ring = cv2.GaussianBlur(img, (9, 9), 0)
    # Merkeze yakin kismin ortalamasini al
    merkez_maske = np.zeros_like(img)
    cv2.circle(merkez_maske, (250, 250), 100, 255, -1)
    mean_val = cv2.mean(blur_ring, mask=merkez_maske)[0]
    
    _, koyu_yerler = cv2.threshold(blur_ring, mean_val - 20, 255, cv2.THRESH_BINARY_INV)
    koyu_yerler = cv2.bitwise_and(koyu_yerler, koyu_yerler, mask=ic_maske)
    
    # Coklu parcalari birlestirmek icin Closing uygula
    koyu_yerler = cv2.morphologyEx(koyu_yerler, cv2.MORPH_CLOSE, np.ones((11,11), np.uint8))
    
    contours_mask, _ = cv2.findContours(koyu_yerler, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rp_mask_hull = np.zeros_like(img)
    
    if contours_mask:
        # En buyuk alana sahip konturu al (O buyuk ihtimalle acma halkasidir)
        en_buyuk_cnt = max(contours_mask, key=cv2.contourArea)
        # Sadece yeterince buyukse halka kabul et
        if cv2.contourArea(en_buyuk_cnt) > 2000:
            hull = cv2.convexHull(en_buyuk_cnt)
            cv2.drawContours(rp_mask_hull, [hull], -1, 255, -1)
            
    rp_mask = cv2.dilate(rp_mask_hull, np.ones((halka_sisme, halka_sisme), np.uint8), iterations=2)
    rp_ters_maske = cv2.bitwise_not(rp_mask)
    
    # 3. Leke Avlama (Adaptive Thresholding)
    # Görüntü CLAHE ile dengeli olduğu için adaptif eşikleme çok iyi çalışır.
    thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, hassasiyet)
    
    # Genel Maskeyi uygula
    thresh = cv2.bitwise_and(thresh, thresh, mask=ic_maske)
    thresh = cv2.bitwise_and(thresh, thresh, mask=rp_ters_maske)
    
    # Ufak parazitleri sil
    temiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    
    # Konturlari bul
    contours, _ = cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hatalar = [c for c in contours if cv2.contourArea(c) > min_leke_alani]
    
    return len(hatalar)

# Test fonksiyonu
ok_basarili = 0
nok_basarili = 0

print("OK resimleri test ediliyor...")
for idx, yol in enumerate(ok_resimleri):
    img = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None: continue
    hatalar = kapak_test_et(img)
    if hatalar == 0:
        ok_basarili += 1

print("NOK resimleri test ediliyor...")
for idx, yol in enumerate(nok_resimleri):
    img = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None: continue
    hatalar = kapak_test_et(img)
    if hatalar > 0:
        nok_basarili += 1

print("\n--- SONUCLAR ---")
print(f"OK Basarisi  (Yanlis Alarm Yok): {ok_basarili} / {len(ok_resimleri)} ({(ok_basarili/len(ok_resimleri))*100:.2f}%)")
print(f"NOK Basarisi (Hatayi Bulma)  : {nok_basarili} / {len(nok_resimleri)} ({(nok_basarili/len(nok_resimleri))*100:.2f}%)")
