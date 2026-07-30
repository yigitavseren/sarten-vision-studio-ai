import cv2
import numpy as np
import glob
import os
import shutil

islenmis_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\islenmis_kapaklar'
nok_klasor = os.path.join(islenmis_klasor, 'NOK')
ok_klasor = os.path.join(islenmis_klasor, 'OK')
orijinal_ok_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\ok'

os.makedirs(nok_klasor, exist_ok=True)
os.makedirs(ok_klasor, exist_ok=True)

# 1. Hatalı (NOK) resimleri klasörüne taşı
islenmis_dosyalar = set(glob.glob(os.path.join(islenmis_klasor, '*.[jJ][pP][gG]')))
for d in islenmis_dosyalar:
    try:
        shutil.move(d, os.path.join(nok_klasor, os.path.basename(d)))
    except:
        pass

print(f"{len(islenmis_dosyalar)} adet Hatalı (NOK) resim NOK klasörüne taşındı.")

# 2. Sağlam (OK) resimleri oku, ön işlemden geçir ve çoğalt
ok_resimleri = glob.glob(os.path.join(orijinal_ok_klasor, '*.jpg')) + glob.glob(os.path.join(orijinal_ok_klasor, '*.JPG'))
standart_boyut = 500
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

toplam_ok_uretilen = 0

for idx, yol in enumerate(ok_resimleri):
    dosya_adi = os.path.basename(yol).split('.')[0]
    
    img_array = np.fromfile(yol, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        continue

    h, w = img.shape
    kucuk_img = cv2.resize(img, (w//2, h//2))
    blur = cv2.medianBlur(kucuk_img, 5)

    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=h//3, 
        param1=50, param2=30, minRadius=h//6, maxRadius=h//2
    )
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        c = circles[0, 0]
        cx, cy, r = c[0]*2, c[1]*2, int(c[2]*2*0.95)
        
        mask = np.zeros_like(img)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        masked_img = cv2.bitwise_and(img, img, mask=mask)
        
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        
        kirpilmis = masked_img[y1:y2, x1:x2]
        
        if kirpilmis.shape[0] < 50 or kirpilmis.shape[1] < 50:
             continue
             
        son_img = cv2.resize(kirpilmis, (standart_boyut, standart_boyut), interpolation=cv2.INTER_AREA)
        son_img_clahe = clahe.apply(son_img)
        
        # ÇOĞALTMA (Augmentation) İşlemi: 360 dereceyi 8'er derecelik açılarla dön
        center = (standart_boyut // 2, standart_boyut // 2)
        for angle in range(0, 360, 8):
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(son_img_clahe, M, (standart_boyut, standart_boyut), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            
            # Kaydet
            yeni_ad = f"{dosya_adi}_rot_{angle}.jpg"
            kayit_yolu = os.path.join(ok_klasor, yeni_ad)
            cv2.imencode('.jpg', rotated)[1].tofile(kayit_yolu)
            toplam_ok_uretilen += 1
            
    else:
        print(f"HATA: OK resminde kapak bulunamadı -> {dosya_adi}")

print(f"Toplam {toplam_ok_uretilen} adet Sağlam (OK) resim üretildi ve OK klasörüne kaydedildi.")
