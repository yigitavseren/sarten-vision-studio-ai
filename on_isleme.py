import cv2
import numpy as np
import glob
import os

kaynak_klasor = r'C:\Users\avser\OneDrive\Desktop\staj'
hedef_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\islenmis_kapaklar'

if not os.path.exists(hedef_klasor):
    os.makedirs(hedef_klasor)

resim_yollari = glob.glob(os.path.join(kaynak_klasor, '*.jpg')) + glob.glob(os.path.join(kaynak_klasor, '*.JPG'))
standart_boyut = 500

basarili = 0
basarisiz = 0

print(f"Toplam {len(resim_yollari)} resim islenecek...")

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

for idx, yol in enumerate(resim_yollari):
    dosya_adi = os.path.basename(yol)
    
    # Resmi oku
    img_array = np.fromfile(yol, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"[{idx+1}] HATA: Resim okunamadi -> {dosya_adi}")
        basarisiz += 1
        continue

    # Daha iyi cember tespiti icin resmi biraz kucult ve hafif bulaniklastir
    h, w = img.shape
    kucuk_img = cv2.resize(img, (w//2, h//2))
    blur = cv2.medianBlur(kucuk_img, 5)

    # Hough Circles ile kapağı bul (parametreler metal kapaklar icin optimize edildi)
    circles = cv2.HoughCircles(
        blur, 
        cv2.HOUGH_GRADIENT, 
        dp=1.2, 
        minDist=h//3, 
        param1=50, 
        param2=30, 
        minRadius=h//6, 
        maxRadius=h//2
    )
    
    if circles is not None:
        circles = np.uint16(np.around(circles))
        # En guvenilir (ilk) cemberi sec ve orijinal boyuta olcekle
        c = circles[0, 0]
        cx, cy, r = c[0]*2, c[1]*2, c[2]*2
        
        # Guvenlik payi (r biraz ufaltilabilir veya oldugu gibi birakilabilir)
        r = int(r * 0.95) # Tam kapağın icinde kalmak icin %5 kuculttuk
        
        # Maske olustur (Sadece cemberin ici beyaz, disi siyah)
        mask = np.zeros_like(img)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        
        # Maskeyi uygula (disarisi simsiyah olur)
        masked_img = cv2.bitwise_and(img, img, mask=mask)
        
        # Bounding box ile sadece cember kismini kirp
        x1 = max(0, cx - r)
        y1 = max(0, cy - r)
        x2 = min(w, cx + r)
        y2 = min(h, cy + r)
        
        kirpilmis = masked_img[y1:y2, x1:x2]
        
        # Eger kirpilmis alan cok kucukse (hatali tespit) atla
        if kirpilmis.shape[0] < 50 or kirpilmis.shape[1] < 50:
             print(f"[{idx+1}] HATA: Cember cok kucuk -> {dosya_adi}")
             basarisiz += 1
             continue
             
        # Standart boyuta getir (500x500)
        son_img = cv2.resize(kirpilmis, (standart_boyut, standart_boyut), interpolation=cv2.INTER_AREA)
        
        # CLAHE (Isik Dengeleme) uygula
        son_img_clahe = clahe.apply(son_img)
        
        # Kaydet
        kayit_yolu = os.path.join(hedef_klasor, dosya_adi)
        cv2.imencode('.jpg', son_img_clahe)[1].tofile(kayit_yolu)
        
        basarili += 1
        if (idx+1) % 50 == 0:
            print(f"{idx+1}/{len(resim_yollari)} islendi...")
    else:
        print(f"[{idx+1}] HATA: Kapak bulunamadi (HoughCircles) -> {dosya_adi}")
        basarisiz += 1

print("\nISLEM TAMAMLANDI!")
print(f"Basarili: {basarili}")
print(f"Basarisiz: {basarisiz}")
