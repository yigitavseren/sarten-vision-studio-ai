import cv2
import numpy as np
import glob
import os

print("Modeller Yükleniyor... Lütfen bekleyin.")
hafiza = np.load(r'C:\Users\avser\OneDrive\Desktop\staj\egitilmis_model.npy')
test_resimleri = glob.glob(r'C:\Users\avser\OneDrive\Desktop\staj\*.jpg') + glob.glob(r'C:\Users\avser\OneDrive\Desktop\staj\*.JPG')

if not test_resimleri:
    print("Resim bulunamadı.")
    exit()

def nothing(x):
    pass

cv2.namedWindow('Vizyon Studyosu (ESC ile Cik)', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Vizyon Studyosu (ESC ile Cik)', 1200, 800)

cv2.createTrackbar('Resim No', 'Vizyon Studyosu (ESC ile Cik)', 0, len(test_resimleri)-1, nothing)
cv2.createTrackbar('Ic Maske Yaricap', 'Vizyon Studyosu (ESC ile Cik)', 70, 175, nothing)
cv2.createTrackbar('Halka Sisme (Dilate)', 'Vizyon Studyosu (ESC ile Cik)', 13, 40, nothing)
cv2.createTrackbar('Golge Bulanikligi', 'Vizyon Studyosu (ESC ile Cik)', 7, 30, nothing) # gerçek değer: x*2+1
cv2.createTrackbar('Hassasiyet (Thresh)', 'Vizyon Studyosu (ESC ile Cik)', 20, 255, nothing)
cv2.createTrackbar('Min Leke Alani', 'Vizyon Studyosu (ESC ile Cik)', 10, 500, nothing)

cached_idx = -1
hizali_test_cache = None
en_iyi_ref_cache = None
orijinal_renkli_cache = None
dx_cache, dy_cache, kb_x_cache, kb_y_cache, kare_boyut_cache = 0, 0, 0, 0, 0

print("Vizyon Stüdyosu Açılıyor!")

while True:
    idx = cv2.getTrackbarPos('Resim No', 'Vizyon Studyosu (ESC ile Cik)')
    ic_maske_cap = cv2.getTrackbarPos('Ic Maske Yaricap', 'Vizyon Studyosu (ESC ile Cik)')
    halka_sisme = cv2.getTrackbarPos('Halka Sisme (Dilate)', 'Vizyon Studyosu (ESC ile Cik)')
    if halka_sisme < 1: halka_sisme = 1
    bulaniklik = cv2.getTrackbarPos('Golge Bulanikligi', 'Vizyon Studyosu (ESC ile Cik)') * 2 + 1
    if bulaniklik < 3: bulaniklik = 3
    hassasiyet = cv2.getTrackbarPos('Hassasiyet (Thresh)', 'Vizyon Studyosu (ESC ile Cik)')
    min_alan = cv2.getTrackbarPos('Min Leke Alani', 'Vizyon Studyosu (ESC ile Cik)')
    
    if idx != cached_idx:
        test_yolu = test_resimleri[idx]
        test_img_array = np.fromfile(test_yolu, np.uint8)
        test_img = cv2.imdecode(test_img_array, cv2.IMREAD_GRAYSCALE)
        orijinal_renkli_cache = cv2.imdecode(test_img_array, cv2.IMREAD_COLOR)
        
        h_orj, w_orj = test_img.shape
        kb_x, kb_y = 0, 0
        if w_orj > h_orj:
            kb_x = (w_orj - h_orj) // 2
            test_img_kare = test_img[:, kb_x : kb_x + h_orj]
            kare_boyut = h_orj
        else:
            kb_y = (h_orj - w_orj) // 2
            test_img_kare = test_img[kb_y : kb_y + w_orj, :]
            kare_boyut = w_orj
            
        test_img_350 = cv2.resize(test_img_kare, (350, 350))
        center_crop = test_img_350[10:340, 10:340]
        
        en_iyi_skor, en_iyi_ref, en_iyi_dx, en_iyi_dy = -1, None, 0, 0
        for ref in hafiza:
            res = cv2.matchTemplate(ref, center_crop, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > en_iyi_skor:
                en_iyi_skor = max_val; en_iyi_ref = ref; en_iyi_dx = max_loc[0] - 10; en_iyi_dy = max_loc[1] - 10
                
        M_kaydir = np.float32([[1, 0, en_iyi_dx], [0, 1, en_iyi_dy]])
        hizali_test_cache = cv2.warpAffine(test_img_350, M_kaydir, (350, 350))
        en_iyi_ref_cache = en_iyi_ref
        dx_cache, dy_cache, kb_x_cache, kb_y_cache, kare_boyut_cache = en_iyi_dx, en_iyi_dy, kb_x, kb_y, kare_boyut
        cached_idx = idx

    ic_maske = np.zeros((350, 350), dtype=np.uint8)
    cv2.circle(ic_maske, (175, 175), ic_maske_cap, 255, -1)
    
    mean_ref = cv2.mean(en_iyi_ref_cache, mask=ic_maske)[0]
    _, koyu_yerler = cv2.threshold(en_iyi_ref_cache, mean_ref - 10, 255, cv2.THRESH_BINARY_INV)
    koyu_yerler = cv2.bitwise_and(koyu_yerler, koyu_yerler, mask=ic_maske)
    
    contours_mask, _ = cv2.findContours(koyu_yerler, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rp_mask_hull = np.zeros((350, 350), dtype=np.uint8)
    for cnt_m in contours_mask:
        hull = cv2.convexHull(cnt_m)
        cv2.drawContours(rp_mask_hull, [hull], -1, 255, -1)
        
    rp_mask = cv2.dilate(rp_mask_hull, np.ones((halka_sisme, halka_sisme), np.uint8), iterations=2)
    rp_ters_maske = cv2.bitwise_not(rp_mask)
    
    bg = cv2.medianBlur(hizali_test_cache, bulaniklik)
    fark = cv2.subtract(bg, hizali_test_cache)
    
    fark = cv2.bitwise_and(fark, fark, mask=ic_maske)
    fark = cv2.bitwise_and(fark, fark, mask=rp_ters_maske)
    
    _, thresh = cv2.threshold(fark, hassasiyet, 255, cv2.THRESH_BINARY)
    kernel = np.ones((2, 2), np.uint8)
    temiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    gorsel_orijinal = orijinal_renkli_cache.copy()
    gorsel_maske = cv2.cvtColor(hizali_test_cache, cv2.COLOR_GRAY2BGR)
    gorsel_maske[rp_mask == 255] = (0, 0, 255) # Kırmızı: Açma Halkası Maskesi
    gorsel_maske[ic_maske == 0] = (255, 0, 0) # Mavi: Dış Maske
    
    gorsel_fark = cv2.cvtColor(fark, cv2.COLOR_GRAY2BGR)
    
    scale = kare_boyut_cache / 350.0
    hata_sayisi = 0
    for cnt in contours:
        if cv2.contourArea(cnt) > min_alan:
            hata_sayisi += 1
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            x_gercek = x - dx_cache
            y_gercek = y - dy_cache
            center_x = int(x_gercek * scale) + kb_x_cache
            center_y = int(y_gercek * scale) + kb_y_cache
            r = int(radius * scale) + 15
            cv2.circle(gorsel_orijinal, (center_x, center_y), r, (0, 0, 255), 4)
            cv2.circle(gorsel_fark, (int(x), int(y)), int(radius)+5, (0, 0, 255), 2)
            
    # Resize outputs for viewing (4x4 grid)
    h_yeni, w_yeni = 350, 350
    g_orijinal_kucuk = cv2.resize(gorsel_orijinal, (w_yeni, h_yeni))
    g_maske_kucuk = cv2.resize(gorsel_maske, (w_yeni, h_yeni))
    g_fark_kucuk = cv2.resize(gorsel_fark, (w_yeni, h_yeni))
    g_temiz_kucuk = cv2.resize(cv2.cvtColor(temiz, cv2.COLOR_GRAY2BGR), (w_yeni, h_yeni))
    
    # Add labels
    cv2.putText(g_orijinal_kucuk, f"Sonuc: {hata_sayisi} Hata", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if hata_sayisi == 0 else (0, 0, 255), 2)
    cv2.putText(g_maske_kucuk, "Maskeler (Kirmizi: Halka, Mavi: Dis)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    cv2.putText(g_fark_kucuk, "Golge Yok Edilmis", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(g_temiz_kucuk, "Nihai Hata Haritasi", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    top_row = np.hstack((g_orijinal_kucuk, g_maske_kucuk))
    bottom_row = np.hstack((g_fark_kucuk, g_temiz_kucuk))
    combined = np.vstack((top_row, bottom_row))
    
    cv2.imshow('Vizyon Studyosu (ESC ile Cik)', combined)
    
    key = cv2.waitKey(50) & 0xFF
    if key == 27: # ESC
        break
        
cv2.destroyAllWindows()
