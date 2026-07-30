import cv2
import os
import glob
import csv
import numpy as np
import time
from skimage.metrics import structural_similarity as ssim

def uretim_bandi_testini_baslat():
    test_klasoru = r'C:\Users\avser\OneDrive\Desktop\staj'
    isaretli_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\isaretli_hatalilar'
    model_dosyasi = r'C:\Users\avser\OneDrive\Desktop\staj\egitilmis_model.npy'

    if not os.path.exists(isaretli_klasor):
        os.makedirs(isaretli_klasor)

    print("==================================================")
    print("ÜRETİM BANDI: HATA AYIKLAMA (INFERENCE)")
    print("==================================================")
    
    # 1. Eğitilmiş Modeli Yükle (0.1 Saniyede)
    if not os.path.exists(model_dosyasi):
        print("[HATA] Eğitilmiş model bulunamadı! Önce 'model_egit.py' kodunu çalıştırın.")
        return
        
    t0 = time.time()
    hafiza = np.load(model_dosyasi)
    print(f"[{time.time()-t0:.2f}sn] 'egitilmis_model.npy' (AI Beyni) başarıyla yüklendi! ({len(hafiza)} açı)")

    # 2. Test Görsellerini Bul
    tum_jpgler = list(set(glob.glob(f"{test_klasoru}/*.JPG") + glob.glob(f"{test_klasoru}/*.jpg")))
    
    if not tum_jpgler:
        print("[HATA] Taranacak test görseli bulunamadı!")
        return

    print(f"Toplam {len(tum_jpgler)} adet resim taranıyor...\n")
    
    hatali_sayisi = 0
    saglam_sayisi = 0
    rapor_satirlari = [["Tarih", "Saat", "Makine", "Dosya_Adi", "Hata_Tipi", "Leke_Alani_PX", "Merkez_X", "Merkez_Y"]]

    ic_maske = np.zeros((350, 350), dtype=np.uint8)
    # Sadece düz metal yüzeyi taramak için dıştaki olukları maske dışında bırakıyoruz (Yarıçap 70)
    cv2.circle(ic_maske, (175, 175), 70, 255, -1)
    
    for test_yolu in tum_jpgler:
        dosya_adi = os.path.basename(test_yolu)
        test_img_array = np.fromfile(test_yolu, np.uint8)
        test_img = cv2.imdecode(test_img_array, cv2.IMREAD_GRAYSCALE)
        
        if test_img is None:
            continue
            
        # Elips sorununu önlemek için kare kırpma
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
            
        test_img = cv2.resize(test_img_kare, (350, 350))
        # Görüş alanını genişlettik ki açma halkasını ve dönüşü kusursuz algılasın
        center_crop = test_img[10:340, 10:340]
        
        en_iyi_skor = -1
        en_iyi_ref = None
        en_iyi_dx, en_iyi_dy = 0, 0
        
        # Hafızadaki modelle eşleştirme (K-NN)
        for ogrenilmis_resim in hafiza:
            res = cv2.matchTemplate(ogrenilmis_resim, center_crop, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            
            if max_val > en_iyi_skor:
                en_iyi_skor = max_val
                en_iyi_ref = ogrenilmis_resim
                en_iyi_dx = max_loc[0] - 10
                en_iyi_dy = max_loc[1] - 10
                
        # Hizalama ve Fark Alma
        M_kaydir = np.float32([[1, 0, en_iyi_dx], [0, 1, en_iyi_dy]])
        hizali_test = cv2.warpAffine(test_img, M_kaydir, (350, 350))
        
        mean_test = cv2.mean(hizali_test, mask=ic_maske)[0]
        mean_ref = cv2.mean(en_iyi_ref, mask=ic_maske)[0]
        hizali_test_esit = cv2.convertScaleAbs(hizali_test, alpha=1.0, beta=(mean_ref - mean_test))
        
        # --- DİNAMİK MASKELEME (KÖKÜNDEN ÇÖZÜM) ---
        # Referans kapağın parlaklığına göre dinamik eşik ile açma halkasını bul
        _, koyu_yerler = cv2.threshold(en_iyi_ref, mean_ref - 10, 255, cv2.THRESH_BINARY_INV)
        koyu_yerler = cv2.bitwise_and(koyu_yerler, koyu_yerler, mask=ic_maske)
        
        # Halkanın deliklerini kusursuzca kapatmak için CONVEX HULL (Dış Bükey Zarf) kullanıyoruz
        contours_mask, _ = cv2.findContours(koyu_yerler, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rp_mask_hull = np.zeros((350, 350), dtype=np.uint8)
        for cnt_m in contours_mask:
            hull = cv2.convexHull(cnt_m)
            cv2.drawContours(rp_mask_hull, [hull], -1, 255, -1)
            
        # Gölgeleri de içine alması için hafifçe şişir (Dilation)
        rp_mask = cv2.dilate(rp_mask_hull, np.ones((13, 13), np.uint8), iterations=2)
        rp_ters_maske = cv2.bitwise_not(rp_mask)
        
        # --- KUSURSUZ KIYASLAMA: MEDYAN FARK (GÖLGELERİ SIFIRLAMA) ---
        # 1. Test görselinin genel gölge haritasını çıkart (Bulanıklaştırma)
        bg = cv2.medianBlur(hizali_test, 15)
        
        # 2. Resmin kendisini gölge haritasından çıkar. Geniş gölgeler silinir, sadece keskin lekeler kalır!
        fark = cv2.subtract(bg, hizali_test)
        
        fark = cv2.bitwise_and(fark, fark, mask=ic_maske)
        fark = cv2.bitwise_and(fark, fark, mask=rp_ters_maske)
        
        # Hata tespit eşiği (Sadece 20 şiddetinden daha koyu lekeleri al)
        _, thresh = cv2.threshold(fark, 20, 255, cv2.THRESH_BINARY)
        kernel = np.ones((2, 2), np.uint8)
        temiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        tum_contours = []
        en_buyuk_cnt = None
        max_alan = 0
        hata_var_mi = False
        
        for cnt in contours:
            alan = cv2.contourArea(cnt)
            if alan > 10:  # Alanı 10'dan büyük olanları (gerçek lekeleri) al
                hata_var_mi = True
                tum_contours.append(cnt)
                if alan > max_alan:
                    max_alan = alan
                    en_buyuk_cnt = cnt
                    
        # SSIM İPTAL
        if hata_var_mi:
            orijinal_renkli = cv2.imdecode(test_img_array, cv2.IMREAD_COLOR)
            if orijinal_renkli is not None:
                scale = kare_boyut / 350.0
                
                for cnt in tum_contours:
                    (x, y), radius = cv2.minEnclosingCircle(cnt)
                    
                    x_gercek = x - en_iyi_dx
                    y_gercek = y - en_iyi_dy
                    
                    center_x = int(x_gercek * scale) + kb_x
                    center_y = int(y_gercek * scale) + kb_y
                    
                    r = int(radius * scale) + 15
                    cv2.circle(orijinal_renkli, (center_x, center_y), r, (0, 0, 255), 4)
                        
                isaretli_yol = os.path.join(isaretli_klasor, dosya_adi)
                is_success, im_buf_arr = cv2.imencode(".jpg", orijinal_renkli)
                if is_success:
                    im_buf_arr.tofile(isaretli_yol)
            
            # Raporlama
            hata_tipi = "Bilinmeyen"
            merkez_x, merkez_y = 0, 0
            if en_buyuk_cnt is not None:
                x, y, w, h = cv2.boundingRect(en_buyuk_cnt)
                merkez_x = int(((x + w/2) - en_iyi_dx) * scale) + kb_x
                merkez_y = int(((y + h/2) - en_iyi_dy) * scale) + kb_y
                
                oran = h / max(w, 1)
                if max_alan > 80: hata_tipi = "Tip 1: Buyuk Leke / Gocuk"
                elif oran > 2.5 or oran < 0.4: hata_tipi = "Tip 2: Cizik"
                else: hata_tipi = "Tip 3: Nokta Leke"
            
            parcalar = dosya_adi.replace(".JPg", "").replace(".jpg", "").split("_")
            tarih, saat, makine = "Bilinmiyor", "Bilinmiyor", "Bilinmiyor"
            if len(parcalar) >= 4:
                tarih = parcalar[0]
                saat_str = parcalar[1]
                if len(saat_str) == 6: saat = f"{saat_str[:2]}:{saat_str[2:4]}:{saat_str[4:]}"
                makine = parcalar[-1].replace("&", "").replace("Img", "")
                
            rapor_satirlari.append([tarih, saat, makine, dosya_adi, hata_tipi, int(max_alan), merkez_x, merkez_y])
            hatali_sayisi += 1
        else:
            saglam_sayisi += 1

    try:
        with open("uretim_raporu.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(rapor_satirlari)
    except Exception as e:
        pass

    print(f"\n[İŞLEM TAMAMLANDI]")
    print(f"----------------------------------------")
    print(f" Sağlam Olarak Değerlendirilen : {saglam_sayisi}")
    print(f" Hatalı Bulunup İşaretlenen    : {hatali_sayisi}")
    print(f" İşaretlenmiş görseller: {isaretli_klasor}")
    print(f"----------------------------------------")

if __name__ == '__main__':
    uretim_bandi_testini_baslat()
