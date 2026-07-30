import cv2
import os
import glob
import shutil
import csv
import numpy as np
from skimage.metrics import structural_similarity as ssim

def hata_ayiklamayi_baslat():
    # Senin masaüstü klasör yapına birebir uyumlu yollar:
    referans_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\Yeni klasör'
    test_klasoru = r'C:\Users\avser\OneDrive\Desktop\staj' # Test görsellerinin bulunduğu ana klasör
    isaretli_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\isaretli_hatalilar'

    # İşaretli klasörü yoksa otomatik oluştur
    if not os.path.exists(isaretli_klasor):
        os.makedirs(isaretli_klasor)

    # Günlük rapor için liste (Başlıkları ekliyoruz)
    rapor_satirlari = [["Tarih", "Saat", "Makine", "Dosya_Adi", "Hata_Tipi", "Leke_Alani_PX", "Merkez_X", "Merkez_Y"]]

    # 1. Sağlam referans (OK) görsellerini belleğe yükle
    ref_yollari = list(set(glob.glob(f"{referans_klasor}/*.jpg") + glob.glob(f"{referans_klasor}/*.JPG")))
    referanslar = []
    
    print("Sağlam referans görseller belleğe yükleniyor...")
    for yont in ref_yollari:
        img_array = np.fromfile(yont, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Standart karşılaştırma boyutu (350x350)
            img = cv2.resize(img, (350, 350))
            referanslar.append(img)
            
    if not referanslar:
        print("[HATA] Hiç referans görsel bulunamadı! Önce veri çoğaltma kodunu çalıştırdığından emin ol.")
        return

    print(f"Toplam {len(referanslar)} adet referans varyasyonu yüklendi.")
    
    # --- 360 DERECE REFERANS ÇOĞALTMA (Veri Çoğaltma - Data Augmentation) ---
    print("Referans görseli hafızada 360 derece döndürülerek olasılıklar hesaplanıyor (Bu işlem sadece 1 kez yapılır)...")
    tek_referans = referanslar[0]
    h, w = tek_referans.shape
    merkez = (w // 2, h // 2)
    
    cogaltilmis_referanslar = []
    for aci in range(360):
        # 1'er derece açılarla döndürme matrisi
        M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
        donmus_ref = cv2.warpAffine(tek_referans, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cogaltilmis_referanslar.append(donmus_ref)
        
    print("360 adet varyasyon başarıyla hafızaya alındı!")

    # 2. Ana staj klasöründeki test görsellerini bul
    tum_jpgler = list(set(glob.glob(f"{test_klasoru}/*.JPG") + glob.glob(f"{test_klasoru}/*.jpg")))
    
    if not tum_jpgler:
        print(f"[HATA] Taranacak test görseli bulunamadı!")
        return

    print(f"\nToplam {len(tum_jpgler)} adet test görseli taranıyor, lütfen bekle...")
    
    hatali_sayisi = 0
    saglam_sayisi = 0

    # Arka planı görmezden gelmek için maske (Kapak R=140)
    ic_maske = np.zeros((350, 350), dtype=np.uint8)
    cv2.circle(ic_maske, (175, 175), 140, 255, -1)
    
    # 3. Test döngüsü
    for test_yolu in tum_jpgler:
        dosya_adi = os.path.basename(test_yolu)
        test_img_array = np.fromfile(test_yolu, np.uint8)
        test_img = cv2.imdecode(test_img_array, cv2.IMREAD_GRAYSCALE)
        
        if test_img is None:
            continue
            
        test_img = cv2.resize(test_img, (350, 350))
        
        # --- AŞAMA 1: GENEL HATA KONTROLÜ (SSIM) ---
        skor, _ = ssim(test_img, tek_referans, full=True, data_range=255)
        buyuk_hata_var_mi = skor < 0.75
        
        # --- AŞAMA 2: HIZLI 360 DERECE HİZALAMA (ROTASYON + KAYMA) ---
        center_crop = test_img[50:300, 50:300]
        
        en_iyi_skor = -1
        en_iyi_ref = None
        en_iyi_dx, en_iyi_dy = 0, 0
        
        for donmus_ref in cogaltilmis_referanslar:
            res = cv2.matchTemplate(donmus_ref, center_crop, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            
            if max_val > en_iyi_skor:
                en_iyi_skor = max_val
                en_iyi_ref = donmus_ref
                en_iyi_dx = max_loc[0] - 50
                en_iyi_dy = max_loc[1] - 50
                
        # Test resmini X,Y ekseninde kaydırıp tam oturtalım (Açı zaten en_iyi_ref ile eşitlendi)
        M_kaydir = np.float32([[1, 0, en_iyi_dx], [0, 1, en_iyi_dy]])
        hizali_test = cv2.warpAffine(test_img, M_kaydir, (350, 350))
        
        # --- AŞAMA 3: KUSURSUZ FARK ALMA VE LEKE TESPİTİ ---
        # Parlaklık Eşitleme
        mean_test = cv2.mean(hizali_test, mask=ic_maske)[0]
        mean_ref = cv2.mean(en_iyi_ref, mask=ic_maske)[0]
        hizali_test_esit = cv2.convertScaleAbs(hizali_test, alpha=1.0, beta=(mean_ref - mean_test))
        
        # Sadece İç Kısma Bak
        fark = cv2.absdiff(hizali_test_esit, en_iyi_ref)
        fark = cv2.bitwise_and(fark, fark, mask=ic_maske)
        
        # Siyah Noktalar İçin Threshold
        _, thresh = cv2.threshold(fark, 35, 255, cv2.THRESH_BINARY)
        
        # 1-2 Piksellik gürültüleri sil (Gerçek lekeyi silmemek için en fazla 2x2 kullanıyoruz)
        kernel = np.ones((2, 2), np.uint8)
        temiz = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        tum_contours = []
        en_buyuk_cnt = None
        max_alan = 0
        hata_var_mi = False
        
        for cnt in contours:
            alan = cv2.contourArea(cnt)
            if alan > 3: # En az 3 piksel
                hata_var_mi = True
                tum_contours.append(cnt)
                if alan > max_alan:
                    max_alan = alan
                    en_buyuk_cnt = cnt
                    
        # Eğer Kaan abinin istediği gibi SSIM düşükse VEYA ufak leke bulduysak işaretle
        if buyuk_hata_var_mi or hata_var_mi:
            
            # --- HATAYI KIRMIZI DAİRE İÇİNE ALMA (İşaretleme) ---
            orijinal_renkli = cv2.imdecode(test_img_array, cv2.IMREAD_COLOR)
            if orijinal_renkli is not None:
                scale_x = orijinal_renkli.shape[1] / 350.0
                scale_y = orijinal_renkli.shape[0] / 350.0
                
                for cnt in tum_contours:
                    (x, y), radius = cv2.minEnclosingCircle(cnt)
                    
                    # Hizalı koordinatı orijinal hizasız koordinata çevir (DX, DY)
                    x_gercek = x - en_iyi_dx
                    y_gercek = y - en_iyi_dy
                    
                    center = (int(x_gercek * scale_x), int(y_gercek * scale_y))
                    r = int(radius * max(scale_x, scale_y)) + 15
                    cv2.circle(orijinal_renkli, center, r, (0, 0, 255), 4)
                        
                isaretli_yol = os.path.join(isaretli_klasor, dosya_adi)
                is_success, im_buf_arr = cv2.imencode(".jpg", orijinal_renkli)
                if is_success:
                    im_buf_arr.tofile(isaretli_yol)
            # ---------------------------------------------------
            
            # --- HATA SINIFLANDIRMA VE LOGLAMA ---
            hata_tipi = "Bilinmeyen"
            merkez_x, merkez_y = 0, 0
            
            if en_buyuk_cnt is not None:
                x, y, w, h = cv2.boundingRect(en_buyuk_cnt)
                merkez_x = int(((x + w/2) - en_iyi_dx) * scale_x)
                merkez_y = int(((y + h/2) - en_iyi_dy) * scale_y)
                
                oran = h / max(w, 1)
                if max_alan > 80:
                    hata_tipi = "Tip 1: Buyuk Leke / Gocuk"
                elif oran > 2.5 or oran < 0.4:
                    hata_tipi = "Tip 2: Cizik"
                else:
                    hata_tipi = "Tip 3: Nokta Leke"
            elif buyuk_hata_var_mi:
                hata_tipi = "Tip 1: Yapisal Deformasyon (Genel Kayma)"
            
            # İsimden verileri çek
            parcalar = dosya_adi.replace(".JPg", "").replace(".jpg", "").split("_")
            tarih, saat, makine = "Bilinmiyor", "Bilinmiyor", "Bilinmiyor"
            if len(parcalar) >= 4:
                tarih = parcalar[0]
                saat_str = parcalar[1]
                if len(saat_str) == 6:
                    saat = f"{saat_str[:2]}:{saat_str[2:4]}:{saat_str[4:]}"
                makine = parcalar[-1].replace("&", "").replace("Img", "")
                
            rapor_satirlari.append([tarih, saat, makine, dosya_adi, hata_tipi, int(max_alan), merkez_x, merkez_y])
            
            hatali_sayisi += 1
        else:
            saglam_sayisi += 1

    # Raporu Excel'de açılabilen CSV olarak kaydet
    try:
        with open("gunluk_rapor.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(rapor_satirlari)
    except Exception as e:
        print(f"Rapor kaydedilemedi: {e}")

    print(f"\n[İŞLEM TAMAMLANDI]")
    print(f"----------------------------------------")
    print(f" Sağlam Olarak Değerlendirilen : {saglam_sayisi}")
    print(f" Hatalı Bulunup İşaretlenen    : {hatali_sayisi}")
    print(f" İşaretlenmiş görseller şuraya kaydedildi: {isaretli_klasor}")
    print(f" Rapor dosyası 'gunluk_rapor.csv' dizine oluşturuldu! (Excel ile açabilirsiniz)")
    print(f"----------------------------------------")

if __name__ == '__main__':
    hata_ayiklamayi_baslat()