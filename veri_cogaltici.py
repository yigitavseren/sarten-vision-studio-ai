import cv2
import os
import glob
import numpy as np

def veri_cogalt():
    kaynak_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\Yeni klasör'
    hedef_klasor = r'C:\Users\avser\OneDrive\Desktop\staj\Egitim_Seti'

    # Hedef klasör yoksa oluştur, varsa içini temizleme şimdilik sadece oluştur
    if not os.path.exists(hedef_klasor):
        os.makedirs(hedef_klasor)

    # Kaynak klasördeki resimleri bul
    resim_yollari = list(set(glob.glob(f"{kaynak_klasor}/*.jpg") + glob.glob(f"{kaynak_klasor}/*.JPG")))
    
    if not resim_yollari:
        print("[HATA] 'Yeni klasör' içinde sağlam kapak resmi bulunamadı!")
        return

    print(f"Toplam {len(resim_yollari)} adet sağlam referans resmi bulundu.")
    print("Her bir resim 1'er derece açı ile (360 kez) döndürülerek Eğitim Seti oluşturuluyor...\n")

    toplam_uretilen = 0

    for i, resim_yolu in enumerate(resim_yollari):
        dosya_adi = os.path.basename(resim_yolu).split('.')[0]
        
        # Resmi yükle
        img_array = np.fromfile(resim_yolu, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            continue
            
        # --- ELİPS SORUNU ÇÖZÜMÜ ---
        # Resim 1600x1200 (dikdörtgen) olduğu için direkt 350x350'ye sıkıştırmak kapağı elips yapıyordu.
        # Bu yüzden önce tam ortadan 1200x1200'lük mükemmel bir kare keseceğiz.
        h_orj, w_orj = img.shape
        if w_orj > h_orj:
            kb = (w_orj - h_orj) // 2
            img_kare = img[:, kb : kb + h_orj]
        else:
            kb = (h_orj - w_orj) // 2
            img_kare = img[kb : kb + w_orj, :]
            
        # Makine öğrenmesi için standart boyut (Artık kusursuz bir daire)
        img = cv2.resize(img_kare, (350, 350))
        
        h, w = img.shape
        merkez = (w // 2, h // 2)

        print(f"[{i+1}/{len(resim_yollari)}] '{dosya_adi}' çoğaltılıyor...")

        # 360 derece döndür ve kaydet
        for aci in range(360):
            # Döndürme matrisini hesapla
            M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
            
            # Resmi döndür
            donmus_resim = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            
            # Yeni dosya adı (Örn: ok_1_aci_042.jpg)
            yeni_dosya_adi = f"{dosya_adi}_aci_{aci:03d}.jpg"
            yeni_dosya_yolu = os.path.join(hedef_klasor, yeni_dosya_adi)
            
            # Kaydet
            is_success, im_buf = cv2.imencode(".jpg", donmus_resim)
            if is_success:
                im_buf.tofile(yeni_dosya_yolu)
                toplam_uretilen += 1

    print("\n[VERİ ÇOĞALTMA BAŞARILI]")
    print("----------------------------------------")
    print(f" Toplam üretilen Eğitim görseli: {toplam_uretilen}")
    print(f" Kayıt yeri: {hedef_klasor}")
    print("----------------------------------------")
    print("Artık 'yapay_zeka.py' kodu ile makineyi bu klasörden eğitebilirsiniz!")

if __name__ == '__main__':
    veri_cogalt()