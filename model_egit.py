import cv2
import os
import glob
import numpy as np
import time

def modeli_egit_ve_kaydet():
    egitim_klasoru = r'C:\Users\avser\OneDrive\Desktop\staj\Egitim_Seti'
    model_dosyasi = r'C:\Users\avser\OneDrive\Desktop\staj\egitilmis_model.npy'

    print("==================================================")
    print("AŞAMA 1: MAKİNE EĞİTİLİYOR (TRAINING)")
    print("==================================================")
    
    egitim_resimleri = glob.glob(f"{egitim_klasoru}/*.jpg")
    if not egitim_resimleri:
        print("[HATA] 'Egitim_Seti' klasörü boş! Lütfen önce 'veri_cogaltici.py' kodunu çalıştırın.")
        return

    print(f"Toplam {len(egitim_resimleri)} adet çoğaltılmış veri bulundu.")
    print("Makine doğru kapağı öğreniyor, lütfen bekleyin...")
    
    # Optimum öğrenme için 360 açıyı seçiyoruz (1 referans kapağın tam dönüşü)
    secili_egitim_resimleri = egitim_resimleri[:360] 
    
    t0 = time.time()
    hafiza = []
    
    for i, yol in enumerate(secili_egitim_resimleri):
        arr = np.fromfile(yol, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            hafiza.append(img)
            
    # NumPy dizisi olarak paketle
    model_array = np.array(hafiza, dtype=np.uint8)
    
    # Modele fiziksel olarak diske kaydet
    np.save(model_dosyasi, model_array)
    
    sure = time.time() - t0
    print(f"\n[EĞİTİM BAŞARILI]")
    print(f"-> {len(hafiza)} farklı kapak açısı {sure:.2f} saniyede ezberlendi.")
    print(f"-> Model başarıyla diske kaydedildi: {model_dosyasi}")
    print("-> Artık 'uretim_bandi_test.py' dosyasını çalıştırarak sıfır zaman kaybıyla test yapabilirsiniz!")

if __name__ == '__main__':
    modeli_egit_ve_kaydet()
