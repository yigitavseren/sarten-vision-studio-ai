import cv2
import os
import glob
import shutil

# Ayarlar
STAJ_KLASOR = r'C:\Users\avser\OneDrive\Desktop\staj'
YOLO_DATASET = os.path.join(STAJ_KLASOR, 'yolo_dataset')
YOLO_IMAGES = os.path.join(YOLO_DATASET, 'images', 'train')
YOLO_LABELS = os.path.join(YOLO_DATASET, 'labels', 'train')

# YOLO klasörlerini oluştur (Yoksa)
os.makedirs(YOLO_IMAGES, exist_ok=True)
os.makedirs(YOLO_LABELS, exist_ok=True)

# Sadece Hatalı (NOK) resimleri bul (2024 ile başlayanlar)
nok_resimler = [f for f in glob.glob(os.path.join(STAJ_KLASOR, '*.*')) if '2024' in os.path.basename(f) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]

print(f"Toplam etiketlenecek resim sayisi: {len(nok_resimler)}")
print("\n--- KULLANIM KILAVUZU ---")
print("1. Fareye sol tikla basili tutarak lekenin etrafina KUTU ÇİZ.")
print("2. Yanlis cizdiysen 'c' tusuna basip sil (Clear).")
print("3. Kutuyu cizdikten sonra kaydetmek ve SONRAKİ resme gecmek icin 'Boşluk (Space)' tusuna bas.")
print("4. Cikmak icin 'q' veya 'Esc' tusuna bas.")
print("5. Eger resimde leke bulamazsan, hicbir sey cizmeden 'Boşluk (Space)' tusuna bas.\n")

# Global değişkenler
drawing = False
ix, iy = -1, -1
boxes = []
img_copy = None

def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, img_copy, boxes
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing == True:
            temp = img_copy.copy()
            cv2.rectangle(temp, (ix, iy), (x, y), (0, 0, 255), 2)
            for b in boxes:
                cv2.rectangle(temp, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
            cv2.imshow('Etiketleyici', temp)
            
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, x2 = min(ix, x), max(ix, x)
        y1, y2 = min(iy, y), max(iy, y)
        
        if (x2 - x1) > 5 and (y2 - y1) > 5:
            boxes.append((x1, y1, x2, y2))
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imshow('Etiketleyici', img_copy)

cv2.namedWindow('Etiketleyici')
cv2.setMouseCallback('Etiketleyici', draw_rectangle)

for yol in nok_resimler:
    dosya_adi = os.path.basename(yol)
    txt_isim = dosya_adi.rsplit('.', 1)[0] + '.txt'
    
    hedef_img_yol = os.path.join(YOLO_IMAGES, dosya_adi)
    hedef_txt_yol = os.path.join(YOLO_LABELS, txt_isim)
    
    # Eger bu resim daha once etiketlenip kopyalanmissa, atla!
    if os.path.exists(hedef_txt_yol):
        continue
        
    img = cv2.imread(yol)
    if img is None: continue
    
    h, w = img.shape[:2]
    scale = 1.0
    if h > 800 or w > 800:
        scale = 800 / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)))
        
    img_copy = img.copy()
    boxes = []
    
    while True:
        cv2.imshow('Etiketleyici', img_copy)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '): # Boşluk tuşu (İleri)
            # Resmi hedef klasore kopyala (Karismasin diye)
            shutil.copy(yol, hedef_img_yol)
            
            if len(boxes) > 0:
                with open(hedef_txt_yol, 'w') as f:
                    for b in boxes:
                        x1, y1, x2, y2 = b
                        ox1, oy1 = x1 / scale, y1 / scale
                        ox2, oy2 = x2 / scale, y2 / scale
                        
                        bw = (ox2 - ox1) / w
                        bh = (oy2 - oy1) / h
                        cx = (ox1 + (ox2 - ox1)/2) / w
                        cy = (oy1 + (oy2 - oy1)/2) / h
                        
                        f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            else:
                # Leke yoksa bos txt olustur
                open(hedef_txt_yol, 'a').close()
            break
            
        elif key == ord('c'):
            boxes = []
            img_copy = img.copy()
            
        elif key == ord('q') or key == 27:
            cv2.destroyAllWindows()
            print("\nEtiketleme yarida kesildi. Kaldigin yerden devam edebilirsin.")
            exit()
            
cv2.destroyAllWindows()
print("\nMUHTESEM! TUM RESIMLER ETIKETLENDI! ARTIK YOLO EGITIMINE GECEBILIRIZ!")
