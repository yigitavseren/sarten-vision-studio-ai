import os
import glob
import random
import shutil

STAJ_KLASOR = r'C:\Users\avser\OneDrive\Desktop\staj'
YOLO_DATASET = os.path.join(STAJ_KLASOR, 'yolo_dataset')
TRAIN_IMG = os.path.join(YOLO_DATASET, 'images', 'train')
TRAIN_LBL = os.path.join(YOLO_DATASET, 'labels', 'train')
VAL_IMG = os.path.join(YOLO_DATASET, 'images', 'val')
VAL_LBL = os.path.join(YOLO_DATASET, 'labels', 'val')

# Val klasorlerini olustur
os.makedirs(VAL_IMG, exist_ok=True)
os.makedirs(VAL_LBL, exist_ok=True)

# Train klasorundeki tum resimleri bul
resimler = glob.glob(os.path.join(TRAIN_IMG, '*.jpg'))
resimler.extend(glob.glob(os.path.join(TRAIN_IMG, '*.png')))
resimler.extend(glob.glob(os.path.join(TRAIN_IMG, '*.jpeg')))
resimler.extend(glob.glob(os.path.join(TRAIN_IMG, '*.JPg')))

print(f"Toplam resim: {len(resimler)}")

# %20 sini validation (test) icin ayir
val_sayisi = int(len(resimler) * 0.2)
random.seed(42)
val_resimler = random.sample(resimler, val_sayisi)

tasinan_sayi = 0
for img_path in val_resimler:
    dosya_adi = os.path.basename(img_path)
    txt_adi = dosya_adi.rsplit('.', 1)[0] + '.txt'
    
    lbl_path = os.path.join(TRAIN_LBL, txt_adi)
    
    hedef_img = os.path.join(VAL_IMG, dosya_adi)
    hedef_lbl = os.path.join(VAL_LBL, txt_adi)
    
    # Resimleri tasi
    if os.path.exists(img_path):
        shutil.move(img_path, hedef_img)
    # Txt leri tasi
    if os.path.exists(lbl_path):
        shutil.move(lbl_path, hedef_lbl)
    tasinan_sayi += 1

print(f"{tasinan_sayi} adet resim ve etiket Validation (val) klasorune tasindi.")

# data.yaml dosyasini olustur
yaml_yol = os.path.join(YOLO_DATASET, 'data.yaml')
yaml_icerik = f"""
path: {YOLO_DATASET}
train: images/train
val: images/val

names:
  0: Leke
"""

with open(yaml_yol, 'w', encoding='utf-8') as f:
    f.write(yaml_icerik.strip())

print("data.yaml dosyasi basariyla olusturuldu.")
