from ultralytics import YOLO
import os

def main():
    print("YOLOv8 Egitimi Basliyor...")
    
    # Pre-trained YOLOv8 nano modelini yukle (hizli egitim icin en kucugu)
    model = YOLO('yolov8n.pt')
    
    STAJ_KLASOR = r'C:\Users\avser\OneDrive\Desktop\staj'
    DATA_YAML = os.path.join(STAJ_KLASOR, 'yolo_dataset', 'data.yaml')
    
    # Modeli egit
    # CPU uzerinde calisacagimiz icin workers=1, batch=4 yapiyoruz (RAM/Islemci sismemesi icin)
    # epochs=20 ile basliyoruz, eger yetmezse artiririz
    results = model.train(
        data=DATA_YAML,
        epochs=30,
        imgsz=640,
        batch=4,
        workers=1,
        project=os.path.join(STAJ_KLASOR, 'yolo_sonuclar'),
        name='leke_tespiti',
        device='cpu' # GPU olmadigini varsayiyoruz
    )
    
    print("\nEgitim Tamamlandi!")
    print("En iyi model sunun icinde kaydedildi: yolo_sonuclar/leke_tespiti/weights/best.pt")

if __name__ == '__main__':
    main()
