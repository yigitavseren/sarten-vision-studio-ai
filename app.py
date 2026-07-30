import cv2
import numpy as np
import glob
import os
import base64
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

STAJ_KLASOR = r'C:\Users\avser\OneDrive\Desktop\staj'
MODEL_YOLU = os.path.join(STAJ_KLASOR, 'yolo_sonuclar', 'leke_tespiti', 'weights', 'best.pt')

# Modeli Global olarak yükle (Sunucu ilk açıldığında)
model = None
if os.path.exists(MODEL_YOLU):
    try:
        model = YOLO(MODEL_YOLU)
        print("YOLOv8 Modeli Basariyla Yuklendi!")
    except Exception as e:
        print(f"YOLO Yuklenirken Hata: {e}")
else:
    print(f"UYARI: Model henuz bulunamadi ({MODEL_YOLU}). Egitim bitmemis olabilir.")

# Resimleri base64'e ceviren yardimci fonksiyon
def image_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

def get_image_list():
    """Staj klasorundeki tum JPG/PNG dosyalarini listeler"""
    resimler = []
    types = ('*.jpg', '*.jpeg', '*.png')
    for ext in types:
        resimler.extend(glob.glob(os.path.join(STAJ_KLASOR, ext)))
    # Sadece dosya isimlerini al
    return [os.path.basename(r) for r in resimler]

@app.route('/')
def index():
    resimler = get_image_list()
    # Eger resim bulunamazsa bos liste dondur
    return render_template('index.html', resimler=resimler)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'resim_adi' not in data:
        return jsonify({'error': 'Dosya adi eksik'}), 400
        
    filename = data['resim_adi']
    filepath = os.path.join(STAJ_KLASOR, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'Dosya bulunamadi'}), 404
        
    # Orijinal resmi oku
    img = cv2.imread(filepath)
    if img is None:
        return jsonify({'error': 'Resim okunamadi'}), 500
        
    # Orijinal resmin boyutlarini biraz ufalt (gösterim için cok buyukse)
    h, w = img.shape[:2]
    if h > 800 or w > 800:
        scale = 800 / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)))
        
    orijinal_b64 = image_to_base64(img)
    
    # Eger model yukluyse YOLO ile analiz et
    if model is not None:
        # YOLO inference (Tahmin)
        results = model.predict(source=img, conf=0.25, save=False, verbose=False)
        
        # YOLO'nun buldugu bounding box'lari resmin uzerine ciz
        res = results[0]
        annotated_img = res.plot()
        
        if len(res.boxes) > 0:
            sinif = "HATALI (NOK)"
            best_conf = float(res.boxes.conf[0]) * 100
            guven = f"%{best_conf:.1f}"
        else:
            sinif = "SAGLAM (OK)"
            guven = "%100.0"
            
        islenmis_b64 = image_to_base64(annotated_img)
        heatmap_b64 = image_to_base64(annotated_img)
        
    else:
        sinif = "Model Bekleniyor"
        guven = "%0"
        islenmis_b64 = orijinal_b64
        heatmap_b64 = orijinal_b64

    return jsonify({
        'sonuc': sinif,
        'guven': guven,
        'orijinal': orijinal_b64,
        'islenmis': islenmis_b64,
        'heatmap': heatmap_b64
    })

if __name__ == '__main__':
    # Flask sunucusunu baslat
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)
