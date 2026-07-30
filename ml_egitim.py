import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

# Ayarlar
veri_yolu = r'C:\Users\avser\OneDrive\Desktop\staj\islenmis_kapaklar'
model_kayit_yolu = r'C:\Users\avser\OneDrive\Desktop\staj\kapak_modeli.keras'
batch_size = 32
img_size = (128, 128)  # Egitim hizini artirmak ve bellekte yer acmak icin 128x128'e kucultuyoruz
epochs = 10

print("Veri Seti Yükleniyor...")
# Egitim Seti (%80)
train_ds = keras.utils.image_dataset_from_directory(
    veri_yolu,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size,
    color_mode="grayscale"
)

# Test/Dogrulama Seti (%20)
val_ds = keras.utils.image_dataset_from_directory(
    veri_yolu,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size,
    color_mode="grayscale"
)

sinif_isimleri = train_ds.class_names
print(f"Tespit Edilen Sınıflar: {sinif_isimleri}")

# Veriyi optimize et (hizli egitim icin RAM'de tut)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

print("Yapay Zeka Modeli (CNN) Kuruluyor...")
# Görüntü Sınıflandırma için özel Convolutional Neural Network (CNN) Modeli
model = keras.Sequential([
    # Resmi piksellerini 0-1 arasina normalize et
    layers.Rescaling(1./255, input_shape=(img_size[0], img_size[1], 1)),
    
    # 1. Konvolüsyon Katmanı (Kenar ve çizgi bulucu)
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    # 2. Konvolüsyon Katmanı (Şekil bulucu)
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    # 3. Konvolüsyon Katmanı (Kompleks özellik bulucu)
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    # Düzleştirme (Matrisleri tek boyutlu diziye çevir)
    layers.Flatten(),
    
    # Derin Öğrenme Karar Katmanları
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Ezberlemeyi önlemek için %50 nöronları rastgele kapat
    
    # Çıkış Katmanı (2 sınıf: OK ve NOK)
    layers.Dense(len(sinif_isimleri), activation='softmax')
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

model.summary()

print(f"\n--- EGITIM BASLIYOR! Toplam {epochs} Tur (Epoch) Surecek...\n")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# Modeli Kaydet
model.save(model_kayit_yolu)
print(f"\nEgitim Tamamlandi! Model '{model_kayit_yolu}' konumuna kaydedildi.")

# Sonuçları Göster
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\n--- TEST (HIC GORMEDIGI RESIMLER) BASARISI ---")
print(f"Doğruluk Oranı (Accuracy): %{val_acc * 100:.2f}")
