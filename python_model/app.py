import os, sys, numpy as np, tensorflow as tf
from tensorflow.keras.preprocessing import image
from keras import Sequential
from keras.layers import TFSMLayer  # Keras 3

# Silenciar logs de TF (opcional)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

HERE = os.path.dirname(__file__)
MODEL_SAVED_DIR = os.path.join(HERE, "tm_saved_model")   # carpeta con saved_model.pb
MODEL_H5_PATH   = os.path.join(HERE, "teachable_model.h5")
LABELS_TXT      = os.path.join(HERE, "labels.txt")

print("Cargando modelo...")
model = None

if os.path.isdir(MODEL_SAVED_DIR):
    # En Keras 3, SavedModel se carga con TFSMLayer
    # "serving_default" es el endpoint por defecto exportado por TM
    model = Sequential([TFSMLayer(MODEL_SAVED_DIR, call_endpoint="serving_default")])
    model.trainable = False
    print("Modelo cargado (SavedModel + TFSMLayer) ✅")
elif os.path.exists(MODEL_H5_PATH):
    # Respaldo: .h5 (si usas TF/Keras compatibles con H5)
    model = tf.keras.models.load_model(MODEL_H5_PATH, compile=False)
    print("Modelo cargado (.h5) ✅")
else:
    raise FileNotFoundError("No se encontró tm_saved_model/ ni teachable_model.h5")

# Warm-up (opcional)
dummy = np.zeros((1,224,224,3), dtype=np.float32)
_ = model(dummy)

# Etiquetas
if os.path.exists(LABELS_TXT):
    with open(LABELS_TXT, "r", encoding="utf-8") as f:
        CLASSES = [ln.strip() for ln in f if ln.strip()]
else:
    CLASSES = [
        "American Goldfinch","Barn Owl","Carmine Bee-eater",
        "Downy Woodpecker","Emperor Penguin","Flamingo"
    ]

def preprocess(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, 0).astype("float32") / 255.0
    return x

def predict_species(img_path):
    x = preprocess(img_path)
    pred = model(x)

    # TFSMLayer puede devolver un tensor o un dict de tensores; normalizamos a vector
    if isinstance(pred, dict):
        pred = list(pred.values())[0]
    probs = np.array(pred)[0]

    idx = int(np.argmax(probs))
    conf = float(probs[idx]) * 100.0
    top3_idx = np.argsort(-probs)[:3].tolist()
    top3 = [(CLASSES[i] if i < len(CLASSES) else f"Clase {i}", float(probs[i]) * 100.0) for i in top3_idx]
    return (CLASSES[idx] if idx < len(CLASSES) else f"Clase {idx}"), conf, top3

if __name__ == "__main__":
    # Puedes pasar una ruta: python app.py ruta\imagen.jpg
    test_image = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "samples", "test_bird.jpg")

    if not os.path.exists(test_image):
        print(f"⚠️ No se encontró la imagen: {test_image}")
        print("   Pasa una ruta como argumento o coloca un archivo en python_model/samples/test_bird.jpg")
        sys.exit(1)

    label, conf, top3 = predict_species(test_image)
    print(f"🦜 Especie predicha: {label} ({conf:.2f}%)")
    print("Top-3:")
    for name, p in top3:
        print(f"  – {name:20s} {p:6.2f}%")
