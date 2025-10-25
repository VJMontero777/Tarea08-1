import os, csv, sys
from glob import glob
from tqdm import tqdm
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

HERE = os.path.dirname(__file__)

# Prioridad: SavedModel (carpeta)  →  respaldo: .h5
MODEL_SAVED_DIR = os.path.join(HERE, "tm_saved_model")   # carpeta con saved_model.pb
MODEL_H5_PATH   = os.path.join(HERE, "teachable_model.h5")
LABELS_TXT      = os.path.join(HERE, "labels.txt")

print("Cargando modelo…")
if os.path.isdir(MODEL_SAVED_DIR):
    model = tf.keras.models.load_model(MODEL_SAVED_DIR)
    print("Modelo cargado (SavedModel) ✅")
elif os.path.exists(MODEL_H5_PATH):
    model = tf.keras.models.load_model(MODEL_H5_PATH, compile=False)
    print("Modelo cargado (.h5) ✅")
else:
    raise FileNotFoundError("No se encontró tm_saved_model/ ni teachable_model.h5")

# Etiquetas
if os.path.exists(LABELS_TXT):
    with open(LABELS_TXT, "r", encoding="utf-8") as f:
        CLASSES = [ln.strip() for ln in f if ln.strip()]
else:
    CLASSES = [
        "American Goldfinch",
        "Barn Owl",
        "Carmine Bee-eater",
        "Downy Woodpecker",
        "Emperor Penguin",
        "Flamingo"
    ]

def preprocess(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0
    return x

def predict_probs(img_path):
    x = preprocess(img_path)
    return model.predict(x)[0]

def main():
    in_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "samples")
    out_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "predictions.csv")

    exts = ("*.jpg","*.jpeg","*.png","*.bmp","*.webp")
    files = []
    for e in exts:
        files.extend(glob(os.path.join(in_dir, "**", e), recursive=True))
    files = sorted(files)

    if not files:
        print(f"⚠️ No se encontraron imágenes en: {in_dir}")
        return

    print(f"Procesando {len(files)} imágenes desde {in_dir} …")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["file", "top1_label", "top1_conf(%)", "top2_label", "top2_conf(%)", "top3_label", "top3_conf(%)"]
        writer.writerow(header)

        for path in tqdm(files):
            probs = predict_probs(path)
            idx_sorted = np.argsort(-probs)[:3]
            top = [(CLASSES[i] if i < len(CLASSES) else f"Clase {i}", float(probs[i]) * 100.0) for i in idx_sorted]
            row = [os.path.relpath(path, HERE)]
            for name, p in top:
                row.extend([name, f"{p:.2f}"])
            writer.writerow(row)

    print(f"✅ CSV guardado en: {out_csv}")

if __name__ == "__main__":
    main()
