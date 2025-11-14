# compute_embeddings.py
import json
import os
import pickle
import io
import requests
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D

MODEL_NAME = "mobilenet_v2"
EMB_FILE = "embeddings.pkl"
PRODUCTS_FILE = "products.json"

def load_products():
    with open(PRODUCTS_FILE, "r") as f:
        return json.load(f)

def load_image_from_url(url, target_size=(224,224)):
    resp = requests.get(url, timeout=10)
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img)
    return arr

def build_model():
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    x = GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=x)
    return model

def compute_embeddings():
    products = load_products()
    model = build_model()
    embeddings = []
    ids = []
    for p in products:
        try:
            img_arr = load_image_from_url(p["image_url"])
            x = np.expand_dims(img_arr, axis=0).astype('float32')
            x = preprocess_input(x)
            feat = model.predict(x, verbose=0)[0]
            # L2 normalize
            feat = feat / np.linalg.norm(feat)
            embeddings.append(feat)
            ids.append(p["id"])
            print(f"Computed embedding for product {p['id']}")
        except Exception as e:
            print(f"Failed for {p['id']}: {e}")
    embeddings = np.vstack(embeddings)
    with open(EMB_FILE, "wb") as f:
        pickle.dump({"ids": ids, "embeddings": embeddings}, f)
    print("Saved embeddings to", EMB_FILE)

if __name__ == "__main__":
    compute_embeddings()
