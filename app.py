# app.py
import os
import io
import json
import pickle
import requests
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D

APP_ROOT = os.path.dirname(__file__)
PRODUCTS_FILE = os.path.join(APP_ROOT, "products.json")
EMB_FILE = os.path.join(APP_ROOT, "embeddings.pkl")

app = Flask(__name__)

# Build feature extractor
def build_model():
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
    x = GlobalAveragePooling2D()(base.output)
    model = Model(inputs=base.input, outputs=x)
    return model

model = build_model()

# Load products
with open(PRODUCTS_FILE, "r") as f:
    PRODUCTS = json.load(f)

# Load or compute embeddings
def ensure_embeddings():
    if os.path.exists(EMB_FILE):
        with open(EMB_FILE, "rb") as f:
            data = pickle.load(f)
            return data["ids"], data["embeddings"]
    # else compute quickly (compute for images using requests)
    ids = []
    embs = []
    for p in PRODUCTS:
        try:
            resp = requests.get(p["image_url"], timeout=10)
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img = img.resize((224,224))
            arr = np.array(img).astype('float32')
            x = np.expand_dims(arr, axis=0)
            x = preprocess_input(x)
            feat = model.predict(x, verbose=0)[0]
            feat = feat / (np.linalg.norm(feat) + 1e-10)
            ids.append(p["id"])
            embs.append(feat)
            print("Computed emb for", p["id"])
        except Exception as e:
            print("Error embedding", p["id"], e)
    embs = np.vstack(embs)
    with open(EMB_FILE, "wb") as f:
        pickle.dump({"ids": ids, "embeddings": embs}, f)
    return ids, embs

IDS, EMBEDDINGS = ensure_embeddings()

def image_from_file(file_storage):
    img = Image.open(file_storage.stream).convert("RGB")
    img = img.resize((224,224))
    arr = np.array(img).astype('float32')
    return arr

def image_from_url(url):
    resp = requests.get(url, timeout=10)
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    img = img.resize((224,224))
    arr = np.array(img).astype('float32')
    return arr

def get_embedding_from_array(arr):
    x = np.expand_dims(arr, axis=0)
    x = preprocess_input(x)
    feat = model.predict(x, verbose=0)[0]
    feat = feat / (np.linalg.norm(feat) + 1e-10)
    return feat

def cosine_similarity(a, b):
    # a: (d,), b: (N, d)
    sims = np.dot(b, a)  # since both normalized
    return sims

@app.route("/", methods=["GET"])
def index():
    categories = sorted(list({p["category"] for p in PRODUCTS}))
    return render_template("index.html", categories=categories)

@app.route("/search", methods=["POST"])
def search():
    # get image (upload or url)
    filter_cat = request.form.get("category", "All")
    top_k = int(request.form.get("top_k", 8))
    img_arr = None

    if 'image_file' in request.files and request.files['image_file'].filename != '':
        img_arr = image_from_file(request.files['image_file'])
    else:
        url = request.form.get("image_url", "").strip()
        if url:
            try:
                img_arr = image_from_url(url)
            except Exception as e:
                return f"Failed to fetch image from URL: {e}", 400
        else:
            return "No image provided", 400

    query_emb = get_embedding_from_array(img_arr)
    sims = cosine_similarity(query_emb, EMBEDDINGS)  # shape (N,)
    # build results: sorted by descending sim
    sorted_idx = np.argsort(-sims)
    results = []
    for idx in sorted_idx:
        pid = IDS[idx]
        p = next((x for x in PRODUCTS if x["id"] == pid), None)
        if p is None:
            continue
        if filter_cat and filter_cat != "All" and p["category"] != filter_cat:
            continue
        results.append({"id": p["id"], "name": p["name"], "category": p["category"],
                        "image_url": p["image_url"], "score": float(sims[idx])})
        if len(results) >= top_k:
            break

    # prepare image preview as data URL to show the uploaded image back
    # convert arr to JPEG bytes
    from base64 import b64encode
    im = Image.fromarray(img_arr.astype('uint8'))
    buf = io.BytesIO()
    im.save(buf, format='JPEG')
    data = b64encode(buf.getvalue()).decode('utf-8')
    preview_dataurl = f"data:image/jpeg;base64,{data}"

    return render_template("results.html", results=results, query_image=preview_dataurl)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
