# Visual Product Matcher (Flask + MobileNetV2)

## Setup (recommended: Python 3.10+ and virtualenv)

1. Create venv & activate:
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows

2. Install dependencies:
   pip install -r requirements.txt

3. (Optional but recommended) Pre-compute embeddings:
   python compute_embeddings.py
   This will download product images and create `embeddings.pkl`. It speeds up runtime.

   If you skip this, the Flask app will compute embeddings on the first run (slower).

4. Run the Flask app:
   python app.py

5. Open http://127.0.0.1:5000 in your browser.

## Notes
- products.json contains 50 demo items with placeholder images (picsum.photos).
- Replace image URLs in products.json with your product catalog (real images) for production.
- For a production deployment, use a WSGI server (gunicorn/uvicorn) and consider caching embeddings + using a GPU or optimized inference.

## How it works (short)
- MobileNetV2 (imagenet weights) extracts feature vectors (GlobalAveragePool).
- Feature vectors are L2-normalized; similarity = dot product (cosine since normalized).
