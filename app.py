import base64, io, json
import numpy as np
from flask import Flask, request, render_template_string
from PIL import Image
from tensorflow import keras

MODEL_FILE = "cnn_model.keras"

app = Flask(__name__)
model = keras.models.load_model(MODEL_FILE)
classes = json.load(open("classes.json"))

PAGE = """
<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Land Cover Classifier</title>
<style>
  body { font-family: Segoe UI, Arial; background: #e8efe9; color: #16291f;
         margin: 0; padding: 32px 16px; }
  .card { max-width: 560px; margin: auto; background: white; padding: 28px;
          border-radius: 12px; border-top: 8px solid #2f6b4f; }
  h1 { margin: 0 0 4px; }
  form { border: 2px dashed #9bb8a6; padding: 16px; border-radius: 8px; }
  button { background: #2f6b4f; color: white; border: 0; padding: 10px 20px;
           border-radius: 6px; cursor: pointer; margin-top: 12px; }
  img { width: 192px; image-rendering: pixelated; border-radius: 8px;
        display: block; margin-top: 20px; }
  .row { display: flex; align-items: center; gap: 10px; margin: 6px 0;
         font-size: 14px; }
  .name { width: 160px; }
  .track { flex: 1; background: #edf1ee; border-radius: 6px; }
  .bar { height: 12px; background: #2f6b4f; border-radius: 6px; }
  .pct { width: 48px; text-align: right; }
</style>
<div class="card">
  <h1>Land Cover Classifier</h1>
  <p>Upload a satellite image tile to identify the land type.</p>
  <form method="post" enctype="multipart/form-data">
    <input type="file" name="image" accept="image/*" required><br>
    <button>Classify image</button>
  </form>
  {% if rows %}
    <img src="data:image/png;base64,{{ picture }}" alt="Uploaded tile">
    <h2>Prediction: {{ rows[0][0] }}</h2>
    {% for name, p in rows %}
      <div class="row">
        <span class="name">{{ name }}</span>
        <div class="track"><div class="bar" style="width: {{ p }}%"></div></div>
        <span class="pct">{{ "%.1f"|format(p) }}%</span>
      </div>
    {% endfor %}
  {% endif %}
</div>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    rows, picture = None, None
    if request.method == "POST":
        img = Image.open(request.files["image"].stream).convert("RGB").resize((64, 64))
        probs = model.predict(np.array(img)[None], verbose=0)[0]
        rows = sorted(zip(classes, probs * 100), key=lambda r: -r[1])
        buf = io.BytesIO()
        img.save(buf, "PNG")
        picture = base64.b64encode(buf.getvalue()).decode()
    return render_template_string(PAGE, rows=rows, picture=picture)

if __name__ == "__main__":
    app.run()