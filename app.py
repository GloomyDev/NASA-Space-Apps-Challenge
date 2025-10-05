from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Any, Tuple
import json, io, sys

import numpy as np
import pandas as pd
from joblib import load
from flask import Flask, request, jsonify, render_template

# -----------------------------------------------------------------------------
# Directorios base
# -----------------------------------------------------------------------------
BASE_DIR   = Path(__file__).resolve().parent
TEMPLATES  = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = BASE_DIR / "models"    
ALT_MODELS = Path("/mnt/data")      

app = Flask(__name__, static_folder=str(STATIC_DIR), template_folder=str(TEMPLATES))

# -----------------------------------------------------------------------------
# Config de rutas 
# -----------------------------------------------------------------------------
MODEL_PATHS: Dict[str, Path] = {
    "koi": (MODELS_DIR / "koi_rf.pkl"),
    "toi": (MODELS_DIR / "toi_rf.pkl"),
    "k2":  (MODELS_DIR / "k2_rf.pkl"),
    "unified":  (MODELS_DIR / "unified_rf.pkl"),
}

for k, p in list(MODEL_PATHS.items()):
    if not p.exists() and (ALT_MODELS / p.name).exists():
        MODEL_PATHS[k] = ALT_MODELS / p.name

FEATURES_PATHS: Dict[str, Path] = {
    "koi": (STATIC_DIR / "features_koi.json"),
    "toi": (STATIC_DIR / "features_toi.json"),
    "k2":  (STATIC_DIR / "features_k2.json"),
    "unified":  (STATIC_DIR / "features_unified.json"),
}

CSV_PREVIEW_N = 1000

# -----------------------------------------------------------------------------
# Estado
# -----------------------------------------------------------------------------
MODELS: Dict[str, Any] = {}
FEATURES: Dict[str, List[str]] = {}

# -----------------------------------------------------------------------------
# Utilidades
# -----------------------------------------------------------------------------
def log_paths():
    app.logger.info(f"BASE_DIR   = {BASE_DIR}")
    app.logger.info(f"TEMPLATES  = {TEMPLATES}")
    app.logger.info(f"STATIC_DIR = {STATIC_DIR}")
    app.logger.info(f"MODELS_DIR = {MODELS_DIR}")
    for k, p in FEATURES_PATHS.items():
        app.logger.info(f"features[{k}] -> {p} (exists={p.exists()})")
    for k, p in MODEL_PATHS.items():
        app.logger.info(f"model[{k}]    -> {p} (exists={p.exists()})")

def load_features(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"No existe features JSON: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    feats = data if isinstance(data, list) else data.get("features", [])
    if not isinstance(feats, list) or not feats:
        raise ValueError(f"Lista de features vacía o inválida en {path}")
    return [str(x) for x in feats]

def coerce_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def dataframe_from_inputs(model_key: str, inputs: Dict[str, Any]) -> pd.DataFrame:
    cols = FEATURES[model_key]
    row = {}
    for col in cols:
        val = inputs.get(col, "")
        if val is None or str(val).strip() == "":
            row[col] = np.nan
        else:
            try:
                row[col] = float(val)
            except Exception:
                row[col] = np.nan
    return pd.DataFrame([row], columns=cols)

def dataframe_from_csv_bytes(model_key: str, file_bytes: bytes) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    bio = io.BytesIO(file_bytes)
    try:
        df = pd.read_csv(bio)
    except Exception:
        bio.seek(0)
        df = pd.read_csv(bio, sep=";")
    cols = FEATURES[model_key]
    present = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    X = df.reindex(columns=cols)
    for c in cols: X[c] = coerce_numeric_series(X[c])
    info = {
        "rows_in_csv": int(len(df)),
        "rows_used": int(len(X)),
        "features_expected": len(cols),
        "features_present": len(present),
        "features_missing": missing,
    }
    return X, info

# -----------------------------------------------------------------------------
# Carga inicial (modelos + features)
# -----------------------------------------------------------------------------
def warmup():
    log_paths()

    # Features
    for key, path in FEATURES_PATHS.items():
        FEATURES[key] = load_features(path)
        app.logger.info(f"[{key}] {len(FEATURES[key])} features cargadas desde {path}")

    # Modelos
    for key, path in MODEL_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {path}\n"
                                    f"→ Colócalo en {MODELS_DIR} o ajusta MODEL_PATHS.")
        MODELS[key] = load(path)
        app.logger.info(f"[{key}] modelo cargado desde {path}")

try:
    warmup()
except Exception as e:
    print(f"[FATAL] Error en warmup(): {e}", file=sys.stderr)
    raise

# -----------------------------------------------------------------------------
# Rutas
# -----------------------------------------------------------------------------
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "models_loaded": list(MODELS.keys()),
        "features_loaded": {k: len(v) for k, v in FEATURES.items()}
    })

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    model_key = (request.args.get("model") or "").lower()
    if model_key not in MODELS:
        return jsonify({"error": f"Modelo inválido. Usa uno de {list(MODELS.keys())}"}), 400

    data = request.get_json(silent=True) or {}
    inputs = data.get("inputs", {})
    if not isinstance(inputs, dict):
        return jsonify({"error": "Formato inválido: se esperaba {inputs:{...}}"}), 400

    try:
        X = dataframe_from_inputs(model_key, inputs)
        proba = float(MODELS[model_key].predict_proba(X)[0, 1])
        pred  = int(MODELS[model_key].predict(X)[0])
    except Exception as e:
        app.logger.exception("Error en predict()")
        return jsonify({"error": f"Fallo de predicción: {e}"}), 500

    return jsonify({
        "model": model_key,
        "prediction": pred,
        "label": "CONFIRMED" if pred == 1 else "FALSE POSITIVE",
        "probability_confirmed": proba
    })

@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    model_key = (request.args.get("model") or "").lower()
    if model_key not in MODELS:
        return jsonify({"error": f"Modelo inválido. Usa uno de {list(MODELS.keys())}"}), 400

    if "file" not in request.files:
        return jsonify({"error": "Sube un archivo en el campo 'file' (multipart/form-data)"}), 400

    f = request.files["file"]
    file_bytes = f.read()

    try:
        # Ignoramos el 'info' para no regresar el “rollo” de missing features
        X, _ = dataframe_from_csv_bytes(model_key, file_bytes)
        if len(X) == 0:
            return jsonify({"model": model_key, "rows_scored": 0, "results": []}), 200

        probs = MODELS[model_key].predict_proba(X)[:, 1]
        preds = MODELS[model_key].predict(X).astype(int)
        labels = np.where(preds == 1, "CONFIRMED", "FALSE POSITIVE")

        results = [
            {
                "prediction": int(p),
                "label": str(l),
                "probability_confirmed": float(pr)
            }
            for p, l, pr in zip(preds, labels, probs)
        ]

        return jsonify({
            "model": model_key,
            "rows_scored": int(len(X)),
            "results": results
        })
    except Exception as e:
        app.logger.exception("Error en predict_csv()")
        return jsonify({"error": f"Fallo procesando CSV o prediciendo: {e}"}), 500

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
