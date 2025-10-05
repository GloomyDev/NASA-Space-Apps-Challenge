import pandas as pd
import numpy as np

# ------------------------------------------------------------
# CONFIGURACIÓN
# ------------------------------------------------------------
# Ajusta las rutas según tus archivos
PATH_KOI = "cumulative_2025.10.03_19.21.25.csv"
PATH_TOI = "TOI_2025.10.03_19.21.22.csv"
PATH_K2 = "k2pandc_2025.10.03_19.21.18.csv"

# ------------------------------------------------------------
# FUNCIONES AUXILIARES
# ------------------------------------------------------------

def read_exoplanet_csv(path):
    """Lee CSV del NASA Exoplanet Archive (ignora líneas de comentarios)."""
    return pd.read_csv(path, comment="#")

def add_label_koi(df):
    """Crea la etiqueta binaria (1 = planeta confirmado, 0 = falso positivo)."""
    df["label"] = df["koi_disposition"].map({"CONFIRMED": 1, "FALSE POSITIVE": 0})
    return df

def add_label_toi(df):
    """Crea la etiqueta binaria para TESS (1 = CP/KP, 0 = FP/FA)."""
    df["label"] = df["tfopwg_disp"].map({"CP": 1, "KP": 1, "FP": 0, "FA": 0})
    return df

def add_label_k2(df):
    """Etiqueta binaria K2 usando 'disposition': 1=CONFIRMED, 0=FALSE POSITIVE; otros -> NaN."""
    df = df.copy()
    # Algunos K2 usan 'CONFIRMED', 'CANDIDATE', 'FALSE POSITIVE'
    df["label"] = df["disposition"].map({"CONFIRMED": 1, "FALSE POSITIVE": 0})
    return df
# ------------------------------------------------------------
# UNIFICACIÓN MÍNIMA: VARIABLES EQUIVALENTES
# ------------------------------------------------------------

# Diccionario de columnas equivalentes
COL_MAP = {
    "period_days":          {"koi": "koi_period",  "toi": "pl_orbper", "k2": "pl_orbper"},
    "planet_radius_rearth": {"koi": "koi_prad",    "toi": "pl_rade",   "k2": "pl_rade"},
    "insolation_flux":      {"koi": "koi_insol",   "toi": "pl_insol",  "k2": "pl_insol"},
    "eq_temperature_K":     {"koi": "koi_teq",     "toi": "pl_eqt",    "k2": "pl_eqt"},
    "transit_duration_h":   {"koi": "koi_duration", "toi": "pl_trandurh", "k2": None},
    "transit_depth_ppm":    {"koi": "koi_depth",    "toi": "pl_trandep",  "k2": None},
    "stellar_teff_K":       {"koi": "koi_steff",   "toi": "st_teff",   "k2": "st_teff"},
    "stellar_radius_rsun":  {"koi": "koi_srad",    "toi": "st_rad",    "k2": "st_rad"},
    "stellar_logg_cgs":     {"koi": "koi_slogg",   "toi": "st_logg",   "k2": "st_logg"},
    "ra_deg":               {"koi": "ra",          "toi": "ra",        "k2": "ra"},
    "dec_deg":              {"koi": "dec",         "toi": "dec",       "k2": "dec"},
}

def build_minimal_dataset(df, tag):
    """Construye el dataset unificado para KOI o TOI."""
    subset = {}
    for unified_name, mapping in COL_MAP.items():
        src_col = mapping.get(tag)
        subset[unified_name] = df[src_col] if src_col in df.columns else np.nan
    subset["label"] = df["label"]
    subset["source"] = tag
    return pd.DataFrame(subset)

# ------------------------------------------------------------
# EJECUCIÓN
# ------------------------------------------------------------

# 1️⃣ Cargar
koi_raw = read_exoplanet_csv(PATH_KOI)
toi_raw = read_exoplanet_csv(PATH_TOI)
k2_raw  = read_exoplanet_csv(PATH_K2)

# 2️⃣ Agregar etiquetas
koi = add_label_koi(koi_raw)
toi = add_label_toi(toi_raw)
k2  = add_label_k2(k2_raw)

# 3️⃣ Construir datasets unificados
koi_uni = build_minimal_dataset(koi, "koi")
toi_uni = build_minimal_dataset(toi, "toi")
k2_uni  = build_minimal_dataset(k2,  "k2")

# 4️⃣ Concatenar (unión de filas)
merged_minimal = pd.concat([koi_uni, toi_uni, k2_uni], ignore_index=True)

# 5️⃣ Eliminar filas sin etiqueta
merged_minimal = merged_minimal.dropna(subset=["label"])

# ------------------------------------------------------------
# SALIDA
# ------------------------------------------------------------

print("Dataset unificado mínimo creado")
print(f"   Total de filas: {len(merged_minimal)}")
print(f"   Columnas: {list(merged_minimal.columns)}")

# 6️⃣ (Opcional) guardar
merged_minimal.to_csv("merged_koi_toi_minimal.csv", index=False)
