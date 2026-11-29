from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

te = np.load(DATA_DIR / "test.npz")
st = np.load(DATA_DIR / "static.npz")
t_test = te["times"].astype(str)
dem = st["dem"]
wrf_lats, wrf_lons = st["wrf_lats"], st["wrf_lons"]

sub_path = DATA_DIR / "sample_submission.csv"
if sub_path.exists():
    sub = pd.read_csv(sub_path)
    parts = sub["id"].str.split("_", expand=True)
    horas_sub = sorted(parts[0].unique())
    filas = parts[1].astype(int)
    cols = parts[2].astype(int)

    faltantes_en_test = set(horas_sub) - set(t_test)
    print("=== VERIFICACIÓN SAMPLE_SUBMISSION ===")
    print(f"Filas en submission: {len(sub)} | Columnas: {list(sub.columns)}")
    print(f"Horas únicas evaluadas: {len(horas_sub)} (primera: {horas_sub[0]}, última: {horas_sub[-1]})")
    print(f"Horas de submission ausentes en test.npz: {len(faltantes_en_test)}")
    print(f"Rango filas: [{filas.min()}, {filas.max()}] | Rango cols: [{cols.min()}, {cols.max()}]")
else:
    print("No se encontró data/sample_submission.csv en", DATA_DIR)

print("\n=== COORDENADAS WRF Y DEM ===")
print(f"wrf_lats: {wrf_lats[0]:.4f} (fila 0) -> {wrf_lats[-1]:.4f} (fila {len(wrf_lats)-1})")
print(f"wrf_lons: {wrf_lons[0]:.4f} (col 0)  -> {wrf_lons[-1]:.4f} (col {len(wrf_lons)-1})")
print(f"DEM min/max/media: {dem.min():.1f} m / {dem.max():.1f} m / {dem.mean():.1f} m")