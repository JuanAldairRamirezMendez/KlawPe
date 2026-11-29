from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIG_DIR = ROOT_DIR / "eda" / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)

tr = np.load(DATA_DIR / "train.npz")
te = np.load(DATA_DIR / "test.npz")
st = np.load(DATA_DIR / "static.npz")

X_tr, Y_tr, t_tr = tr["X"], tr["Y"], tr["times"].astype(str)
X_te, t_te = te["X"], te["times"].astype(str)
dem = st["dem"]

dt_tr = pd.to_datetime(pd.Series(t_tr), format="%Y%m%d%H")
dt_te = pd.to_datetime(pd.Series(t_te), format="%Y%m%d%H")

# 1. Orientación espacial (GFS vs WRF vs DEM)
idx_ej = int(np.where(t_tr == "2024050118")[0][0])  # 13:00 hora Perú
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

im0 = axes[0].imshow(X_tr[idx_ej, :, :, 1] - 273.15, cmap="RdYlBu_r")
axes[0].set_title("Input GFS · Temp (°C) [17×13]\n(Fila 0 = Norte)")
plt.colorbar(im0, ax=axes[0], shrink=0.75)

im1 = axes[1].imshow(np.flipud(Y_tr[idx_ej, :, :, 1]) - 273.15, cmap="RdYlBu_r")
axes[1].set_title("Target WRF · Temp (°C) [70×35]\n(Corregido con flipud: Norte arriba)")
plt.colorbar(im1, ax=axes[1], shrink=0.75)

im2 = axes[2].imshow(np.flipud(dem), cmap="terrain")
axes[2].set_title("Relieve DEM (m) [70×35]\n(115 m a 5,782 m)")
plt.colorbar(im2, ax=axes[2], shrink=0.75)

plt.tight_layout()
plt.savefig(FIG_DIR / "01_orientacion_y_relieve.png", dpi=150)
plt.close()

# 2. Gradiente térmico con la elevación (día vs madrugada)
dem_km = dem.ravel() / 1000.0
t_06h = Y_tr[dt_tr.dt.hour == 11, :, :, 1].mean(axis=0).ravel() - 273.15  # 06:00 Perú
t_14h = Y_tr[dt_tr.dt.hour == 19, :, :, 1].mean(axis=0).ravel() - 273.15  # 14:00 Perú

plt.figure(figsize=(8, 4.8))
plt.scatter(dem_km, t_14h, s=6, alpha=0.45, color="#d95f02", label="14:00 Perú (19 UTC)")
plt.scatter(dem_km, t_06h, s=6, alpha=0.45, color="#1b9e77", label="06:00 Perú (11 UTC)")
plt.axhline(0, color="gray", linestyle="--", linewidth=1, label="0 °C")
plt.xlabel("Elevación del terreno (km)")
plt.ylabel("Temperatura media WRF (°C)")
plt.title("Altitud (DEM) vs Temperatura en la Cordillera Blanca")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_gradiente_termico_dem.png", dpi=150)
plt.close()

# 3. Transición estacional por mes (Humedad relativa GFS)
df_all = pd.concat([
    pd.DataFrame({
        "dt": dt_tr,
        "split": "Train",
        "RH_gfs": X_tr[..., 0].mean(axis=(1, 2)),
    }),
    pd.DataFrame({
        "dt": dt_te,
        "split": "Test",
        "RH_gfs": X_te[..., 0].mean(axis=(1, 2)),
    }),
], ignore_index=True)

df_all["mes"] = df_all["dt"].dt.to_period("M").astype(str)
resumen_m = df_all.groupby(["mes", "split"], as_index=False).agg(RH_media=("RH_gfs", "mean"))

plt.figure(figsize=(8.5, 4.5))
colors = ["#2b8cbe" if s == "Train" else "#e34a33" for s in resumen_m["split"]]
plt.bar(resumen_m["mes"], resumen_m["RH_media"], color=colors, alpha=0.85)
plt.ylabel("Humedad relativa media GFS (%)")
plt.ylim(0, 100)
plt.title("Humedad Relativa Media por Mes (Train vs Test)")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_transicion_estacional.png", dpi=150)
plt.close()

print("Listo. Figuras generadas en:", FIG_DIR)