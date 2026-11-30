from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

# =========================================================
# 0. CARGA DE DATOS OFICIALES
# =========================================================
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

tr = np.load(DATA_DIR / "train.npz")
te = np.load(DATA_DIR / "test.npz")
st = np.load(DATA_DIR / "static.npz")

X_train, Y_train, t_train = tr["X"], tr["Y"], tr["times"]
X_test, t_test = te["X"], te["times"]
dem = st["dem"]
wrf_lats, wrf_lons = st["wrf_lats"], st["wrf_lons"]
gfs_lats, gfs_lons = st["gfs_lats"], st["gfs_lons"]
vars_ = [v.decode() if isinstance(v, bytes) else str(v) for v in st["vars"]]


# =========================================================
# 1. AUSENCIA DE REGISTROS (HUECOS) VS VALORES FALTANTES
# =========================================================
def auditar_faltantes(arr, nombre, nombres_vars=None):
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    print(f"[{nombre}] shape={arr.shape} dtype={arr.dtype} | NaN={n_nan} | Inf={n_inf}")
    if nombres_vars and arr.ndim >= 1 and arr.shape[-1] == len(nombres_vars):
        for i, v in enumerate(nombres_vars):
            sub = arr[..., i]
            print(
                f"   - {v}: NaN={int(np.isnan(sub).sum())}, Inf={int(np.isinf(sub).sum())}, "
                f"min={np.nanmin(sub):.3f}, max={np.nanmax(sub):.3f}"
            )


def analizar_tiempo(times_arr, nombre):
    dt = pd.to_datetime(pd.Series(times_arr.astype(str)), format="%Y%m%d%H")
    diff_h = dt.diff().dt.total_seconds().div(3600)
    saltos = pd.DataFrame({
        "anterior_utc": dt.shift(1),
        "actual_utc": dt,
        "horas_faltantes": diff_h - 1,
    })[diff_h > 1]

    print(f"\n=== 1A. MARCAS TEMPORALES Y HUECOS EN {nombre.upper()} ===")
    print(f"Inicio UTC: {dt.min()} | Fin UTC: {dt.max()} | Registros: {len(dt)}")
    print(f"Saltos > 1h: {len(saltos)} | Total horas omitidas: {int(saltos['horas_faltantes'].sum())}")
    if not saltos.empty:
        print(saltos.sort_values("horas_faltantes", ascending=False).head(8).to_string(index=False))
    return dt


print("=== 1B. VALORES FALTANTES O NO FINITOS EN ARRAYS ===")
auditar_faltantes(X_train, "X_train", vars_)
auditar_faltantes(Y_train, "Y_train", vars_)
auditar_faltantes(X_test, "X_test", vars_)
auditar_faltantes(dem, "DEM")

dt_train = analizar_tiempo(t_train, "train")
dt_test = analizar_tiempo(t_test, "test")

val_mask = dt_train >= "2024-06-16 00:00:00"
print(f"\nSplit temporal (>= 2024-06-16): Train={np.sum(~val_mask)} h | Val={np.sum(val_mask)} h")


# =========================================================
# 2. RANGOS FÍSICOS, EXTREMOS Y CONSISTENCIA
# =========================================================
print("\n=== 2. RANGOS FÍSICOS, PERCENTILES EXTREMOS Y CONSISTENCIA ===")
rh_y = Y_train[..., 0]
t_y_c = Y_train[..., 1] - 273.15
u_y = Y_train[..., 2]
v_y = Y_train[..., 3]
spd_y = np.sqrt(u_y**2 + v_y**2)

print(f"WRF RH fuera de [0, 100]%: {int(((rh_y < 0) | (rh_y > 100)).sum())} celdas")
print(f"WRF RH min/max: {rh_y.min():.2f}% / {rh_y.max():.2f}%")
print(f"WRF T (°C) min/max: {t_y_c.min():.2f}°C / {t_y_c.max():.2f}°C")
print(
    f"WRF Velocidad viento (m/s): p50={np.median(spd_y):.2f}, "
    f"p99={np.percentile(spd_y, 99):.2f}, max={spd_y.max():.2f}"
)

for idx, v in enumerate(vars_):
    p001, p01, p50, p99, p999 = np.percentile(Y_train[..., idx], [0.1, 1, 50, 99, 99.9])
    print(
        f"  Y[{v:2s}] percentiles -> p0.1={p001:.2f} | p1={p01:.2f} | "
        f"p50={p50:.2f} | p99={p99:.2f} | p99.9={p999:.2f}"
    )

# Consistencia básica: en celdas muy frías (< 0 °C) vs zonas bajas cálidas
bajo_cero_mask = t_y_c < 0.0
print(
    f"Celdas con T < 0°C en Y_train: {int(bajo_cero_mask.sum()):,} | "
    f"Elevación media en esas celdas: {dem[np.any(bajo_cero_mask, axis=0)].mean() if np.any(bajo_cero_mask) else np.nan:.0f} m"
)


# =========================================================
# 3. FÍSICA DEL RELIEVE (DEM) Y SESGO GFS VS WRF
# =========================================================
print("\n=== 3A. GRADIENTE TÉRMICO (DEM vs T WRF) POR HORA PERÚ ===")
horas_utc = dt_train.dt.hour.values
dem_1d = dem.ravel()
dem_km = dem_1d / 1000.0

for h_utc in [11, 15, 19, 23, 3]:  # 06:00, 10:00, 14:00, 18:00, 22:00 hora Perú
    h_peru = (h_utc - 5) % 24
    mask_h = horas_utc == h_utc
    t_media_h = Y_train[mask_h, :, :, 1].mean(axis=0).ravel()
    pendiente, _ = np.polyfit(dem_km, t_media_h, 1)
    corr = np.corrcoef(dem_km, t_media_h)[0, 1]
    t_valle = t_media_h[dem_1d < 1000].mean() - 273.15 if np.any(dem_1d < 1000) else np.nan
    t_nevado = t_media_h[dem_1d > 4800].mean() - 273.15 if np.any(dem_1d > 4800) else np.nan
    print(
        f"Hora Perú {h_peru:02d}:00 ({h_utc:02d} UTC) -> "
        f"Pendiente: {pendiente:+.2f} °C/km (r={corr:.3f}) | "
        f"Valle(<1km): {t_valle:.1f}°C | Nevado(>4.8km): {t_nevado:.1f}°C"
    )

print("\n=== 3B. SESGO ENTRE GFS (GRUESO) Y WRF (FINO) EN PUNTO CENTRAL ===")
lat_c, lon_c = wrf_lats[35], wrf_lons[17]
gfs_i = int(np.argmin(np.abs(gfs_lats - lat_c)))
gfs_j = int(np.argmin(np.abs(gfs_lons - lon_c)))
print(
    f"WRF [35,17] ({lat_c:.2f}, {lon_c:.2f}, DEM={dem[35,17]:.0f}m) <-> "
    f"GFS [{gfs_i},{gfs_j}] ({gfs_lats[gfs_i]:.2f}, {gfs_lons[gfs_j]:.2f})"
)
for idx, var in enumerate(vars_):
    gfs_s = X_train[:, gfs_i, gfs_j, idx]
    wrf_s = Y_train[:, 35, 17, idx]
    sesgo = np.mean(wrf_s - gfs_s)
    rmse = np.sqrt(np.mean((wrf_s - gfs_s) ** 2))
    corr_t = np.corrcoef(gfs_s, wrf_s)[0, 1]
    print(f"  {var:2s}: Sesgo(WRF-GFS)={sesgo:+.2f} | RMSE={rmse:.2f} | Corr={corr_t:.3f}")


# =========================================================
# 4. PERIODOS TEMPORALES Y CONTINUIDAD DE VENTANAS [t-2, t-1, t]
# =========================================================
print("\n=== 4A. COMPORTAMIENTO MENSUAL Y VENTANAS [t-2, t-1, t] ===")
diff_tr = dt_train.diff().dt.total_seconds().div(3600)
ventana_3h_ok = np.zeros(len(dt_train), dtype=bool)
ventana_3h_ok[2:] = (diff_tr.iloc[2:].values == 1.0) & (diff_tr.iloc[1:-1].values == 1.0)

df_mes = pd.DataFrame({
    "mes": dt_train.dt.to_period("M").astype(str),
    "salto_gt_1h": (diff_tr > 1).astype(int),
    "ventana_3h_ok": ventana_3h_ok.astype(int),
    "rh_gfs": X_train[..., 0].mean(axis=(1, 2)),
    "t_c_gfs": X_train[..., 1].mean(axis=(1, 2)) - 273.15,
})
print(
    df_mes.groupby("mes")
    .agg(
        horas=("mes", "count"),
        saltos=("salto_gt_1h", "sum"),
        ventanas_3h_continuas=("ventana_3h_ok", "sum"),
        rh_gfs_prom=("rh_gfs", "mean"),
        t_c_gfs_prom=("t_c_gfs", "mean"),
    )
    .to_string()
)

print("\n=== 4B. SHIFT ESTACIONAL: X_train (FEB-JUN) vs X_test (JUL-AGO) ===")
for idx, var in enumerate(vars_):
    print(
        f"  {var:2s}: X_train={X_train[..., idx].mean():.2f} (±{X_train[..., idx].std():.2f}) | "
        f"X_test={X_test[..., idx].mean():.2f} (±{X_test[..., idx].std():.2f})"
    )


# =========================================================
# 5. BASELINE DE INTERPOLACIÓN BILINEAL EN VALIDACIÓN Y STARTER
# =========================================================
print("\n=== 5A. RMSE Y MAE DE INTERPOLACIÓN BILINEAL EN VAL (>= 2024-06-16) ===")
val_idx = np.where(val_mask.values)[0]
gfs_lats_asc = gfs_lats[::-1]
grid_lat, grid_lon = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
pts = np.stack([grid_lat.ravel(), grid_lon.ravel()], axis=-1)

X_val_interp = np.zeros((len(val_idx), 70, 35, 4), dtype=np.float32)
for k, idx in enumerate(val_idx):
    for v in range(4):
        campo_asc = X_train[idx, ::-1, :, v]
        interp = RegularGridInterpolator(
            (gfs_lats_asc, gfs_lons), campo_asc, bounds_error=False, fill_value=None
        )
        X_val_interp[k, :, :, v] = interp(pts).reshape(70, 35)

Y_val = Y_train[val_idx]
for v, name in enumerate(vars_):
    rmse = np.sqrt(np.mean((Y_val[..., v] - X_val_interp[..., v]) ** 2))
    mae = np.mean(np.abs(Y_val[..., v] - X_val_interp[..., v]))
    print(f"  {name:2s}: RMSE={rmse:.3f} | MAE={mae:.3f}")

nb_path = ROOT_DIR / "train" / "starter_notebook.ipynb"
if nb_path.exists():
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    print(f"\n=== 5B. CELDAS DE CÓDIGO EN STARTER NOTEBOOK ({len(nb['cells'])} celdas) ===")
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            lineas = [ln.strip() for ln in "".join(cell["source"]).splitlines() if ln.strip()]
            print(f"  Celda {i:02d}: {' | '.join(lineas[:2])[:110]}")