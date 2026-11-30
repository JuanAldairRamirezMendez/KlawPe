# Análisis, Limpieza e Interpretación de Datos — Hackathon IA PUCP 2026
**Dominio:** Downscaling climático en la Cordillera Blanca (GFS ~27 km → WRF 3 km)  
**Responsable de datos:** Análisis de calidad, interpretación física, evaluación de utilidad y documentación para el equipo.

---

## 1. Resumen Ejecutivo (Qué necesita saber el equipo antes de empezar)

* **Limpieza numérica:** Los archivos `train.npz`, `test.npz` y `static.npz` tienen **0 valores `NaN` o `Inf`**. No hay celdas rotas ni faltantes dentro de las matrices; los valores extremos observados responden a fenómenos físicos reales de alta montaña.
* **Qué significan los "huecos":** No son celdas vacías dentro de una fila, sino **marcas temporales omitidas** en `times` (interrupciones de horas o días en la serie). Nunca asumas que dos filas consecutivas del array están separadas por 1 hora sin revisar `times`.
* **Orientación espacial distinta entre fuentes:**
  * `X` (GFS): fila `0` = **Norte**.
  * `Y` (WRF) y `dem`: fila `0` = **Sur**.
  * Al graficar o alinear matrices con el Norte arriba, usa `np.flipud(...)` en `Y` y `dem` (o respeta las coordenadas de `static.npz`).
* **Utilidad de las variables:**
  * La temperatura (`T`) tiene una relación muy fuerte y consistente con la altitud (`dem`, pendiente cercana a `-4.0` a `-4.3 °C/km`), y GFS conserva bien su ritmo horario aunque con sesgo por resolución/altura.
  * Los vientos (`U`, `V`) a 3 km muestran baja correlación temporal directa frente a una celda gruesa cercana de GFS, porque en los Andes pesan mucho los efectos locales de relieve, quebradas y brisas valle-montaña.
* **Cambio estacional y validación:** `train` (feb–jun) atraviesa una transición desde condiciones más húmedas hacia una humedad menor en junio, mientras `test` (jul–ago) corresponde a época más seca. Se recomienda validar con el **corte temporal `>= 2024061600`** (últimas dos semanas de junio) y nunca con un split aleatorio.

---

## 2. Estructura del Dataset y Convenciones

* **`train.npz`:**
  * `X`: `(2935, 17, 13, 4)` (`float32`) — Pronóstico GFS (~27 km), del `2024-02-18 00:00` al `2024-06-30 23:00` (UTC).
  * `Y`: `(2935, 70, 35, 4)` (`float32`) — Salida física WRF (3 km), alineada en tiempo con `X`.
  * `times`: `(2935,)` — Marcas de tiempo `YYYYMMDDHH` en **UTC** (Hora local Perú = `UTC - 5`).
* **`test.npz`:**
  * `X`: `(792, 17, 13, 4)` (`float32`) — Pronóstico GFS, del `2024-07-02 00:00` al `2024-08-04 23:00` (UTC).
  * `times`: `(792,)` — Marcas de tiempo `YYYYMMDDHH` en **UTC**.
* **`static.npz`:**
  * `dem`: `(70, 35)` (`float32`) — Elevación en metros (`~115 m` a `~5,782 m`).
  * Coordenadas de ambas grillas (`gfs_lats`, `gfs_lons`, `wrf_lats`, `wrf_lons`) y nombres de variables (`vars`).

### Orden de las 4 variables en el último eje (`0` a `3`)
1. **`RH`:** Humedad relativa (`%`).
2. **`T`:** Temperatura (`Kelvin`; para pasar a °C: `K - 273.15`).
3. **`U`:** Componente zonal del viento (`m/s`, oeste–este).
4. **`V`:** Componente meridional del viento (`m/s`, sur–norte).

---

## 3. Evaluación de Calidad: ¿Está Limpio el Dataset?

**Veredicto:** **Sí está limpio a nivel de valores y celdas, pero requiere cuidado en su estructura temporal y de escala.**

* **Integridad de celdas:** `0` `NaN` y `0` `Inf` en `X_train`, `Y_train`, `X_test` y `dem`.
* **Rangos físicos y extremos:**
  * En `Y_train`, `RH` va de `0.00%` a `100.00%` (`0` celdas fuera de `[0, 100]`), con mediana de `76.69%`.
  * En `Y_train`, `T` va de `-14.01 °C` (`259.14 K`) a `29.27 °C` (`302.42 K`). Las celdas bajo `0 °C` se concentran en zonas de alta elevación (promedio ~`4,445 m`), lo cual es físicamente coherente con nevados y cumbres andinas.
  * La velocidad del viento en `Y_train` tiene mediana de `2.80 m/s`, percentil 99 de `9.80 m/s` y máximos cercanos a `26.9 m/s`, que pueden darse en pasos o zonas de relieve abrupto.
* **Criterio sobre extremos:** No se deben eliminar ni recortar valores extremos a ciegas solo por ser altos o bajos; primero hay que verificar si tienen sentido físico o si algún cambio afecta realmente la validación.

---

## 4. Huecos Temporales y Riesgos en las Ventanas `[t-2, t-1, t]`

En las auditorías se detectaron interrupciones en la serie horaria:
* **`train`:** `13` saltos mayores a 1 hora (`281` horas omitidas en total), destacando cortes de **121 horas** (`2024-03-20 22:00` → `2024-03-26 00:00`) y **96 horas** (`2024-04-23 23:00` → `2024-04-28 00:00`), además de saltos de 24 h y pocas horas.
* **`test`:** `1` salto de **24 horas** (`2024-07-30 23:00` → `2024-08-01 00:00`).

### Cómo puede afectar esto al equipo
* **Ventanas `[t-2, t-1, t]` mal armadas:** Si se construyen por índice (`i-2`, `i-1`, `i`) en lugar de buscar por marca de tiempo real (`t - 2h`, `t - 1h`), se unirán horas que no son consecutivas.
* **Tendencias o diferencias falsas:** Calcular `T[t] - T[t-1]` o cambios horarios sin revisar la diferencia de tiempo entre registros mezcla saltos de días con cambios de 1 hora.
* **Repetición en saltos largos:** Cuando falta una hora previa y se repite la hora válida más cercana, en cortes largos las horas de la ventana pueden quedar muy repetidas.

### Postura crítica sobre "limpiar" o "completar" huecos
* **No conviene inventar/interpolar `Y_train`:** Rellenar huecos de 4 o 5 días en el target `WRF` crea datos artificiales que no representan el comportamiento físico real y pueden distorsionar el entrenamiento o la validación.
* **Tampoco conviene rellenar `X` con datos inventados sin probarlo:** Cualquier alternativa solo debería evaluarse con evidencia en la validación cronológica (`>= 2024061600`), manteniendo como base segura la búsqueda por marca de tiempo y el fallback a la hora válida más cercana disponible.

---

## 5. Interpretación Física y Guías de Uso para el Equipo

* **Temperatura y relieve:** La temperatura baja marcadamente con la altitud (alrededor de `-4.33 °C/km` en la madrugada/noche y cerca de `-3.97 °C/km` en la tarde, según hora local Perú). Incorporar la elevación (`dem`) y variables cíclicas de hora es clave.
* **Sesgo entre GFS y WRF:** Una celda de GFS (~27 km) integra un área amplia y puede tener diferencias marcadas respecto a un píxel de WRF (3 km) según la topografía local (por ejemplo, en un punto central de valle/ladera a ~3,081 m se observó un sesgo medio positivo de `WRF - GFS` en temperatura de `+15.11 °C` frente a una celda GFS cercana, con correlación temporal alta de `0.883`).
* **Viento (`U`, `V`):** Su relación puntual con GFS grueso es más débil (`r ≈ 0.14` en `U` y `r ≈ 0.30` en `V` en el punto de prueba), lo que indica que el relieve local y su geometría son determinantes para capturar flujos locales.
* **Línea base de referencia:** Una interpolación bilineal directa de GFS a la grilla `70×35` en validación (`16–30 jun`) arroja errores de referencia de `RMSE ≈ 15.44` en `RH`, `3.76` en `T`, `2.55` en `U` y `2.66` en `V`; el modelo debe superar con claridad esta referencia y la climatología.

---

## 6. Figuras de Apoyo Generadas en `eda/figuras/`

* `01_orientacion_y_relieve.png`: Comparación visual de GFS, WRF (orientado con Norte arriba) y el relieve (`dem`).
* `02_gradiente_termico_dem.png`: Relación entre altitud (`km`) y temperatura promedio en dos momentos del día (mañana y tarde, hora Perú).
* `03_transicion_estacional.png`: Evolución mensual de la humedad relativa promedio entre `train` y `test`.

## 7. Alineación con `sample_submission.csv` y el Producto (`app/`)

* **Horas evaluadas en `test`:** Aunque `test.npz` contiene `792` horas, el formato de entrega (`sample_submission.csv`) evalúa `264` marcas horarias (cada 3 horas: `00, 03, ..., 21 UTC`) sobre los `2,450` píxeles de la grilla `70 × 35` (`646,800` filas).
* **Formato de `id` y grilla destino:** Cada `id` sigue el patrón `YYYYMMDDHH_fila_columna` con `fila 0 = Sur` y `columna 0 = Oeste` en la grilla WRF (`70 × 35`). No mezclar estos índices con la grilla GFS (`17 × 13`).
* **Unidades para el usuario final en `app/`:** Convertir `T` de Kelvin a `°C` (`T - 273.15`) al mostrar temperaturas y aclarar si se reportan componentes `U`/`V` o magnitud/dirección del viento derivadas de ellas.
* **Respeto al dominio real:** Cualquier punto, ruta, cuenca o localidad mostrada en la interfaz debe ubicarse dentro de las coordenadas (`wrf_lats`, `wrf_lons`) y elevaciones (`dem`) del dominio de 3 km.