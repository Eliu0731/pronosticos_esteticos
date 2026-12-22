# Pronósticos estéticos · República Dominicana

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eliu0731/pronosticos_esteticos/blob/main/pronosticos_rd.ipynb)

Este cuaderno de Colab hace mapas de **temperatura** y **lluvia** pronosticadas para la República Dominicana, con estilo de póster.

- **Modelos:** NOAA GFS 0,25° o ECMWF IFS 0,25° (datos abiertos), o **los dos lado a lado** en la misma imagen y con la misma escala de colores. El modelo se elige en un panel.
- **Temperatura a 2 m:** puedes elegir de 1 a 3 horas locales. El campo se ajusta al relieve con una malla de 250 m y una tasa de −6,5 °C/km.
- **Lluvia:** acumulado de 24, 48 o 72 h, desde las 8:00 a. m. del día elegido.
- **Salidas:** un PNG listo para publicar y un GeoTIFF en UTM 19N, con valores en °C o mm, que puedes abrir en QGIS.

## Uso
1. Abre el cuaderno con el botón de arriba.
2. Ve a *Entorno de ejecución → Ejecutar todo*.
3. En el panel, elige el modelo, la variable, el día y las horas (o el acumulado), y pulsa **Generar mapa**.

## Fuentes
- [NOAA NOMADS (GFS)](https://nomads.ncep.noaa.gov/)
- [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) (CC BY 4.0)
- [Terrain Tiles en AWS](https://registry.opendata.aws/terrain-tiles/)
- Límites: capa de provincias del IGN-JJHM / ONE (`rd_prov_20230913`), en `provincias.gpkg`
- Tipografías: Playfair Display, Libre Baskerville e IBM Plex Mono (OFL)

Son pronósticos de modelos globales, no observaciones.

Créditos: @elisaury suárez

## Ejemplos

| GFS · temperatura (3 horas) | ECMWF · lluvia 48 h |
|---|---|
| ![](ejemplos/temperatura_gfs.png) | ![](ejemplos/lluvia_ecmwf_48h.png) |
| **ECMWF · temperatura** | **GFS · lluvia 24 h** |
| ![](ejemplos/temperatura_ecmwf.png) | ![](ejemplos/lluvia_gfs_24h.png) |

El archivo `pronosticos_core.py` tiene el mismo código del cuaderno, para usarlo fuera de Colab: `from pronosticos_core import generar`.
