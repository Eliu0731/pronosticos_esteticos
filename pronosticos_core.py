# ===================== Núcleo: datos, ajuste al relieve y mapa =====================
import os, io, math, json, datetime as dt, warnings, textwrap
import numpy as np, requests
warnings.filterwarnings('ignore')
import geopandas as gpd
import matplotlib; import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.patheffects as pe
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
import eccodes as ec

CACHE = os.environ.get('PRONO_CACHE', '/content/cache' if os.path.isdir('/content') else './cache')
os.makedirs(CACHE, exist_ok=True)
TZ = -4                      # República Dominicana: UTC-4, sin horario de verano
BBOX = (-72.6, 17.0, -68.0, 20.6)          # lon0, lat0, lon1, lat1 (datos del modelo)
EXT = (150000, 600000, 1925000, 2235000)   # malla fina en UTM 19N
RES = 250                                   # metros
VIEW = (176000, 580000, 1935000, 2225000)   # encuadre del mapa
UT = Transformer.from_crs(4326, 32619, always_xy=True)
TU = Transformer.from_crs(32619, 4326, always_xy=True)
SES = requests.Session(); SES.headers['User-Agent'] = 'pronosticos_esteticos (Colab)'
AUTOR = '@elisaury suárez'                  # créditos del mapa (abajo a la derecha)
NOMBRE_MODELO = {'GFS': 'GFS de NOAA', 'ECMWF': 'IFS del ECMWF'}

# ---------- tipografías ----------
FONTS = {'title': 'playfair-display@5.1.1/files/playfair-display-latin-900-normal',
         'serif': 'libre-baskerville@5.1.1/files/libre-baskerville-latin-400-normal',
         'serif_i': 'libre-baskerville@5.1.1/files/libre-baskerville-latin-400-italic',
         'mono': 'ibm-plex-mono@5.1.1/files/ibm-plex-mono-latin-400-normal'}
def setup_fonts():
    from fontTools.ttLib import TTFont
    paths = {}
    for k, p in FONTS.items():
        out = os.path.join(CACHE, p.split('/')[-1] + '.ttf')
        if not os.path.exists(out):
            try:
                r = SES.get(f'https://cdn.jsdelivr.net/npm/@fontsource/{p}.woff2', timeout=60); r.raise_for_status()
                f = TTFont(io.BytesIO(r.content)); f.flavor = None; f.save(out)
            except Exception as e:                  # sin red: DejaVu, para que el mapa salga igual
                print('Tipografía no disponible, se usa DejaVu:', p.split('/')[0], '-', type(e).__name__)
                paths[k] = fm.findfont('DejaVu Serif:bold' if k == 'title' else 'DejaVu Serif'); continue
        fm.fontManager.addfont(out); paths[k] = out
    return paths

# ---------- límites: tu capa de provincias (IGN, rd_prov_20230913) ----------
# Viene en el repositorio (provincias.gpkg). Si el cuaderno corre sin el repositorio, se baja de GitHub o de tu Drive.
PROVINCIAS = os.environ.get('PRONO_PROVINCIAS', '')
PROV_URL = 'https://raw.githubusercontent.com/Eliu0731/pronosticos_esteticos/main/provincias.gpkg'
PROV_DRIVE_ID = '1Xt9pix76V0L86p2fW6mZY4jW_I1EDHbd'
PROV_CAPA = 'rd_prov_20230913'
def _archivo_provincias():
    for p in (PROVINCIAS, 'provincias.gpkg', os.path.join(os.path.dirname(os.path.abspath(globals().get('__file__', 'x'))), 'provincias.gpkg'),
              os.path.join(CACHE, 'provincias.gpkg')):
        if p and os.path.exists(p): return p
    out = os.path.join(CACHE, 'provincias.gpkg')
    for url, kw in ((PROV_URL, {}), ('https://drive.usercontent.google.com/download', {'params': {'id': PROV_DRIVE_ID, 'export': 'download', 'confirm': 't'}})):
        try:
            r = SES.get(url, timeout=180, **kw); r.raise_for_status()
            if r.content[:15].startswith(b'SQLite format 3'):
                open(out, 'wb').write(r.content); return out
        except Exception: pass
    raise RuntimeError('No pude bajar la capa de provincias. Sube provincias.gpkg a la carpeta del cuaderno.')
def boundaries():
    """(país, provincias, Haití). País y provincias salen de tu capa; Haití no está en ella y se marca con el relieve."""
    prv = gpd.read_file(_archivo_provincias(), layer=PROV_CAPA).to_crs(32619)
    prv['geometry'] = prv.geometry.simplify(60, preserve_topology=True)
    return prv.geometry.union_all(), prv, None

# ---------- relieve (Terrain Tiles de AWS, Terrarium) ----------
def dem():
    out = os.path.join(CACHE, 'dem_250m.npy')
    if os.path.exists(out): return np.load(out)
    x0, x1, y0, y1 = EXT
    lo, la = TU.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    Z = 10
    def tile(lon, lat):
        n = 2**Z; return int((lon+180)/360*n), int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n)
    tx0, ty1 = tile(min(lo)-.05, min(la)-.05); tx1, ty0 = tile(max(lo)+.05, max(la)+.05)
    def get(t):
        x, y = t
        for _ in range(4):
            try:
                r = SES.get(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png', timeout=60)
                if r.ok: return t, np.asarray(Image.open(io.BytesIO(r.content)).convert('RGB'), dtype=np.float32)
            except Exception: pass
        return t, None
    tl = [(x, y) for x in range(tx0, tx1+1) for y in range(ty0, ty1+1)]
    with ThreadPoolExecutor(12) as ex: res = dict(ex.map(get, tl))
    W = (tx1-tx0+1)*256; H = (ty1-ty0+1)*256; E = np.full((H, W), np.nan, np.float32)
    for (x, y), a in res.items():
        if a is not None: E[(y-ty0)*256:(y-ty0+1)*256, (x-tx0)*256:(x-tx0+1)*256] = a[..., 0]*256 + a[..., 1] + a[..., 2]/256 - 32768
    R = 20037508.342789244; px = 2*R/(2**Z*256)
    dst = np.full((int((y1-y0)/RES), int((x1-x0)/RES)), np.nan, np.float32)
    reproject(E, dst, src_transform=from_origin(-R+tx0*256*px, R-ty0*256*px, px, px), src_crs='EPSG:3857',
              dst_transform=from_origin(x0, y1, RES, RES), dst_crs='EPSG:32619', resampling=Resampling.bilinear,
              src_nodata=np.nan, dst_nodata=np.nan)
    np.save(out, dst); return dst

# ---------- lectura GRIB ----------
def read_grib(path):
    msgs = []
    with open(path, 'rb') as f:
        while True:
            h = ec.codes_grib_new_from_file(f)
            if h is None: break
            g = lambda k: ec.codes_get(h, k)
            Ni, Nj = g('Ni'), g('Nj')
            la0, la1 = g('latitudeOfFirstGridPointInDegrees'), g('latitudeOfLastGridPointInDegrees')
            lo0, lo1 = g('longitudeOfFirstGridPointInDegrees'), g('longitudeOfLastGridPointInDegrees')
            v = ec.codes_get_values(h).reshape(Nj, Ni)
            lats = np.linspace(la0, la1, Nj); lons = np.linspace(lo0, lo1 if lo1 > lo0 else lo1+360, Ni)
            lons = np.where(lons > 180, lons-360, lons)
            msgs.append(dict(param=g('shortName'), start=int(g('startStep')), end=int(g('endStep')), lats=lats, lons=lons, v=v))
            ec.codes_release(h)
    return msgs

def crop(m):
    la, lo, v = m['lats'], m['lons'], m['v']
    order = np.argsort(lo); lo = lo[order]; v = v[:, order]
    if la[0] > la[-1]: la = la[::-1]; v = v[::-1]
    i = (la >= BBOX[1]-.5) & (la <= BBOX[3]+.5); j = (lo >= BBOX[0]-.5) & (lo <= BBOX[2]+.5)
    return la[i], lo[j], v[np.ix_(i, j)]

# ---------- corridas y descargas ----------
def _floor6(t): return t.replace(minute=0, second=0, microsecond=0, hour=t.hour - t.hour % 6)

def gfs_available(run, step):
    u = (f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/gfs.{run:%Y%m%d}/{run:%H}/atmos/"
         f"gfs.t{run:%H}z.pgrb2.0p25.f{step:03d}.idx")
    try: return SES.head(u, timeout=30).ok
    except Exception: return False
def ecmwf_available(run, step):
    u = f"https://data.ecmwf.int/forecasts/{run:%Y%m%d}/{run:%H}z/ifs/0p25/oper/{run:%Y%m%d%H}0000-{step}h-oper-fc.index"
    try: return SES.head(u, timeout=30).ok
    except Exception: return False

def pick_run(model, valid_times):
    """Corrida más reciente que ya publicó todos los pasos necesarios."""
    now = dt.datetime.utcnow()
    run = _floor6(now)
    for _ in range(16):
        steps = [int((v - run).total_seconds()//3600) for v in valid_times]
        if min(steps) >= 0:
            ok = (gfs_available if model == 'GFS' else ecmwf_available)(run, max(steps))
            if ok and (model == 'GFS' or run.hour in (0, 12) or max(steps) <= 90): return run, steps
        run -= dt.timedelta(hours=6)
    raise RuntimeError('No encontré una corrida publicada que cubra esas fechas. Prueba con un día más cercano.')

def fetch_gfs(run, step, var):
    out = os.path.join(CACHE, f'gfs_{run:%Y%m%d%H}_f{step:03d}_{var}.grb2')
    if not os.path.exists(out):
        q = {'TMP': 'var_TMP=on&var_HGT=on&lev_2_m_above_ground=on&lev_surface=on', 'APCP': 'var_APCP=on&lev_surface=on'}[var]
        u = (f"https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25_1hr.pl?dir=%2Fgfs.{run:%Y%m%d}%2F{run:%H}%2Fatmos"
             f"&file=gfs.t{run:%H}z.pgrb2.0p25.f{step:03d}&{q}&subregion=&toplat={BBOX[3]}&leftlon={BBOX[0]%360}"
             f"&rightlon={BBOX[2]%360}&bottomlat={BBOX[1]}")
        r = SES.get(u, timeout=120); r.raise_for_status()
        if not r.content.startswith(b'GRIB'): raise RuntimeError('NOMADS no devolvió GRIB: ' + r.text[:200])
        open(out, 'wb').write(r.content)
    return read_grib(out)

def fetch_ecmwf(run, steps, params):
    from ecmwf.opendata import Client
    out = os.path.join(CACHE, f"ecmwf_{run:%Y%m%d%H}_{'-'.join(map(str, steps))}_{'-'.join(params)}.grb2")
    if not os.path.exists(out):
        last = None
        for src in ('ecmwf', 'aws', 'azure'):
            try:
                Client(source=src, model='ifs', resol='0p25').retrieve(date=run.strftime('%Y%m%d'), time=run.hour, type='fc',
                                                                     step=steps, param=params, levtype='sfc', target=out)
                break
            except Exception as e: last = e
        else: raise last
    return read_grib(out)

# ---------- campos ajustados a la malla fina ----------
_GRID = {}
def fine_grid():
    if not _GRID:
        H = int((EXT[3]-EXT[2])/RES); W = int((EXT[1]-EXT[0])/RES)
        xs = EXT[0] + (np.arange(W)+.5)*RES; ys = EXT[3] - (np.arange(H)+.5)*RES
        X, Y = np.meshgrid(xs, ys); lon, lat = TU.transform(X, Y)
        _GRID.update(xs=xs, ys=ys, lon=lon, lat=lat, shape=(H, W))
    return _GRID
def to_fine(la, lo, v):
    G = fine_grid()
    f = RegularGridInterpolator((la, lo), v, bounds_error=False, fill_value=None)
    return f(np.c_[G['lat'].ravel(), G['lon'].ravel()]).reshape(G['shape'])

LAPSE = 0.0065   # °C por metro
def temperature_fields(model, valid_times, Z):
    run, steps = pick_run(model, valid_times)
    zc = np.where(np.isnan(Z), 0, np.clip(Z, 0, None)); out = []
    if model == 'GFS':
        for s in steps:
            ms = fetch_gfs(run, s, 'TMP')
            t = [m for m in ms if m['param'] == '2t'][0]; o = [m for m in ms if m['param'] == 'orog'][0]
            la, lo, tv = crop(t); _, _, ov = crop(o)
            out.append(to_fine(la, lo, tv-273.15) - LAPSE*(zc - to_fine(la, lo, ov)))
    else:
        ms = fetch_ecmwf(run, steps, ['2t']); zz = fetch_ecmwf(run, [0], ['z'])[0]
        la, lo, ov = crop(zz); og = to_fine(la, lo, ov/9.80665)
        for s in steps:
            t = [m for m in ms if m['param'] == '2t' and m['end'] == s][0]
            la, lo, tv = crop(t); out.append(to_fine(la, lo, tv-273.15) - LAPSE*(zc - og))
    return run, steps, [o.astype('float32') for o in out]

def precip_field(model, t0, t1):
    run, (s0, s1) = pick_run(model, [t0, t1])
    def total(s):
        if s == 0: return None
        if model == 'GFS':
            ms = [m for m in fetch_gfs(run, s, 'APCP') if m['start'] == 0]; m = ms[0]; k = 1.0          # kg/m² = mm
        else:
            ms = [m for m in fetch_ecmwf(run, [s], ['tp']) if m['param'] == 'tp']; m = ms[0]; k = 1000.0  # m -> mm
        la, lo, v = crop(m); return la, lo, v*k
    a = total(s1); b = total(s0)
    v = a[2] - (b[2] if b is not None else 0)
    return run, (s0, s1), np.clip(to_fine(a[0], a[1], np.clip(v, 0, None)), 0, None).astype('float32')

# ---------- estilo ----------
BGC='#F5F1E8'; INK='#1B1A17'; GRAY='#7A7466'; RED='#B8362A'; LINE='#D5CFC0'; SEA='#E2E8EA'
T_LEV = np.arange(4, 38, 2)
T_CM = ListedColormap(plt.get_cmap('RdYlBu_r')(np.linspace(0.02, 0.98, len(T_LEV)-1)))
P_LEV = np.array([0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150])
P_CM = ListedColormap(['#D9EFD3','#AEDDB0','#78C59B','#43A88E','#2B8C8F','#2F6FA3','#3F51A6','#5B3A9E',
                       '#7F2C93','#A02383','#C51B6E','#E0315A'])
CITIES = [('Santo Domingo',18.4861,-69.9312),('Santiago',19.4517,-70.6970),('La Vega',19.2221,-70.5292),
          ('Constanza',18.9087,-70.7449),('Jarabacoa',19.1167,-70.6333),('Puerto Plata',19.7934,-70.6884),
          ('San Juan',18.8058,-71.2297),('Barahona',18.2085,-71.1008),('Montecristi',19.8478,-71.6460),
          ('Samaná',19.2058,-69.3364),('San Pedro de Macorís',18.4539,-69.3086),('Higüey',18.6150,-68.7076),
          ('Punta Cana',18.5820,-68.4050)]
LABEL_OFF = {'Santo Domingo':(0,-9000,'center'),'Santiago':(0,8500,'center'),'Constanza':(-6500,0,'right'),
             'Jarabacoa':(6500,0,'left'),'Puerto Plata':(0,8500,'center'),'San Juan':(0,-8500,'center'),
             'Barahona':(6500,0,'left'),'Punta Cana':(0,-8500,'center'),'Montecristi':(0,8500,'center'),
             'Samaná':(0,8500,'center'),'San Pedro de Macorís':(0,-8500,'center'),'La Vega':(6500,0,'left'),'Higüey':(0,8500,'center')}
DIAS = ['lunes','martes','miércoles','jueves','viernes','sábado','domingo']
MESES = ['enero','febrero','marzo','abril','mayo','junio','julio','agosto','septiembre','octubre','noviembre','diciembre']
def fecha_larga(d): return f"{DIAS[d.weekday()]} {d.day} de {MESES[d.month-1]}"
def hora_local(h):
    h = h % 24; suf = 'a. m.' if h < 12 else 'p. m.'; hh = h % 12 or 12
    return f'{hh}:00 {suf}'

def save_tif(arr, path, desc):
    H, W = arr.shape
    with rasterio.open(path, 'w', driver='GTiff', height=H, width=W, count=1, dtype='float32', crs='EPSG:32619',
                       transform=from_origin(EXT[0], EXT[3], RES, RES), compress='deflate', nodata=-9999) as o:
        o.write(arr.astype('float32'), 1); o.set_band_description(1, desc)

def render(kind, fields, titles, run, model, day, fonts, Z, B, out_png, extra='', comparar=False):
    """run y model pueden ser listas (uno por mapa) cuando se comparan modelos lado a lado."""
    runs = run if isinstance(run, (list, tuple)) else [run]*len(fields)
    models = model if isinstance(model, (list, tuple)) else [model]*len(fields)
    unicos = list(dict.fromkeys(models))
    DO, PRV, HT = B; H, W = Z.shape; tf = from_origin(EXT[0], EXT[3], RES, RES)
    rz = lambda g: rasterize([(g, 1)], out_shape=(H, W), transform=tf, fill=0, dtype='uint8').astype(bool)
    mDO = rz(DO)
    if HT is not None: mHT = rz(HT)
    else:                                   # Haití: tierra (relieve > 0) al oeste del borde de tu capa, fila por fila
        tierra = np.nan_to_num(Z, nan=0) > 0.5; mHT = np.zeros_like(mDO)
        xs_ = EXT[0] + (np.arange(W)+.5)*RES
        for i in range(H):
            cols = np.where(mDO[i])[0]
            lim = cols.min() - 2 if cols.size else int((250000 - EXT[0])/RES)
            mHT[i, :max(lim, 0)] = tierra[i, :max(lim, 0)]
        mHT &= ~mDO
    d = gaussian_filter(np.where(np.isnan(Z), 0, Z), 0.8)
    gy, gx = np.gradient(d*2.2, RES); az, alt = np.radians(315), np.radians(40)
    sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = np.sin(alt)*np.cos(sl) + np.cos(alt)*np.sin(sl)*np.cos(az-asp)
    lo_, hi_ = np.percentile(hs[mDO], [1, 99.5]); hs = np.clip((hs-lo_)/(hi_-lo_), 0, 1)
    sea = np.array([int(SEA[i:i+2], 16)/255 for i in (1, 3, 5)])
    if kind == 'T': LEV, CM = T_LEV, T_CM
    else: LEV, CM = P_LEV, P_CM
    NORM = BoundaryNorm(LEV, CM.N)
    def rgb(F):
        if kind == 'T': c = CM(NORM(np.clip(F, LEV[0]+.01, LEV[-1]-.01)))[..., :3]
        else:
            c = CM(NORM(np.clip(F, LEV[0], LEV[-1]-.01)))[..., :3]
            c = np.where((F < LEV[0])[..., None], np.array([0.94, 0.93, 0.89]), c)
        img = np.where(mDO[..., None], c*(0.70+0.30*hs)[..., None], 0)
        img = np.where(mHT[..., None], np.array([0.88, 0.86, 0.82])*(0.80+0.20*hs)[..., None], img)
        return np.where((~mDO & ~mHT)[..., None], sea, img)
    G = fine_grid()
    def val(F, la, lo):
        x, y = UT.transform(lo, la); i = int((EXT[3]-y)/RES); j = int((x-EXT[0])/RES)
        w = F[max(i-1, 0):i+2, max(j-1, 0):j+2]; m = mDO[max(i-1, 0):i+2, max(j-1, 0):j+2]
        return float(np.nanmean(w[m])) if m.any() else float(F[i, j])
    vals = [[val(F, la, lo) for _, la, lo in CITIES] for F in fields]
    n = len(fields); Wc = 2400; DPI = 200; gap = 40; MY = 300
    if n == 1:
        PW = 1450; PH = PW*(VIEW[3]-VIEW[2])/(VIEW[1]-VIEW[0]); Hh = int(MY + PH + 230)
        LX, CY, CBW, TX, TY, NW = 1620, MY + 20, 680, 1620, MY + 330, 44
    else:
        PW = (2200 - gap*(n-1))/n; PH = PW*(VIEW[3]-VIEW[2])/(VIEW[1]-VIEW[0]); Hh = int(MY + PH + 690)
        LX, CY, CBW, TX, TY, NW = 100, MY + PH + 70, 1060, 1260, MY + PH + 70, 66
    pt = lambda px: px*72/DPI
    fig = plt.figure(figsize=(Wc/DPI, Hh/DPI), dpi=DPI); fig.patch.set_facecolor(BGC)
    bx = lambda x, y, w, h: [x/Wc, 1-(y+h)/Hh, w/Wc, h/Hh]
    def T_(x, y, s, **k): fig.text(x/Wc, 1-y/Hh, s, **k)
    SER, MONO = 'Libre Baskerville', 'IBM Plex Mono'
    title = (f'Temperatura pronosticada para el {fecha_larga(day)}' if kind == 'T'
             else f'Lluvia pronosticada desde el {fecha_larga(day)}')
    T_(100, 64, f"PRONÓSTICO {' Y '.join(unicos)}  ·  REPÚBLICA DOMINICANA", color=RED, fontfamily=MONO, fontsize=pt(24), va='center')
    T_(100, 140, title, color=INK, fontproperties=fm.FontProperties(fname=fonts['title'], size=pt(70 if n > 1 else 72)), va='center')
    def _corrida(m, r):
        rl = r + dt.timedelta(hours=TZ); return f'{NOMBRE_MODELO[m]} (corrida del {rl:%d/%m} a las {hora_local(rl.hour)})'
    if len(unicos) == 1:
        rl = runs[0] + dt.timedelta(hours=TZ)
        src = 'GFS de NOAA (celdas de unos 27 km)' if unicos[0] == 'GFS' else 'IFS del ECMWF (celdas de unos 25 km)'
        modtxt = f'Modelo {src}, corrida del {fecha_larga(rl)} a las {hora_local(rl.hour)}'
    else:
        vistos = list(dict.fromkeys(zip(models, runs)))
        partes = [_corrida(m, r) for m, r in vistos]
        modtxt = 'Modelos ' + ', '.join(partes[:-1]) + (' e ' if partes[-1].startswith('I') else ' y ') + partes[-1]
    if kind == 'T':
        sub = (f'Temperatura del aire a 2 metros (hora local). {modtxt}, '
               + ('ajustada al relieve (6,5 °C por km).' if len(unicos) > 1 else
                  'ajustado al relieve a razón de 6,5 °C por kilómetro de altura.'))
    else:
        sub = f'Lluvia acumulada en milímetros, {extra}. {modtxt}' + ('' if modtxt.endswith('.') else '.')

    for i, l in enumerate(textwrap.wrap(sub, 128)): T_(100, 212+i*38, l, color=GRAY, fontfamily=SER, fontsize=pt(24), va='center')
    for k, (F, tit) in enumerate(zip(fields, titles)):
        px = 100 + k*(PW+gap)
        ax = fig.add_axes(bx(px, MY, PW, PH)); ax.set_facecolor(SEA)
        ax.imshow(rgb(F), extent=(EXT[0], EXT[1], EXT[2], EXT[3]), origin='upper', interpolation='bilinear', zorder=0)
        Fm = np.where(mDO, gaussian_filter(F, 1.2), np.nan)
        lv = LEV if kind == 'T' else [1, 5, 10, 20, 40, 75]
        ax.contour(G['xs'], G['ys'], Fm, levels=lv, colors='#2B2A27', linewidths=0.35, alpha=0.5, zorder=2)
        PRV.boundary.plot(ax=ax, color='white', linewidth=0.4, alpha=0.45, zorder=3)
        gpd.GeoSeries([DO], crs=32619).boundary.plot(ax=ax, color='#4F493D', linewidth=0.8, zorder=4)
        ax.text(192000, 2128000, 'HAITÍ', color='#8F8979', fontfamily=MONO, fontsize=pt(18 if n < 3 else 14), ha='center', va='center', zorder=5)
        fs = 19 if n < 3 else 15; sc = 1 if n < 3 else 1.4
        for (nm, la, lo), v in zip(CITIES, vals[k]):
            x, y = UT.transform(lo, la); dx, dy, ha = LABEL_OFF[nm]
            if n >= 3 and nm == 'Montecristi': dx, dy, ha = 0, -6500, 'center'  # evita chocar con la hora del panel
            ax.plot([x], [y], 'o', ms=pt(7), mfc=INK, mec='white', mew=pt(1.4), zorder=6)
            s = f'{v:.0f}°' if kind == 'T' else (f'{v:.0f}' if v >= 1 else '0')
            ax.text(x+dx*sc, y+dy*sc, s, color=INK, fontfamily=MONO, fontsize=pt(fs), ha=ha, va='center', zorder=7,
                    path_effects=[pe.withStroke(linewidth=pt(5), foreground='white')])
        ax.set_xlim(VIEW[0], VIEW[1]); ax.set_ylim(VIEW[2], VIEW[3]); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values(): s_.set_visible(False)
        ax.set_xlabel(''); ax.set_ylabel('')
        T_(px+18, MY+28, tit.upper(), color=INK, fontfamily=MONO, fontsize=pt(22 if n < 3 else 17), va='center',
           path_effects=[pe.withStroke(linewidth=pt(5), foreground=SEA)])
    km = 50; wpx = km*1000*PW/(VIEW[1]-VIEW[0]); sx = 100+PW-60-wpx; sy = MY+PH-40
    T_(sx+wpx/2, sy-24, f'{km} km', color=INK, fontfamily=MONO, fontsize=pt(19), va='center', ha='center')
    fig.add_artist(plt.Line2D([sx/Wc, (sx+wpx)/Wc], [1-sy/Hh]*2, color=INK, lw=2))
    T_(LX, CY, 'TEMPERATURA A 2 M (°C)' if kind == 'T' else 'LLUVIA ACUMULADA (MM)', color=GRAY, fontfamily=MONO, fontsize=pt(21), va='center')
    cw = CBW/(len(LEV)-1)
    for i in range(len(LEV)-1):
        fig.add_artist(plt.Rectangle(((LX+i*cw)/Wc, 1-(CY+58)/Hh), cw/Wc, 28/Hh, color=CM(i), transform=fig.transFigure))
    for i, v in enumerate(LEV):
        if kind == 'T' and i % 2: continue
        T_(LX+i*cw, CY+88, f'{v:g}'.replace('.', ','), color=INK, fontfamily=MONO, fontsize=pt(17 if kind == 'P' else 19), va='center', ha='center')
    note = ('Líneas finas: isotermas cada 2 °C. Los números del mapa son la temperatura en cada ciudad a esa hora.' if kind == 'T'
            else 'Líneas finas: 1, 5, 10, 20, 40 y 75 mm. Gris claro: menos de 0,5 mm. Los números son milímetros en cada ciudad.')
    for i, l in enumerate(textwrap.wrap(note, NW)): T_(LX, CY+134+i*32, l, color=GRAY, fontfamily=SER, style='italic', fontsize=pt(19), va='center')
    T_(TX, TY, 'CIUDAD', color=GRAY, fontfamily=MONO, fontsize=pt(20), va='center')
    heads = (unicos if comparar else [t.split(' · ')[0] for t in titles] if kind == 'T' else ['MM'])
    for c, hd in enumerate(heads): T_(TX+430+c*150, TY, hd.upper(), color=GRAY, fontfamily=MONO, fontsize=pt(17), va='center', ha='right')
    order = np.argsort([-v for v in vals[-1]])
    for r, i in enumerate(order):
        y = TY + 44 + r*34
        T_(TX, y, CITIES[i][0], color=INK, fontfamily=SER, fontsize=pt(20), va='center')
        for c in range(len(fields)):
            v = vals[c][i]; s = f'{v:.0f}°' if kind == 'T' else f'{v:.0f}'
            T_(TX+430+c*150, y, s, color=INK, fontfamily=MONO, fontsize=pt(20), va='center', ha='right')
    FY = Hh - 120
    fig.add_artist(plt.Line2D([100/Wc, 2300/Wc], [1-FY/Hh]*2, color=LINE, lw=1.6))
    nom = {'GFS': 'NOAA GFS 0,25°', 'ECMWF': 'ECMWF IFS 0,25° (datos abiertos)'}
    data = ' · '.join(f'{nom[m]}, corrida {r:%d/%m/%Y %H} UTC' for m, r in dict.fromkeys(zip(models, runs)))
    T_(100, FY+38, f'DATOS  {data} · Relieve: Terrain Tiles (AWS) · Límites: IGN-JJHM / ONE',
       color=GRAY, fontfamily=MONO, fontsize=pt(17), va='center')
    if AUTOR:
        T_(2300, FY+38, AUTOR, color=INK, fontfamily=MONO, fontsize=pt(20), va='center', ha='right')
    foot = ('Ajuste al relieve: la temperatura del modelo se corrige con la altura real del terreno (malla de 250 m). Es un pronóstico, no una observación. UTM 19N.'
            if kind == 'T' else 'La lluvia del modelo se interpola a una malla de 250 m, sin corrección por relieve. Es un pronóstico, no una observación. UTM 19N.')
    T_(100, FY+80, foot, color=GRAY, fontfamily=SER, style='italic', fontsize=pt(18.5), va='center')
    fig.savefig(out_png, dpi=DPI, facecolor=BGC); plt.close(fig)
    return [(CITIES[i][0], *[round(vals[c][i], 1) for c in range(len(fields))]) for i in order]

# ---------- función principal ----------
def generar(modelo='GFS', variable='Temperatura', dia=None, horas=(5, 14), dias_lluvia=1, carpeta='salidas'):
    """modelo: 'GFS', 'ECMWF' o 'Ambos' (dos mapas lado a lado, uno por modelo y con la misma escala).
    Con 'Ambos' y temperatura sale una imagen por hora elegida."""
    os.makedirs(carpeta, exist_ok=True)
    fonts = setup_fonts(); B = boundaries(); Z = dem()
    today_local = (dt.datetime.utcnow() + dt.timedelta(hours=TZ)).date()
    dia = dia or today_local + dt.timedelta(days=1)
    ambos = str(modelo).lower() in ('ambos', 'los dos', 'gfs y ecmwf', 'gfs+ecmwf')
    modelos = ['GFS', 'ECMWF'] if ambos else [modelo]
    tag = f"{'gfs_ecmwf' if ambos else modelo.lower()}_{dia:%Y%m%d}"
    pngs, tifs, tablas, corridas = [], [], [], {}
    if variable == 'Temperatura':
        horas = sorted(horas)[:3]
        valid = [dt.datetime(dia.year, dia.month, dia.day, h) - dt.timedelta(hours=TZ) for h in horas]
        res = {m: temperature_fields(m, valid, Z) for m in modelos}          # m -> (corrida, pasos, campos)
        for m, (run, steps, F) in res.items():
            corridas[m] = run
            for h, f_, s in zip(horas, F, steps):
                p = os.path.join(carpeta, f'temperatura_{m.lower()}_{dia:%Y%m%d}_{h:02d}h.tif'); tifs.append(p)
                save_tif(f_, p, f'Temperatura 2 m (°C), {m} corrida {run:%Y-%m-%d %H} UTC, paso +{s} h, ajuste 6.5 °C/km')
        if ambos:
            for k, h in enumerate(horas):
                png = os.path.join(carpeta, f'temperatura_{tag}_{h:02d}h.png')
                tablas.append(render('T', [res[m][2][k] for m in modelos],
                                     [f'{NOMBRE_MODELO[m]} · {hora_local(h)}' for m in modelos],
                                     [res[m][0] for m in modelos], modelos, dia, fonts, Z, B, png, comparar=True))
                pngs.append(png)
        else:
            run, steps, F = res[modelo]
            png = os.path.join(carpeta, f'temperatura_{tag}.png')
            tablas.append(render('T', F, [f'{hora_local(h)}' for h in horas], run, modelo, dia, fonts, Z, B, png))
            pngs.append(png)
    else:
        t0 = dt.datetime(dia.year, dia.month, dia.day, 8) - dt.timedelta(hours=TZ)
        t1 = t0 + dt.timedelta(days=int(dias_lluvia))
        fin = (t1 + dt.timedelta(hours=TZ))
        extra = f'de las 8:00 a. m. del {fecha_larga(dia)} a las 8:00 a. m. del {fecha_larga(fin)}'
        res = {}
        for m in modelos:
            run, (s0, s1), P = precip_field(m, t0, t1); res[m] = (run, P); corridas[m] = run
            p = os.path.join(carpeta, f'lluvia_{m.lower()}_{dia:%Y%m%d}_{int(dias_lluvia)*24}h.tif'); tifs.append(p)
            save_tif(P, p, f'Lluvia acumulada (mm), {m} corrida {run:%Y-%m-%d %H} UTC, pasos +{s0} a +{s1} h')
        png = os.path.join(carpeta, f'lluvia_{tag}_{int(dias_lluvia)*24}h.png')
        if ambos:
            tablas.append(render('P', [res[m][1] for m in modelos],
                                 [f'{NOMBRE_MODELO[m]} · {int(dias_lluvia)*24} horas' for m in modelos],
                                 [res[m][0] for m in modelos], modelos, dia, fonts, Z, B, png, extra=extra, comparar=True))
        else:
            tablas.append(render('P', [res[modelo][1]], [f'{int(dias_lluvia)*24} horas'], res[modelo][0], modelo,
                                 dia, fonts, Z, B, png, extra=extra))
        pngs.append(png)
    return dict(png=pngs[0], pngs=pngs, tifs=tifs, tabla=tablas[0], tablas=tablas,
                corrida=corridas[modelos[0]], corridas=corridas)
