import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from gfs_forecast import get_gfs_forecast

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
STATIC_PATH = ROOT_DIR / "data" / "static.npz"
MODEL_PATH = ROOT_DIR / "models" / "modelo_final_v3.pt"

LOCALIDADES = {
    "Huaraz (Capital / Valle · 3,052 m)": (-9.53, -77.53, "Agricultura y Gestión Urbana"),
    "Carhuaz (Valle Agrícola · 2,638 m)": (-9.28, -77.64, "Cultivos de papa, maíz y frutales"),
    "Yungay (Zona Agrícola y Riesgo Glaciar · 2,458 m)": (-9.14, -77.74, "Agricultura y subcuenca Ranrahirca"),
    "Caraz (Callejón de Huaylas Norte · 2,256 m)": (-9.05, -77.81, "Agroexportación y floricultura"),
    "Chavín de Huántar (Conchucos · 3,180 m)": (-9.59, -77.18, "Agricultura altoandina y patrimonio"),
    "Laguna Parón / Caraz Alta (4,185 m)": (-9.00, -77.68, "Monitoreo glaciar y trekking"),
    "Laguna 69 / Quebrada Demanda (4,600 m)": (-9.01, -77.61, "Alta montaña y deshielo glaciar"),
    "Nevado Pastoruri (Zona Glaciar · 5,000 m)": (-9.92, -77.19, "Turismo de alta montaña y glaciares"),
}


# --- Clases del Modelo ---
class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, c // r),
            nn.GELU(), nn.Linear(c // r, c), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)[..., None, None]


class ResBlock(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation), nn.GELU(),
            nn.Dropout2d(0.1), nn.Conv2d(c, c, 3, padding=1), SEBlock(c)
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class ResNetSEDownscaler(nn.Module):
    def __init__(self, w=128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(22, w, 3, padding=1), nn.GELU(),
            ResBlock(w, dilation=1), ResBlock(w, dilation=2)
        )
        self.static = nn.Parameter(torch.zeros(1, 16, 70, 35))
        self.dec = nn.Sequential(
            nn.Conv2d(w + 22, w, 3, padding=1), nn.GELU(),
            ResBlock(w, dilation=1), ResBlock(w, dilation=2),
            ResBlock(w, dilation=4), ResBlock(w, dilation=1),
            nn.Conv2d(w, 4, 1)
        )

    def forward(self, x, h, grid, static_feats):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 20, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, grid.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, static_feats.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


# --- Funciones de Datos ---
def make_windows_5(X, times):
    ts = pd.to_datetime(times, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), 5) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate([6, 3, 2, 1, 0]):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out, times


@st.cache_resource
def cargar_modelo_y_estaticos():
    static = dict(np.load(STATIC_PATH))
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

    glat, glon = static["gfs_lats"], static["gfs_lons"]
    wlat, wlon = static["wrf_lats"], static["wrf_lons"]
    LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    grid = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)

    dem = static["dem"].astype(np.float32)
    dem_norm = (dem - dem.mean()) / dem.std()
    dy, dx = np.gradient(dem_norm)
    dy = (dy - dy.mean()) / (dy.std() + 1e-6)
    dx = (dx - dx.mean()) / (dx.std() + 1e-6)
    lap = np.gradient(dx, axis=1) + np.gradient(dy, axis=0)
    lap = (lap - lap.mean()) / (lap.std() + 1e-6)
    yy = np.linspace(-1, 1, 70)[:, None].repeat(35, axis=1)
    xx = np.linspace(-1, 1, 35)[None, :].repeat(70, axis=0)
    static_feats = torch.tensor(np.stack([dem_norm, dx, dy, lap, xx, yy], 0)[None], dtype=torch.float32)

    models = []
    for state in ckpt["model_states"]:
        m = ResNetSEDownscaler(w=128)
        m.load_state_dict(state)
        m.eval()
        models.append(m)

    return models, ckpt, static, grid, static_feats


def predecir_wrf(X, times, models, ckpt, grid, static_feats):
    Xw, tw = make_windows_5(X, times)
    x_norm = torch.tensor((Xw - ckpt["mu_x"]) / ckpt["sd_x"], dtype=torch.float32)
    hours = np.array([int(str(k)[-2:]) for k in tw])
    h_t = torch.tensor(hours, dtype=torch.long)
    clim = torch.tensor(ckpt["clim_all"], dtype=torch.float32)
    asd = torch.tensor(ckpt["anom_sd"], dtype=torch.float32)

    preds = []
    with torch.no_grad():
        for m in models:
            out = clim[h_t] + m(x_norm, h_t.float(), grid, static_feats) * asd
            preds.append(out.numpy())
    Y = np.mean(preds, axis=0)
    Y[..., 0] = np.clip(Y[..., 0], 0, 100)
    return Y, tw


def utc_a_lima(t_str):
    dt = datetime.strptime(str(t_str), "%Y%m%d%H") - timedelta(hours=5)
    return dt.strftime("%d/%m %H:00")


# ---------------------------------------------------------------------------
# INTERFAZ WEB STREAMLIT Y DISPOSICIÓN
# ---------------------------------------------------------------------------
st.set_page_config(page_title="YakuRiti 3K", layout="wide")

# CSS Personalizado para limpiar y dar estructura visual (sin iconos)
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }

    /* Tarjetas de métricas con fondo sutil y borde */
    [data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 15px;
    }

    /* Estilo de pestañas */
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] { padding: 10px 20px; }

    /* Alertas con borde lateral */
    .stAlert { border-radius: 8px; border-left: 4px solid; }
    </style>
""", unsafe_allow_html=True)

st.title("YakuRiti 3K")
st.markdown("##### Pronóstico Microclimático de Alta Resolución para la Cordillera Blanca")
st.markdown(
    "Sistema de **downscaling atmosférico con IA (27 km → 3 km)** para alerta temprana de heladas agrícolas, "
    "deshielo glaciar y vientos extremos en la **Cordillera Blanca (Áncash)**."
)

if not STATIC_PATH.exists() or not MODEL_PATH.exists():
    st.error(f"Faltan archivos. Verifica que existan:\n- `{STATIC_PATH}`\n- `{MODEL_PATH}`")
    st.stop()

models, ckpt, static, grid, static_feats = cargar_modelo_y_estaticos()

with st.sidebar:
    st.header("Parámetros de Monitoreo")
    perfil = st.selectbox(
        "Perfil operativo:",
        ["Agricultura (Alerta de Heladas)", "Defensa Civil / Glaciares (Eventos Extremos)", "Montañismo y Turismo"]
    )
    localidad_sel = st.selectbox("Localidad o punto crítico:", list(LOCALIDADES.keys()))
    horas_pron = st.slider(
        "Horizonte de pronóstico (horas futuras):",
        min_value=24, max_value=72, value=48, step=12,
        help="Define cuántas horas hacia adelante se evalúan las alertas y series de tiempo."
    )
    forzar_descarga = st.checkbox("Actualizar pronóstico desde Open-Meteo", value=False)
    st.caption("Caché local activo (2 h) para optimizar el consumo de la API gratuita de Open-Meteo.")

cache_file = str(APP_DIR / "gfs_cache.npz")
if forzar_descarga and os.path.exists(cache_file):
    os.remove(cache_file)

with st.spinner("Procesando pronóstico GFS con modelo ResNet-SE (3 km)..."):
    X_gfs, times_utc = get_gfs_forecast(forecast_hours=72, past_hours=6, cache_path=cache_file, cache_max_age_h=2.0)
    Y_pred, times_utc = predecir_wrf(X_gfs, times_utc, models, ckpt, grid, static_feats)

X_fut = X_gfs[6: 6 + horas_pron]
Y_fut = Y_pred[6: 6 + horas_pron]
times_fut = times_utc[6: 6 + horas_pron]
horas_lima = [utc_a_lima(t) for t in times_fut]

T_c = Y_fut[..., 1] - 273.15
RH = Y_fut[..., 0]
V_mag = np.sqrt(Y_fut[..., 2] ** 2 + Y_fut[..., 3] ** 2)
dem = static["dem"]

lat_loc, lon_loc, desc_loc = LOCALIDADES[localidad_sel]
i_loc = int(np.argmin(np.abs(static["wrf_lats"] - lat_loc)))
j_loc = int(np.argmin(np.abs(static["wrf_lons"] - lon_loc)))

t_serie = T_c[:, i_loc, j_loc]
rh_serie = RH[:, i_loc, j_loc]
v_serie = V_mag[:, i_loc, j_loc]

# --- DIAGNÓSTICO Y ALERTAS EN UN BLOQUE ORDENADO ---
with st.container():
    st.subheader(f"Diagnóstico Local: {localidad_sel.split('(')[0].strip()}")
    st.caption(
        f"**Sector:** {desc_loc} &nbsp;|&nbsp; **Elevación:** {dem[i_loc, j_loc]:.0f} m s.n.m. &nbsp;|&nbsp; "
        f"**Ventana evaluada:** próximas {horas_pron} horas ({horas_lima[0]} al {horas_lima[-1]})"
    )

    # Columnas para las métricas
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(label="Temperatura Mínima", value=f"{t_serie.min():.1f} °C",
              delta=f"Ocurre: {horas_lima[int(np.argmin(t_serie))]}")
    c2.metric(label="Temperatura Máxima", value=f"{t_serie.max():.1f} °C",
              delta=f"Ocurre: {horas_lima[int(np.argmax(t_serie))]}")
    c3.metric(label="Humedad Máxima", value=f"{rh_serie.max():.0f} %", delta=f"Promedio: {rh_serie.mean():.0f} %")
    c4.metric(label="Ráfaga Máxima", value=f"{v_serie.max():.1f} m/s", delta=f"{v_serie.max() * 3.6:.0f} km/h")

    st.write("")  # Pequeño espacio

    # Alertas
    if "Agricultura" in perfil:
        if t_serie.min() <= 0.0:
            st.error(
                f"**ALERTA ROJA DE HELADA (Horizonte {horas_pron}h):** Mínima prevista de **{t_serie.min():.1f} °C** el **{horas_lima[int(np.argmin(t_serie))]}**. Activar riego por aspersión nocturno o cobertura térmica.")
        elif t_serie.min() <= 3.0:
            st.warning(
                f"**ALERTA AMARILLA POR FRIAJE (Horizonte {horas_pron}h):** Mínima de **{t_serie.min():.1f} °C**. Riesgo de helada blanca en fondos de valle.")
        else:
            st.success(
                f"**SIN RIESGO DE HELADA (Horizonte {horas_pron}h):** Temperaturas seguras para cultivos durante las próximas {horas_pron} horas.")
    elif "Defensa Civil" in perfil:
        zona_glaciar = dem > 4500
        t_max_glaciar = float(T_c[:, zona_glaciar].max())
        if t_max_glaciar > 1.5 and rh_serie.max() > 85:
            st.error(
                f"**ALERTA DE DESHIELO Y SATURACIÓN (Horizonte {horas_pron}h):** Temperatura positiva en glaciares ({t_max_glaciar:.1f} °C) con humedad de {rh_serie.max():.0f}%. Vigilar caudal de quebradas y lagunas.")
        else:
            st.success(
                f"**CUENCA ALTA ESTABLE (Horizonte {horas_pron}h):** Temp. máxima sobre 4,500 m: {t_max_glaciar:.1f} °C.")
    else:
        if v_serie.max() > 8.0 or t_serie.min() < -2.0:
            st.warning(
                f"**PRECAUCIÓN EN RUTA (Horizonte {horas_pron}h):** Ráfagas de *{v_serie.max() * 3.6:.0f} km/h y mínima de {t_serie.min():.1f} °C. Requiere equipo térmico de alta montaña.")
        else:
            st.success(
                f"**VENTANA CLIMÁTICA FAVORABLE (Horizonte {horas_pron}h):** Condiciones aptas para trekking y turismo.")

st.divider()

# --- VISUALIZACIÓN EN PESTAÑAS ---
tab1, tab2 = st.tabs(["Mapa Comparativo (GFS vs IA)", "Series de Tiempo"])

with tab1:
    st.markdown("### Comparación Espacial: GFS (27 km) vs. YakuRiti IA (3 km)")
    col_slider, _ = st.columns([1, 2])
    with col_slider:
        hora_idx = st.slider("Hora a visualizar en el mapa:", 0, len(horas_lima) - 1, 0, format="Hora +%d")
    st.caption(f"Instante visualizado: **{horas_lima[hora_idx]}** (Hora de Perú)")

    # Mapa más grande y con fondo oscuro
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)
    fig.patch.set_facecolor('#0e1117')

    vmin, vmax = float(T_c[hora_idx].min()), float(T_c[hora_idx].max())

    axes[0].imshow(X_fut[hora_idx, 4:14, 4:9, 1] - 273.15, cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[0].set_title("Pronóstico Global GFS (~27 km)\nCada celda mide ~27×27 km", fontsize=12, color="white")
    axes[0].set_xlabel("Oeste → Este", fontsize=10, color="gray")
    axes[0].set_ylabel("Sur → Norte", fontsize=10, color="gray")
    axes[0].set_xticks([]);
    axes[0].set_yticks([])

    im = axes[1].imshow(T_c[hora_idx], origin="lower", cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[1].contour(dem, levels=[2500, 3500, 4500], colors="white", linewidths=0.5, alpha=0.5)
    nombre_corto = localidad_sel.split("(")[0].strip()
    axes[1].plot(j_loc, i_loc, "o", markersize=8, markerfacecolor="white", markeredgecolor="black", label=nombre_corto)
    axes[1].set_title("YakuRiti IA ResNet-SE (3 km)\nCada celda mide 3×3 km", fontsize=12, color="white")
    axes[1].set_xlabel("Oeste → Este (curvas: 2.5k–4.5k m)", fontsize=10, color="gray")
    axes[1].legend(loc="lower right", fontsize=10, facecolor="#1e1e1e", labelcolor="white", edgecolor="gray")
    axes[1].set_xticks([]);
    axes[1].set_yticks([])

    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Temperatura a 2 m (°C)", fontsize=11, color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color="white")

    st.pyplot(fig)

    st.info(
        "A la izquierda, el modelo GFS global promedia valles cálidos y nevados en un solo píxel. A la derecha, YakuRiti 3K desagrega la temperatura usando el relieve real para revelar microclimas.")

with tab2:
    st.markdown(f"### Evolución Horaria en {localidad_sel.split('(')[0].strip()} ({horas_pron}h)")

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("**Temperatura y Viento**")
        st.caption(
            "Evolución horaria de temperatura (°C) y velocidad del viento (m/s) para detectar horas críticas de helada o ráfagas."
        )
        df_chart = pd.DataFrame({
            "Hora (Perú)": horas_lima,
            "Temperatura (°C)": t_serie,
            "Viento (m/s)": v_serie,
        }).set_index("Hora (Perú)")
        st.line_chart(df_chart, color=["#ff4b4b", "#4da6ff"])

    with col_chart2:
        st.markdown("**Humedad Relativa**")
        st.caption(
            "Evolución de humedad relativa (%): valores >85% en zonas altas indican saturación y posible precipitación/neblina; "
            "valores <40% junto a baja temperatura indican riesgo de helada negra."
        )
        df_rh = pd.DataFrame({
            "Hora (Perú)": horas_lima,
            "Humedad Relativa (%)": rh_serie
        }).set_index("Hora (Perú)")
        st.area_chart(df_rh, color="#00cc96")