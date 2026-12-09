# YakuRiti 3K · Pronóstico Microclimático (Cordillera Blanca)

**Hackathon IA PUCP 2026** · Equipo: **[Shurushitech]**  
**Integrantes:** [Angel Gabriel Gordillo Sosa], [Steven Junior Huillca Cusi]  
**Video Pitch:** [https://youtu.be/npsdfKIYpyg?si=uf46Vxj6KRy9R5bU]

---

## ¿Qué hace y para quién es?
**YakuRiti 3K** convierte pronósticos meteorológicos globales de baja resolución (**GFS ~27 km**) en mapas microclimáticos de alta resolución (**3 km**) sobre la **Cordillera Blanca y el Callejón de Huaylas (Áncash)** usando Deep Learning guiado por topografía.

Está diseñado para ayudar a tomar decisiones preventivas en tiempo real a:
* **Agricultores del Callejón de Huaylas y Conchucos:** Alerta temprana de heladas agrícolas por hora exacta (`T <= 0 °C`) para activar riego nocturno o cobertores térmicos.
* **Defensa Civil Municipal (COER Áncash):** Monitoreo de deshielo glaciar (`T > 1.5 °C` sobre 4,500 m) y saturación atmosférica (`RH > 85%`) frente a eventos extremos (El Niño / Niña).
* **Guías de Alta Montaña y Operadores Turísticos:** Evaluación de ráfagas de viento y frío extremo en rutas críticas (Laguna 69, Parón, Pastoruri).

---

## Estructura del Repositorio
```text
├── README.md                      # Documentación principal e instrucciones de ejecución
├── REPORTE_PRODUCTO.md            # Respuestas técnicas y de impacto del producto
├── requirements.txt               # Dependencias del proyecto
├── data/
│   └── static.npz                 # Relieve (DEM) y grillas de coordenadas (de Kaggle)
├── train/
│   └── submission_notebook.ipynb  # Notebook reproducible que entrena el modelo y genera submission.csv
├── models/
│   └── modelo_final_v3.pt         # Pesos entrenados del ensamble ResNet-SE (5 semillas)
└── app/
    ├── app.py                     # Aplicativo web interactivo en Streamlit (YakuRiti 3K)
    └── gfs_forecast.py            # Cliente de descarga y caché de pronósticos GFS (Open-Meteo)
```

---

## Cómo instalar y ejecutar en local (3 pasos)

1. **Clonar el repositorio e instalar dependencias:**
   ```bash
   git clone <https://github.com/Elgabo04/Shurushitech-Hackathon-IA-PUCP-2026.git>
   cd <Shurushitech-Hackathon-IA-PUCP-2026>
   python -m venv .venv
   # En Windows: .venv\Scripts\activate  |  En Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(En caso de que falle la instalación masiva, instalar manualmente con: `pip install numpy pandas matplotlib requests torch streamlit`)*


2. **Verificar archivos requeridos:**
   Asegúrate de contar con `data/static.npz` (descargable desde la pestaña *Data* de la competencia en Kaggle) y `models/modelo_final_v3.pt` (incluido en este repositorio).

3. **Ejecutar el aplicativo web:**
   ```bash
   streamlit run app/app.py
   ```
   Se abrirá automáticamente en tu navegador en `http://localhost:8501`.
