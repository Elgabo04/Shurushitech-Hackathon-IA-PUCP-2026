# Reporte del producto · YakuRiti 3K

**Integrantes:** [Angel Gabriel Gordillo Sosa], [Steven Junior Huillca Cusi]
**Producto:** Se ejecuta en local (ver instrucciones en `README.md`)
**Video pitch:** [https://youtu.be/npsdfKIYpyg?si=uf46Vxj6KRy9R5bU]

---

## 1. ¿Qué modelo o arquitectura usaron?

Implementamos **ResNetSEDownscaler**, una red neuronal profunda de superresolución atmosférica guiada por física topográfica, entrenada mediante un **ensamble de 5 semillas** sobre anomalías horarias respecto a la climatología.

Como entradas utilizamos una ventana temporal de 5 pasos del pronóstico global GFS (`t-6, t-3, t-2, t-1, t` para `RH, T, U, V`), codificación cíclica de la hora del día (`sin/cos`), interpolación bilineal a la grilla WRF de 3 km (`70×35`) y **6 variables estáticas topográficas** derivadas del modelo de elevación (`DEM` normalizado, gradientes de pendiente `dx, dy`, curvatura laplaciana para distinguir fondos de valle de cumbres, y coordenadas espaciales normalizadas). Se entrenó con pérdida **MSE ponderada** alineada con la métrica de la competencia (dividiendo por el RMSE de la climatología por variable) y validación estrictamente temporal usando las **últimas dos semanas de junio de 2024** (`t >= 2024061600`).

| | |
|---|---|
| Arquitectura | Ensamble (5 modelos) ResNet-2D con Convoluciones Dilatadas (`d=1,2,4`) + Atención de Canales (Squeeze-and-Excitation) |
| Parámetros / tamaño de los pesos | ~2.8M parámetros totales (5 modelos) / ~11.2 MB (`models/modelo_final_v3.pt`) |
| Score en el leaderboard público | **0.44616** |
| Score en tu validación local | **0.3654** (RH: 9.274%, T: 0.950 K, U: 1.644 m/s, V: 1.553 m/s) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~0.35 segundos en CPU (Intel Core i5/i7) / ~0.08 segundos en GPU T4 |

## 2. ¿Para quién es y qué problema le resuelve?

Nuestro producto está diseñado para **tres usuarios críticos en Áncash (Callejón de Huaylas y Zona de Conchucos)**:
1. **Pequeños y medianos agricultores** (papa, maíz, flores y frutales en Carhuaz, Yungay, Caraz y Huaraz).
2. **Oficinas de Gestión del Riesgo de Desastres (COER Áncash / Municipalidades)** frente a anomalías climáticas como El Niño / Niña.
3. **Guías de alta montaña y operadores turísticos** (Laguna 69, Laguna Parón, Nevado Pastoruri).

Hoy estos usuarios dependen de pronósticos globales gratuitos (GFS de ~27 km) donde una sola celda mezcla el fondo cálido del valle (2,500 m) con cumbres nevadas (>5,500 m), ocultando las heladas nocturnas o el calentamiento glaciar. Con **YakuRiti 3K**, reciben alertas localizadas por distrito y altitud real con hasta 72 horas de anticipación para activar riego antiheladas, proteger cultivos o emitir alertas preventivas en subcuencas glaciares.

## 3. ¿Cuál es la propuesta de valor del producto?

**YakuRiti 3K democratiza pronósticos meteorológicos de precisión física (3 km) de forma gratuita y en menos de 1 segundo**, reduciendo pérdidas de cosechas por heladas nocturnas y mejorando la prevención ante eventos climáticos extremos sin depender de supercomputadoras costosas (como correr WRF tradicional, que toma horas).

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de aplicaciones climáticas convencionales (como AccuWeather o el pronóstico GFS crudo) que interpolan temperaturas sin entender la topografía andina, nuestro sistema **incorpora explícitamente pendientes, curvatura de valles y elevación a 3 km** mediante IA. Además, traduce las 4 variables meteorológicas (`T, RH, U, V`) en **decisiones accionables por perfil de usuario** (alertas de helada blanca/negra, índice de deshielo glaciar por temperatura positiva sobre 4,500 m y ráfagas de viento) y permite visualizar el salto de resolución espacial lado a lado.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Ingesta y Caché:** `app/gfs_forecast.py` consulta la API gratuita de Open-Meteo (`gfs_global`) sobre la grilla `17×13` y guarda caché local cada 2 horas para optimizar llamadas.
2. **Inferencia IA:** `app/app.py` construye las ventanas temporales `[t-6, t-3, t-2, t-1, t]`, normaliza las variables con las estadísticas de entrenamiento y ejecuta el ensamble `models/modelo_final_v3.pt` junto con `data/static.npz`, generando mapas `70×35` (3 km) de `RH, T, U, V`.
3. **Motor de Alertas y Visualización:** El aplicativo extrae series horarias en hora local de Perú (`UTC-5`) para las principales localidades y quebradas, evalúa umbrales críticos según el perfil seleccionado (Agricultura, Defensa Civil o Montañismo) y renderiza mapas comparativos con curvas de nivel y series horarias interactivas.

## 6. Limitaciones y próximos pasos

* **Limitaciones:** El modelo fue entrenado con datos de febrero a junio de 2024 (transición húmeda a seca), por lo que en eventos extremos inéditos de precipitación convectiva puede subestimar ráfagas muy localizadas; además, depende de la disponibilidad de la API de Open-Meteo.
* **Próximos pasos:**
  1. **Escalamiento nacional:** Reentrenar la misma arquitectura sobre otras cuencas andinas vulnerables a El Niño/Niña y heladas, como **Cusco (Valle Sagrado y Cordillera Vilcanota)** y **Puno (Altiplano)**.
  2. **Alertas multicanal:** Integrar envío automático de alertas tempranas por WhatsApp o SMS para juntas de regantes y comités de Defensa Civil sin necesidad de abrir una interfaz web.
