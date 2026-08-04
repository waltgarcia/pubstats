# PubStats — Análisis estadístico para publicaciones

Plataforma web interactiva para análisis estadístico de datos clínicos con
3 perfiles de profundidad. Sube tu CSV, elige el nivel de análisis y
conversa con un asistente que interpreta resultados y sugiere el siguiente
paso.

## Perfiles

| Perfil | Qué incluye |
|---|---|
| **1 · Básico** (descriptivo) | Estadística descriptiva, frecuencias, normalidad (Shapiro-Wilk), matriz de correlación de Pearson |
| **2 · Avanzado** (inferencial) | Todo lo básico + t de Student/Mann-Whitney, ANOVA 1 vía con eta², chi-cuadrado, Spearman, regresión lineal múltiple con IC95% |
| **3 · Súper Avanzado** (modelos) | Todo lo avanzado + regresión logística (OR, IC95%, AUC-ROC), análisis de supervivencia (Kaplan-Meier), PCA, clustering K-means |

Cada perfil incluye al anterior: empieza en Básico para explorar y sube de
nivel cuando necesites inferencia o modelado.

## Características

- **Subida de CSV** (coma, punto y coma o tabulador; auto-detección de tipos)
- **Interpretación automática** en español de los resultados, con lenguaje de
  publicación (AUC "aceptable", SMD con convención 0.2/0.5/0.8, HR ajustados)
- **Gráficas dinámicas e interactivas (Plotly)**: histogramas, boxplots por
  grupo, matriz de correlación, scatter matrix, curva de Kaplan-Meier y
  visualización de clusters K-means — con zoom, hover y tooltips
- **Asistente conversacional**: pregunta "¿qué sugieres?", "explica la p de X",
  "¿qué modelo puedo usar?" y recibe respuestas contextuales
- **Reporte descargable en Markdown y PDF** (portada, métodos, resultados con
  tablas formateadas), listo para adaptar a la sección de Resultados

## Instalación

```bash
cd pubstats
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Uso

```bash
./venv/bin/streamlit run app.py
```

Abre `http://localhost:8501` en el navegador. Incluye un archivo de ejemplo:
`ejemplo_ensayo_clinico.csv` (120 pacientes, grupo tratamiento vs control).

## Asistente con IA (opcional)

Sin configuración extra, el chat funciona en **modo offline** (heurísticas y
sugerencias automáticas). Para respuestas con IA hay **tres formas** de
proveer una API key OpenAI-compatible (DeepSeek u OpenAI):

### 1. Desde la interfaz (lo más fácil)
Abre la app → panel izquierdo → expande **"🔐 API para chat inteligente"** →
pega tu key en el campo password. Dos modos:
- **Sin marcar "Recordar"**: la key solo vive en la memoria de tu sesión,
  nunca se escribe en disco.
- **Marcando "Recordar"**: se guarda en `~/.env` local con permisos `600`
  (solo tu usuario puede leerlo) y queda disponible para futuras sesiones.

### 2. Archivo `.env` local
```bash
cp .env.example .env
# edita .env y pon tu key
```
`.env` está en `.gitignore` y se crea con permisos `600` — jamás se sube a
git.

### 3. `st.secrets` (para despliegue en Streamlit Cloud)
Si desplegas la app en la nube, configura tus secretos en el panel de
Streamlit (`DEEPSEEK_API_KEY` o `OPENAI_API_KEY`).

### Privacidad de datos (importante)
El asistente con IA **nunca recibe tus datos crudos**. El contexto que se
envía al proveedor contiene **solo resúmenes estadísticos**: nombres de
variables, tamaños de muestra, medias, valores de p, OR y R². Las filas
individuales de tu CSV permanecen siempre en tu máquina.

## Estructura

```
pubstats/
├── app.py            # Interfaz Streamlit
├── perfiles.py       # Motores de análisis (3 perfiles)
├── graficas.py       # Gráficas dinámicas con Plotly
├── reporte_pdf.py     # Generación de reporte en PDF (reportlab)
├── chat.py            # Asistente conversacional (LLM + offline)
├── config_segura.py  # Manejo seguro de API keys y privacidad
├── run_pubstats.sh   # Lanzador
├── requirements.txt
└── ejemplo_ensayo_clinico.csv
```

## Notas

- Pensado para datos tabulares clínicos: una fila por observación.
- Los análisis usan pandas, scipy, statsmodels, scikit-learn y lifelines.
- Los resultados numéricos (p, IC95%, tamaños de efecto) están formateados
  con criterio de publicación médica (p<0.001, R², OR con IC95%).
