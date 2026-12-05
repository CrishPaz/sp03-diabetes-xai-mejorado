# Contexto completo para mejorar el artículo SP-03 (NHANES 2017–2018)

> **Para Claude:** este archivo resume todo lo hecho hasta el 2026-12-04 en el proyecto SP-03. Úsalo junto con el PDF del manuscrito (`Articulo_SP03_DeLaCruz_PazFernandez.pdf`). Antes de cambiar el artículo, lee las secciones 1, 4 y 8. **No inventes cifras:** todo número nuevo debe salir de los artefactos del repositorio o de una ejecución real del código, y hay que decir de qué archivo sale.

---

## 1. Qué es el proyecto y dónde está

- **Proyecto:** SP-03, tesis de la Escuela de Ingeniería de Sistemas de la Universidad Nacional de Trujillo (Perú). Autores del manuscrito: Juan Aurelio de la Cruz Gamarra y Crishtian Brenon Paz Fernandez.
- **Repositorio vigente:** https://github.com/CrishPaz/sp03-diabetes-xai-mejorado (rama `main`). El repositorio anterior (`juanAurelio03/sp03-diabetes-xai`) ya no se actualiza.
- **Sistema:** API FastAPI, frontend React y PostgreSQL 16, más un motor en Streamlit (`streamlit_app/app.py`), orquestación con n8n, un asistente RAG y un chatbot con Gemini. Es un prototipo académico; **no es un dispositivo médico**.
- **Datos:** CDC NHANES 2017–2018 (ciclo J), con los 11 archivos `.xpt` oficiales en `data/raw/nhanes/`. Son de dominio público y se unen por `SEQN`. El repositorio también incluye Pima, BRFSS, 130-US Hospitals y Sylhet, pero el artículo actual solo usa NHANES.

## 2. Estado actual del manuscrito (versión en inglés, formato de revista)

**Título:** *Calibration, discrimination and experiment traceability of machine-learning classifiers for self-reported diagnosed diabetes in NHANES 2017–2018.*

**Enfoque:** comparar 6 salidas de modelos en discriminación, calibración y error al umbral, y demostrar que un flujo con PostgreSQL conserva la procedencia necesaria para auditar la comparación. El estimando es la **diabetes diagnosticada prevalente autorreportada** (DIQ010 = 1); se declara explícitamente que el estudio no sirve para tamizaje ni pronóstico.

**Preguntas de investigación:**

- **RQ1:** ¿las 6 salidas difieren en discriminación (ROC-AUC, AP)?
- **RQ2:** ¿salidas con discriminación similar difieren en error probabilístico (Brier, log loss, ECE) y en clasificación con un umbral fijo y otro derivado en validación?
- **RQ3:** ¿una base relacional retiene procedencia suficiente para verificar que ningún participante cruza particiones y rastrear cada estimación hasta su corrida?

**Diseño del experimento del artículo** (distinto del pipeline v3 del repositorio; ver sección 4):

- 12 predictores: edad, IMC, glucosa sérica (LBXSGL), HbA1c, PAS, PAD, colesterol total y HDL, triglicéridos, antecedente familiar de diabetes, antecedente de hipertensión y tratamiento antihipertensivo.
- n = 4,829. Desenlace positivo: 772 (16.0 %). Negativos: 3,902 «no» y 155 «limítrofe».
- Partición estratificada aleatoria con semillas 42 y 43: entrenamiento 3,380 (540 positivos), validación 724 (116) y prueba 725 (116).
- Stacking OOF de 5 pliegues agrupados por SEQN con RF, XGBoost y TabNet, más un metamodelo LR (C = 1) y calibración sigmoide en validación.
- Optuna (TPE multivariado, semilla 42, MedianPruner): XGBoost con 40 ensayos (15 completos) y RF con 20 (8 completos). Puntuación compuesta: AUCᵥ − 0.10·Brierᵥ − 0.15·max(0, |AUCₜ−AUCᵥ| − 0.035).
- El 15 % de validación se usa en secuencia para ajuste, parada temprana, calibración y umbral (Youden, acotado a 0.15–0.85). La prueba se lee una vez.
- PostgreSQL 16.2 guarda la cohorte con hash SHA-256, la membresía de partición (con clave foránea por SEQN), los estudios y ensayos de Optuna, y el reporte en JSONB.
- Bootstrap estratificado de 1,000 réplicas. Contraste inferencial único: stacking frente a XGBoost (bootstrap pareado de ΔAUC y ΔBrier, más McNemar exacto).
- Entorno según el artículo: Python 3.12.15, PostgreSQL 16.2 y **Intel Core i7-10510U** (CPU).

**Resultados clave del manuscrito (prueba, n = 725):**

| Modelo | ROC-AUC [IC 95 %] | AP | Brier [IC 95 %] | ECE | Sens/Espec a 0.50 | Beneficio neto a 0.50 |
|---|---|---|---|---|---|---|
| XGBoost | 0.9551 [0.9370–0.9701] | 0.8149 | 0.0759 [0.0637–0.0887] | 0.1032 | 81.9 % / 91.6 % | 0.0607 |
| Puntuación mezcla («Weibull base score») | 0.9550 [0.9374–0.9701] | 0.8116 | 0.0696 | 0.0847 | 79.3 / 92.9 | 0.0676 |
| Stacking calibrado | 0.9517 [0.9317–0.9682] | 0.8001 | 0.0608 [0.0483–0.0738] | 0.0358 | 67.2 / 97.2 | 0.0841 |
| Random Forest | 0.9471 [0.9242–0.9664] | 0.8029 | 0.0632 | 0.0519 | 76.7 / 94.6 | 0.0772 |
| TabNet | 0.9375 [0.9135–0.9589] | 0.7576 | 0.0658 | 0.0319 | 57.8 / 98.0 | 0.0759 |
| Regresión logística | 0.9397 [0.9177–0.9581] | 0.7729 | 0.0848 | 0.1203 | 81.0 / 89.8 | 0.0441 |

- **Stacking menos XGBoost:** ΔAUC entre −0.0102 y 0.0026 (incluye 0); ΔBrier entre −0.0240 y −0.0063 (excluye 0). McNemar exacto p = 0.02409 (34 frente a 17 discordantes).
- **Stacking al umbral de Youden** (0.196): sensibilidad 75.9 %, especificidad 93.6 %, beneficio neto 0.1083 y VPN 95.3 %.
- **SHAP de XGBoost:** HbA1c 1.633, glucosa 0.392 y edad 0.369 (log-odds).

## 3. Campos pendientes del manuscrito (resaltados en amarillo) y cómo llenarlos

| Campo | Propuesta | Fuente / acción |
|---|---|---|
| Versiones de bibliotecas (Software and reproducibility) | scikit-learn 1.9.1, XGBoost 3.4.1, pytorch-tabnet 4.1.0 (PyTorch 2.15.0+cpu), Optuna 5.0.0, SHAP 0.54.1, psycopg2-binary 2.9.13, SQLAlchemy 2.1.8, NumPy 2.5.4, pandas 3.1.1 | `requirements.lock` del repositorio. **Confirmar** contra el entorno donde se corrió el experimento del artículo (el i7-10510U), que puede diferir |
| Semillas de ajuste y bootstrap («[state]») | Ajuste de modelos `random_state = 42` (RF, XGBoost y LR) y `seed = 42` (TabNet); bootstrap `numpy.random.default_rng(42)` | Confirmar en el código del experimento del artículo (no está en el repositorio; ver sección 4) |
| Lista TRIPOD+AI (Supplementary File 1) | Construir la tabla ítem por ítem con la sección del manuscrito donde se cumple | Plantilla base en la «Lista S1» de `docs/DATOS_PLANTILLA_V3.md` y en la plantilla en español |
| Exención ética institucional | «The [Comité de Ética de la Universidad Nacional de Trujillo] classified this secondary analysis of de-identified public data as exempt (resolution [n.º])» | Pedir la resolución a la universidad; no inventar el número |
| Disponibilidad de datos derivados | Depositar en Zenodo: identificadores analíticos (SEQN), membresía de partición y probabilidades de prueba | Crear un release en GitHub y conectarlo con Zenodo para obtener el DOI |
| Disponibilidad de código | https://github.com/CrishPaz/sp03-diabetes-xai-mejorado, tag `v1.0-article` y DOI de Zenodo | **Primero subir el código del experimento del artículo** (sección 4) |
| Financiamiento / conflictos | «No financial support» / «No conflicts» | Que lo confirmen los autores |
| Contribución de autores | En la página de título aparte (revisión anónima) | Usar la taxonomía CRediT |
| Uso de IA | «During the preparation of this work the authors used Claude (Anthropic) and Gemini (Google) to assist with code development and language editing. The authors reviewed and edited the content and take full responsibility for it.» | Ajustar a la política de la revista |

## 4. Advertencia clave: hay dos pipelines distintos

1. **Experimento del artículo** (sección 2): partición aleatoria estratificada con semillas 42/43 (3,380/724/725), stacking de RF+XGBoost+TabNet con OOF, Optuna con puntuación compuesta y procedencia en PostgreSQL. **Este código no está en el repositorio** (búsqueda del 2026-12-04: no aparecen JSONB, la semilla 43 ni la puntuación compuesta). Tampoco coincide el hardware: el artículo dice i7-10510U y el equipo del repositorio es un i7-1165G7.
2. **Pipeline v3 del repositorio** (`diabetes_ml/`, `scripts/run_pipeline_v3.py`): partición 70/15/15 con `StratifiedGroupKFold` de 20 pliegues (3,377/726/726), CV anidada 5×3 con Optuna, LR/RF/XGBoost/TabNet/Stacking, escenarios A (con HbA1c y glucosa) y B (sin ellos), y prueba leída una vez.

**Consecuencias:**

- Las cifras de v3 **no se pueden mezclar** en las tablas del artículo como si fueran del mismo experimento, porque las particiones y los procedimientos son distintos.
- Para usar la evidencia de v3 hay dos caminos: (a) presentarla como análisis complementario o de sensibilidad con su propio protocolo, declarado en el material suplementario, o (b) reproducir esos análisis dentro del pipeline del artículo con las mismas particiones.
- **Prioridad para la disponibilidad de código:** subir al repositorio el script del experimento del artículo (esquema SQL, importación, particiones, Optuna con almacenamiento en PostgreSQL y reporte JSONB) para que «Code availability» sea cierto.

## 5. Evidencia disponible en el repositorio (pipeline v3) que puede fortalecer el artículo

Todo está en `docs/RESULTADOS_V3.md`, `docs/DATOS_PLANTILLA_V3.md` (con la sección 0 de correcciones), `docs/datos_plantilla_v3.json`, `models/v3/*/results.json` y `models/v3/*/explain.json`.

| Hallazgo v3 | Valor | Utilidad para el artículo |
|---|---|---|
| Escenario B (sin HbA1c ni glucosa), ROC-AUC en prueba | LR 0.856 [0.818–0.889]; XGBoost 0.856; Stacking 0.855; RF 0.852; TabNet 0.807 | Responde al «Future work» n.º 2 del artículo (modelo sin predictores glucémicos) y cuantifica cuánto de la discriminación viene de la HbA1c |
| Caída de AUC de A a B (misma prueba v3, bootstrap pareado) | LR −0.089 [−0.120, −0.061]; RF −0.100; XGBoost −0.091; TabNet −0.128; Stacking −0.097 (todos con p de DeLong < 1e-6) | Refuerza la discusión con Dinh et al. (0.957 frente a 0.862) |
| Curva de decisión completa (5–50 %) | Todos superan a «tratar a todos»; TabNet cae a −0.001 en 0.49–0.50; en B, la LR tiene el mayor beneficio neto entre el 7 % y el 24 % | Responde a la limitación «net benefit at two thresholds» y al «Future work» n.º 3 |
| Pendiente e intercepto de calibración | Disponibles por modelo en `results.json` (B: pendiente 1.02–1.03, salvo TabNet con 0.84) | «Future work» n.º 3 |
| Pesos muestrales WTMEC2YR (reponderación de la prueba) | B: AUC ponderado 0.837–0.879; A: 0.948–0.959; prevalencia ponderada 0.123 | Responde a la limitación de no usar pesos |
| Desenlace ampliado (HbA1c ≥ 6.5 % sin diagnóstico como caso) | 948 casos; AUC en B: LR 0.837, XGBoost 0.850 | Responde a «may contain people with unrecognised diabetes» |
| Retirar colesterol total y tratamiento antihipertensivo | AUC en B: LR 0.845, XGBoost 0.838 | Sensibilidad a la causalidad inversa |
| TabNet con Optuna (10 ensayos) | 0.819 frente a 0.807 con parámetros fijos | La inferioridad de TabNet no se debe a la configuración fija |
| Concordancia de explicaciones (B) | Spearman mediano 0.85; Jaccard top-5 0.67; la edad y el antecedente familiar lideran; el colesterol total sale con dirección inversa | Plausibilidad y causalidad inversa (estatinas) |
| Equidad (v3) | Grupo de 20–39 años: solo 6 eventos en la prueba v3; brechas de sensibilidad por edad > 0.10 | Coherente con la Tabla 7 del artículo (7 positivos en 20–39 años) |
| Pruebas con potencia | DeLong, Nadeau–Bengio, Nemenyi y McNemar con Holm; en A, el Stacking supera a la LR en CV anidada (p Holm = 0.027) | Contraste con el diseño de «un solo contraste inferencial» |

**Figuras disponibles** (600 DPI en PNG, TIFF y PDF): `reports/v3/<cohorte>__<escenario>/fig_{roc,pr,calibracion,curva_decision,shap_global,tabnet_atencion}.*`. El índice está en `docs/FIGURAS_V3.md`.

## 6. Verificaciones que hice sobre el manuscrito (aritmética interna)

- Beneficio neto del stacking a 0.50: 78/725 − 17/725 = 0.0841 ✓. A 0.196: 0.1083 ✓. Regla 0.50 evaluada a 0.196: 0.1019 ✓. Tratar a todos a 0.50: 0.16 − 0.84 = −0.680 ✓.
- EPV 540/12 = 45.00 ✓. Riley: (1.96/0.05)² × 0.16 × 0.84 ≈ 207 ✓.
- Negativos: 3,902 + 155 + 772 = 4,829 ✓.

**Puntos débiles que un revisor podría señalar:**

1. **Tabla 6:** dice que los conteos se «reconstruyeron» a partir de sensibilidad y especificidad. Deben salir directamente de las probabilidades de prueba guardadas.
2. **«Weibull base score»:** el nombre confunde, porque no es un modelo de supervivencia sino una mezcla 0.85·XGBoost + 0.15·stacking. Además, en el repositorio la supervivencia está deshabilitada (no hay tiempo hasta el evento ni censura). Conviene renombrarla «blended score» o retirarla.
3. **La columna «Final stage (s)» de la Tabla 3** mezcla tiempos de componentes que no son comparables (el propio texto lo admite). Conviene moverla al suplemento.
4. **Un solo contraste inferencial (stacking frente a XGBoost):** el revisor puede pedir DeLong para todos los pares con Holm, o justificar mejor la elección.
5. **Reutilización del bloque de validación** (ajuste, parada, calibración y umbral): ya está en las limitaciones; valorar una calibración con validación cruzada o una prueba temporal.
6. **Hardware y versión de PostgreSQL:** confirmar el i7-10510U y PostgreSQL 16.2 en el equipo donde se corrió.
7. **Diagrama de flujo:** falta un diagrama tipo CONSORT con exclusiones (9,254 → 5,569 → 5,565 → 4,829). Los números ya están en la sección «Participants».

## 7. Plan de mejora sugerido (por prioridad)

1. Subir el código del experimento del artículo al repositorio, crear el release y el DOI en Zenodo, y llenar «Code/Data availability».
2. Llenar los campos amarillos de la sección 3: versiones, semillas, exención ética, TRIPOD+AI, financiamiento, conflictos y uso de IA.
3. Recalcular la Tabla 6 desde las predicciones guardadas y añadir la curva de decisión completa y la pendiente e intercepto de calibración **en el pipeline del artículo**.
4. Añadir un análisis de sensibilidad sin HbA1c ni glucosa (escenario B), idealmente reproducido en el pipeline del artículo. Si no, citar el resultado v3 como análisis complementario con su propio protocolo.
5. Resolver el nombre del «Weibull base score».
6. Añadir el diagrama de exclusiones como figura nueva o en el suplemento.
7. Valorar DeLong con Holm para todos los pares de modelos.

## 8. Reglas para trabajar en el artículo

- El manuscrito está **en inglés**; mantener el estilo británico que ya usa (*haemoglobin*, *calibrated*), las referencias en estilo Vancouver numerado y la estructura TRIPOD+AI.
- No afirmar superioridad sin una prueba que la respalde («no demonstrated difference»).
- Mantener el estimando: diabetes diagnosticada **prevalente**; nunca hablar de «early prediction» ni de «screening» con el escenario A.
- Toda cifra nueva necesita archivo de origen y comando reproducible. Si no se puede ejecutar, marcarla como «NOT VERIFIED».
- Las referencias nuevas se verifican en Crossref o PubMed antes de añadirlas.

## 9. Comandos útiles (Windows, desde la raíz del repositorio)

```bash
.venv/Scripts/python.exe -m pytest -q tests/                    # 27 pruebas
.venv/Scripts/python.exe -m scripts.run_pipeline_v3 --all        # reentrena v3 (~45 min)
.venv/Scripts/python.exe -m scripts.summarize_v3                 # regenera docs/RESULTADOS_V3.md
.venv/Scripts/python.exe -m scripts.fill_template_v3             # datos de plantilla y sensibilidad (borra la sección 0 manual)
.venv/Scripts/python.exe -m scripts.figures_v3_doc               # figuras a 600 DPI y docs/FIGURAS_V3.*
docker start sp03-pg                                             # PostgreSQL 16 local (puerto 5433)
.venv/Scripts/python.exe -m uvicorn backend.app.main:app --port 8000
```

## 10. Archivos de referencia en el repositorio

| Archivo | Contenido |
|---|---|
| `docs/PROTOCOLO_ENTRENAMIENTO.md` | Protocolo y hoja de ruta (8 fases, 3 compuertas) |
| `docs/RESULTADOS_V3.md` | Métricas v3 de las 4 corridas |
| `docs/DATOS_PLANTILLA_V3.md` y `.json` | Tabla 1, Tabla S0, ΔAUC con IC, pruebas, conformal, equidad, sensibilidad (a)–(d) y correcciones |
| `docs/FIGURAS_V3.md` y `.docx` | 24 figuras con pie de figura |
| `configs/*.yaml` | Etiqueta, escenarios, espacios de búsqueda, CV y semilla |
| `diabetes_ml/` | Código v3 (datos, particiones, entrenamiento, evaluación, explicabilidad, inferencia y reportes) |
| `README.md` | Arquitectura, práctica de laboratorio y despliegue |
