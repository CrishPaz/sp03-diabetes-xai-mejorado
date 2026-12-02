"""Motor SP-03 en Streamlit: usa directamente el paquete diabetes_ml y los modelos de models/v3.
Ejecutar desde la raíz del repo:  streamlit run streamlit_app/app.py"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from diabetes_ml import inference as I  # noqa: E402
from diabetes_ml.config import ARTIFACTS, DISCLAIMER  # noqa: E402

st.set_page_config(page_title="SP-03 Diabetes XAI", page_icon="🩺", layout="wide")

TXT = {
    "es": {"title": "SP-03 · Predicción temprana de diabetes tipo 2 (XAI)", "model": "Cohorte y escenario", "predict": "Estimar riesgo",
           "tab1": "Predicción", "tab2": "Resultados", "tab3": "Figuras", "prob": "Riesgo estimado", "layer1": "Nivel de riesgo del modelo",
           "layer2": "Categoría ADA", "conformal": "Conjunto conformal", "ood": "Fuera de distribución", "factors": "Factores que más pesan",
           "empty": "Déjelo vacío para imputar con la mediana", "none": "sin HbA1c/glucosa"},
    "en": {"title": "SP-03 · Early prediction of type 2 diabetes (XAI)", "model": "Cohort and scenario", "predict": "Estimate risk",
           "tab1": "Prediction", "tab2": "Results", "tab3": "Figures", "prob": "Estimated risk", "layer1": "Model risk level",
           "layer2": "ADA category", "conformal": "Conformal set", "ood": "Out of distribution", "factors": "Main contributing factors",
           "empty": "Leave empty to impute with the median", "none": "no HbA1c/glucose"},
}
DEFAULTS = {"edad": 55, "imc": 31, "presion_sistolica": 135, "presion_diastolica": 82, "colesterol_total": 205, "colesterol_hdl": 42,
            "trigliceridos": 180, "antecedente_familiar_diabetes": 1, "antecedente_hipertension": 1, "tratamiento_antihipertensivo": 0,
            "hba1c": 6.1, "glucosa": 110, "embarazos": 2, "pliegue_cutaneo": 29, "insulina": 125, "pedigri_diabetes": 0.47}

lang = st.sidebar.radio("Idioma / Language", ["es", "en"], horizontal=True)
T = TXT[lang]
st.title(T["title"])
st.caption(DISCLAIMER)

keys = I.available()
if not keys:
    st.error("No hay modelos en models/v3. Ejecute: python -m scripts.run_pipeline_v3 --all")
    st.stop()
key = st.sidebar.selectbox(T["model"], keys, index=keys.index("nhanes_2017_2018__B") if "nhanes_2017_2018__B" in keys else 0)
res = json.loads((ARTIFACTS / key / "results.json").read_text(encoding="utf-8"))
st.sidebar.info(res["auditoria"]["descripcion_escenario"])

tab1, tab2, tab3 = st.tabs([T["tab1"], T["tab2"], T["tab3"]])

with tab1:
    feats = res["predictores"]
    with st.form("form"):
        cols = st.columns(3)
        vals = {}
        for i, f in enumerate(feats):
            label = f"{I.LABELS.get(f, f)} ({I.UNITS.get(f, '0/1' if f.startswith(('antecedente', 'tratamiento')) else '')})"
            if f.startswith(("antecedente", "tratamiento")):
                vals[f] = cols[i % 3].selectbox(label, [0, 1], index=int(DEFAULTS.get(f, 0)))
            else:
                vals[f] = cols[i % 3].number_input(label, value=float(DEFAULTS.get(f, 0)), help=T["empty"])
        go = st.form_submit_button(T["predict"])
    if go:
        with st.spinner("..."):
            out = I.predict(key, {k: float(v) for k, v in vals.items()})
        c1, c2, c3 = st.columns(3)
        c1.metric(T["prob"], f"{100 * out['probabilidad']:.1f} %")
        c2.metric(T["layer1"], out["severidad_modelo"])
        c3.metric(T["layer2"], (out["categoria_ada"] or {}).get("categoria", T["none"]))
        st.write(f"**{T['conformal']}:** {out['conjunto_conformal']['lectura']} (α = {out['conjunto_conformal']['alpha']}) · "
                 f"**{T['ood']}:** {'⚠️' if out['fuera_de_distribucion']['alerta'] else 'OK'}")
        st.bar_chart(pd.Series(out["probabilidades_por_modelo"], name="p"))
        st.subheader(T["factors"])
        for e in out["top5_shap"]:
            st.write("• " + e["frase"])
        st.info(out["narrativa"]["texto"])

with tab2:
    pm = res["evaluacion_prueba"]["por_modelo"]
    rows = [{"modelo": m, "AUC CV anidada": res["cv_anidada"]["resumen"][m]["media"], **{k: v["metricas"][k] for k in ("roc_auc", "pr_auc", "sensibilidad", "especificidad", "brier", "pendiente")}}
            for m, v in pm.items()]
    st.dataframe(pd.DataFrame(rows).set_index("modelo"), width="stretch")
    st.caption(res["evaluacion_prueba"]["interpretabilidad"]["interpretacion"])
    st.write("Friedman:", res["cv_anidada"]["pruebas"]["friedman"])

with tab3:
    figdir = ROOT / "reports" / "v3" / key
    pngs = sorted(figdir.glob("fig_*.png"))
    cols = st.columns(2)
    for i, p in enumerate(pngs):
        cols[i % 2].image(str(p), caption=p.stem.replace("fig_", ""), width="stretch")
