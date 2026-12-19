"""Простой запасной дашборд на Dash (если нужен Dash вместо Streamlit).

Запуск:
    python dash_app/app.py
Откроется на http://127.0.0.1:8050

Читает `streamlit_app/model.joblib` и `streamlit_app/data.csv` (и опционально `label_encoder.joblib`).
"""

import base64
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, dash_table, dcc, html

# ============================================================
# ⚙️ ПОМЕНЯЙТЕ ПОД СВОЮ РАБОТУ
# ============================================================
TITLE = "Название работы"
TARGET_COLUMN = "target"
TASK_TYPE = "classification"  # "classification" или "regression"
# ============================================================

APP_DIR = Path(__file__).resolve().parent.parent / "streamlit_app"
MODEL_PATH = APP_DIR / "model.joblib"
LE_PATH = APP_DIR / "label_encoder.joblib"
DATA_PATH = APP_DIR / "data.csv"

MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
LE = joblib.load(LE_PATH) if LE_PATH.exists() else None
DF = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None


def _target_fig():
    if DF is None or TARGET_COLUMN not in DF.columns:
        return px.scatter(title="Положите data.csv в streamlit_app/")
    if TASK_TYPE == "classification" or DF[TARGET_COLUMN].nunique() <= 20:
        vc = DF[TARGET_COLUMN].astype(str).value_counts().reset_index()
        vc.columns = [TARGET_COLUMN, "count"]
        return px.bar(vc, x=TARGET_COLUMN, y="count", title=f"Таргет: {TARGET_COLUMN}")
    return px.histogram(DF, x=TARGET_COLUMN, marginal="box", title=f"Таргет: {TARGET_COLUMN}")


app = Dash(__name__)
app.title = TITLE
app.layout = html.Div(
    [
        html.H1(TITLE),
        html.P(f"Модель: {type(MODEL).__name__ if MODEL else 'не найдена (положите model.joblib в streamlit_app/)'}"),
        dcc.Graph(figure=_target_fig()),
        html.H3("Загрузите CSV для прогноза"),
        dcc.Upload(
            id="upload-csv",
            children=html.Div(["Перетащите CSV или ", html.A("выберите файл")]),
            style={"border": "1px dashed #888", "padding": "18px", "textAlign": "center", "borderRadius": "8px"},
        ),
        html.Div(id="output-table", style={"marginTop": "16px"}),
    ],
    style={"maxWidth": "1000px", "margin": "0 auto", "padding": "24px", "fontFamily": "sans-serif"},
)


@app.callback(Output("output-table", "children"), Input("upload-csv", "contents"), State("upload-csv", "filename"))
def on_upload(contents, filename):
    if contents is None:
        return ""
    if MODEL is None:
        return html.Div("Модель model.joblib не найдена в streamlit_app/", style={"color": "crimson"})
    try:
        _, b64 = contents.split(",", 1)
        raw_df = pd.read_csv(io.BytesIO(base64.b64decode(b64)))
        X_in = raw_df.drop(columns=[TARGET_COLUMN], errors="ignore")
        preds = np.asarray(MODEL.predict(X_in)).ravel()
        if TASK_TYPE == "classification" and LE is not None:
            preds = LE.inverse_transform(preds.astype(int))
        out = raw_df.copy()
        out["prediction"] = preds
        out = out.head(50)
        return dash_table.DataTable(
            data=out.to_dict("records"),
            columns=[{"name": c, "id": c} for c in out.columns],
            page_size=10,
            style_table={"overflowX": "auto"},
        )
    except Exception as e:
        return html.Div(f"Ошибка: {e}", style={"color": "crimson"})


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
