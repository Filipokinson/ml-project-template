# Шпаргалка сниппетов по всем 28 библиотекам демоэкзамена

Копируйте нужную ячейку прямо в ноутбук, если на экзамене попадётся нестандартное требование.

---

## 1. Загрузка и сохранение (`pandas`, `openpyxl`, `pyarrow`, `joblib`)

```python
import pandas as pd
import joblib

# CSV с русской кодировкой и ';'
df = pd.read_csv("data.csv", sep=";", encoding="cp1251")

# Excel (.xlsx / .xlsm) — требует openpyxl
df = pd.read_excel("data.xlsx", sheet_name=0)
df.to_excel("result.xlsx", index=False)

# Parquet — требует pyarrow
df = pd.read_parquet("data.parquet")
df.to_parquet("clean.parquet", index=False)

# Сохранение и загрузка модели
joblib.dump(best_model, "model.joblib")
loaded = joblib.load("model.joblib")
```

---

## 2. Очистка строк, чисел и дат (`pandas`, `numpy`)

```python
import numpy as np
import pandas as pd

# Числа, записанные строкой ("12 500,50 ₽")
df["price"] = (
    df["price"].astype(str)
    .str.replace(r"[^\d,.\-]", "", regex=True)
    .str.replace(",", ".", regex=False)
)
df["price"] = pd.to_numeric(df["price"], errors="coerce")

# Очистка пробелов и регистра в категориях
df["city"] = df["city"].astype(str).str.strip().str.lower().replace({"nan": np.nan})

# Дата -> признаки
dt = pd.to_datetime(df["date"], errors="coerce")
df["year"], df["month"], df["day"], df["dayofweek"] = dt.dt.year, dt.dt.month, dt.dt.day, dt.dt.dayofweek
df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
```

---

## 3. Визуализация пропусков (`missingno`)

```python
import missingno as msno
import matplotlib.pyplot as plt

msno.bar(df); plt.show()       # сколько заполнено в каждом столбце
msno.matrix(df); plt.show()    # паттерны пропусков по строкам
msno.heatmap(df); plt.show()   # корреляция пропусков между столбцами
```

---

## 4. Статистика и проверка гипотез (`scipy`, `statsmodels`)

```python
from scipy import stats

# Сравнение средних двух групп (t-test и непараметрический Манна-Уитни)
g1 = df.loc[df["group"] == "A", "value"].dropna()
g2 = df.loc[df["group"] == "B", "value"].dropna()
print("t-test:", stats.ttest_ind(g1, g2, equal_var=False))
print("Mann-Whitney:", stats.mannwhitneyu(g1, g2))

# Проверка нормальности (Шапиро-Уилк, до 5000 значений)
print("Shapiro:", stats.shapiro(g1.sample(min(500, len(g1)), random_state=42)))

# Связь двух категориальных признаков (хи-квадрат)
ct = pd.crosstab(df["cat_a"], df["cat_b"])
chi2, p, dof, ex = stats.chi2_contingency(ct)
print(f"Chi2={chi2:.3f}, p={p:.4f}")

# VIF (мультиколлинеарность)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
X_c = add_constant(X_num.dropna())
vif = pd.DataFrame({
    "feature": X_c.columns[1:],
    "VIF": [variance_inflation_factor(X_c.values, i) for i in range(1, X_c.shape[1])],
})
display(vif.sort_values("VIF", ascending=False))

# OLS-отчёт (p-values коэффициентов линейной регрессии)
import statsmodels.api as sm
ols = sm.OLS(y_train, sm.add_constant(X_train[numeric_cols].fillna(0))).fit()
print(ols.summary())
```

---

## 5. Поиск аномалий и выбросов (`pyod`)

```python
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest
from pyod.models.lof import LOF
from sklearn.preprocessing import StandardScaler

X_sc = StandardScaler().fit_transform(X_train[numeric_cols].fillna(X_train[numeric_cols].median()))
det = ECOD(contamination=0.05)   # или IForest(contamination=0.05, random_state=42), LOF()
det.fit(X_sc)
is_anomaly = det.labels_         # 1 = аномалия, 0 = норма
scores = det.decision_scores_    # чем выше, тем аномальнее
print("Найдено аномалий:", is_anomaly.sum())
```

---

## 6. Кодирование категорий (`category_encoders`)

```python
import category_encoders as ce

# Target encoding (ТОЛЬКО внутри Pipeline или на train!)
te = ce.TargetEncoder(cols=high_card_cols, handle_unknown="value", handle_missing="value")

# Binary encoding (компактная замена OneHot для 20-200 категорий)
be = ce.BinaryEncoder(cols=high_card_cols, handle_unknown="value", handle_missing="value")

# Ordinal / Frequency encoding
oe = ce.OrdinalEncoder(cols=cat_cols)
```

---

## 7. Балансировка классов (`imbalanced-learn`)

```python
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

pipe = ImbPipeline([
    ("prep", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(random_state=42)),
])
pipe.fit(X_train, y_train)
```

---

## 8. Бустинги отдельно с нативными категориями (`catboost`, `xgboost`, `lightgbm`)

```python
# CatBoost с нативными категориями (без OneHot!)
from catboost import CatBoostClassifier, CatBoostRegressor
X_tr_cb, X_te_cb = X_train.copy(), X_test.copy()
for c in categorical_cols:
    X_tr_cb[c] = X_tr_cb[c].fillna("missing").astype(str)
    X_te_cb[c] = X_te_cb[c].fillna("missing").astype(str)
cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, cat_features=categorical_cols, verbose=False, allow_writing_files=False)
cb.fit(X_tr_cb, y_train, eval_set=(X_te_cb, y_test), early_stopping_rounds=50)

# XGBoost (чистые числа + enable_categorical при category dtype)
from xgboost import XGBClassifier, XGBRegressor
xgb = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, eval_metric="logloss", random_state=42)

# LightGBM
from lightgbm import LGBMClassifier, LGBMRegressor
lgbm = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, random_state=42, verbosity=-1)
```

---

## 9. Подбор гиперпараметров (`optuna`)

```python
import optuna
from sklearn.model_selection import cross_val_score

def objective(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        random_state=42, n_jobs=-1,
    )
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    return cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_weighted").mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25)
print("Лучший score:", study.best_value, "Параметры:", study.best_params)
```

---

## 10. Интерпретация моделей (`shap`, `interpret`)

```python
# SHAP (локальное объяснение одной строки + глобальный график)
import shap
X_tr_t = best_model.named_steps["prep"].transform(X_train)
X_te_t = best_model.named_steps["prep"].transform(X_test.iloc[:100])
explainer = shap.TreeExplainer(best_model.named_steps["model"])
sv = explainer(X_te_t)
sv.feature_names = list(best_model.named_steps["prep"].get_feature_names_out())
shap.plots.bar(sv[:, :, 1] if sv.values.ndim == 3 else sv)
shap.plots.waterfall(sv[0, :, 1] if sv.values.ndim == 3 else sv[0])

# InterpretML (Explainable Boosting Machine — интерпретируемый бустинг)
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from interpret import show

ebm = ExplainableBoostingClassifier(random_state=42)
ebm.fit(X_tr_t, y_train)
print("EBM accuracy:", (ebm.predict(X_te_t) == y_test.iloc[:100]).mean())
show(ebm.explain_global())   # интерактивный график важностей (или .visualize())
```

---

## 11. Интерактивные графики (`plotly`, `matplotlib`, `seaborn`)

```python
import plotly.express as px

fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1], color=TARGET, hover_data=df.columns[:5])
fig.show()

fig = px.histogram(df, x=numeric_cols[0], color=TARGET, marginal="box", barmode="overlay")
fig.show()
```

---

## 12. Кластеризация (если нет таргета)

```python
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

X_cl = StandardScaler().fit_transform(df[numeric_cols].fillna(df[numeric_cols].median()))
for k in range(2, 8):
    labels = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X_cl)
    print(f"k={k}: silhouette={silhouette_score(X_cl, labels):.3f}")

df["cluster"] = KMeans(n_clusters=3, random_state=42, n_init="auto").fit_predict(X_cl)
display(df.groupby("cluster")[numeric_cols].mean().round(2))
```

---

## 13. Базовый текст (TF-IDF + LogisticRegression)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

text_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
])
text_pipe.fit(X_train["text"].fillna(""), y_train)
```

---

## 14. Нейросети на табличных данных (`tensorflow` и `torch`)

### TensorFlow / Keras (MLP)
```python
import tensorflow as tf
from tensorflow import keras

X_tr_nn = np.asarray(preprocessor.fit_transform(X_train), dtype="float32")
X_te_nn = np.asarray(preprocessor.transform(X_test), dtype="float32")

# Бинарная классификация (для регрессии: Dense(1), loss="mse", metrics=["mae"])
model_tf = keras.Sequential([
    keras.layers.Input(shape=(X_tr_nn.shape[1],)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
model_tf.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
cb_stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
model_tf.fit(X_tr_nn, y_train, validation_split=0.2, epochs=40, batch_size=32, callbacks=[cb_stop], verbose=1)
```

### PyTorch (MLP)
```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
X_tr_t = torch.tensor(np.asarray(preprocessor.fit_transform(X_train), dtype="float32"))
y_tr_t = torch.tensor(np.asarray(y_train, dtype="float32")).unsqueeze(1)
loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=True)

net = nn.Sequential(
    nn.Linear(X_tr_t.shape[1], 64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 1),  # для регрессии без Sigmoid; для бинарной — BCEWithLogitsLoss
).to(device)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()  # или nn.BCEWithLogitsLoss()

for epoch in range(25):
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(net(xb), yb)
        loss.backward()
        opt.step()
```

---

## 15. Деплой (`streamlit`, `streamlit-option-menu`, `dash`)

```bash
# Основной дашборд (Streamlit)
streamlit run streamlit_app/app.py

# Резервный дашборд (Dash)
python dash_app/app.py
```
