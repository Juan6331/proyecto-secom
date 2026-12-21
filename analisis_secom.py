"""Análisis SECOM — manufactura de semiconductores (UCI ML Repository).
Pregunta: ¿se puede predecir si una pieza pasa o falla la prueba de línea
a partir de las lecturas de los sensores?

Pasos: carga -> limpieza -> transformación -> modelos (regresión logística
y random forest) -> métricas honestas sobre la clase minoritaria (falla).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (cross_val_predict, train_test_split,
                                     StratifiedKFold)
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
OUT = BASE / "graficas"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. Carga
X = pd.read_csv(BASE / "data" / "secom.data", sep=r"\s+", header=None)
labels = pd.read_csv(BASE / "data" / "secom_labels.data", sep=r"\s+",
                     header=None, names=["target", "timestamp"])
y = (labels["target"] == 1).astype(int)  # 1 = falla, 0 = pasa
fechas = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S")
print(f"Datos: {X.shape[0]} piezas x {X.shape[1]} sensores")
print(f"Fechas reales: {fechas.min()} -> {fechas.max()}")
print(f"Pasan: {(y == 0).sum()} ({(y == 0).mean():.1%}) | Fallan: {(y == 1).sum()} ({(y == 1).mean():.1%})")

# Gráfica 1: distribución del objetivo
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Pasa (-1)", "Falla (1)"], [(y == 0).sum(), (y == 1).sum()],
       color=["#2e7d32", "#c62828"])
ax.set_title("Distribución de la etiqueta: pasa / falla")
ax.set_ylabel("Piezas")
for i, v in enumerate([(y == 0).sum(), (y == 1).sum()]):
    ax.text(i, v + 25, str(v), ha="center")
fig.tight_layout(); fig.savefig(OUT / "01_distribucion_objetivo.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 2. Limpieza
faltantes_col = X.isna().sum()
n_mas_50 = int((faltantes_col / len(X) > 0.5).sum())
print(f"\nColumnas con >50% de faltantes: {n_mas_50} -> se eliminan")
print(f"Celdas faltantes: {int(faltantes_col.sum())} ({faltantes_col.sum()/X.size:.2%} del total)")
print(f"Filas con algún faltante: {int(X.isna().any(axis=1).sum())} de {len(X)} (todas)")

X_limpio = X.drop(columns=faltantes_col[faltantes_col / len(X) > 0.5].index)
print(f"Columnas que quedan: {X_limpio.shape[1]}")
# Imputación con la mediana de cada sensor (robusta a valores extremos)
X_limpio = X_limpio.fillna(X_limpio.median(numeric_only=True))
print("Faltantes después de imputar:", int(X_limpio.isna().sum().sum()))

# Gráfica 2: faltantes por columna
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(faltantes_col / len(X) * 100, bins=30, color="#1565c0")
ax.axvline(50, color="#c62828", linestyle="--", label="Umbral 50% (se elimina)")
ax.set_title("Valores faltantes por sensor (% de filas)")
ax.set_xlabel("% de filas con valor faltante")
ax.set_ylabel("Número de sensores")
ax.legend()
fig.tight_layout(); fig.savefig(OUT / "02_faltantes_por_sensor.png", dpi=150); plt.close(fig)

# ------------------------------------------------------- 3. Transformación
X_train, X_test, y_train, y_test = train_test_split(
    X_limpio, y, test_size=0.20, random_state=42, stratify=y)
print(f"\nEntrenamiento: {X_train.shape} | Prueba: {X_test.shape}")
print(f"Fallas en prueba: {int(y_test.sum())} de {len(y_test)}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------------------------------------------------------- 4. Modelos
resultados = {}

def evaluar(nombre, modelo, Xt_tr, Xt_te):
    modelo.fit(Xt_tr, y_train)
    pred = modelo.predict(Xt_te)
    proba = modelo.predict_proba(Xt_te)[:, 1]
    m = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision_falla": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall_falla": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1_falla": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "matriz_confusion": confusion_matrix(y_test, pred).tolist(),
    }
    resultados[nombre] = m
    print(f"\n== {nombre} ==")
    print(classification_report(y_test, pred, target_names=["pasa", "falla"], zero_division=0))
    print("Matriz de confusión [[TN, FP],[FN, TP]]:", m["matriz_confusion"])
    return modelo, pred, proba

# Línea base: predecir siempre "pasa" (la clase mayoritaria)
base_pred = np.zeros_like(y_test)
resultados["linea_base_siempre_pasa"] = {
    "accuracy": round(accuracy_score(y_test, base_pred), 4),
    "precision_falla": 0.0, "recall_falla": 0.0, "f1_falla": 0.0,
    "roc_auc": 0.5,
    "matriz_confusion": confusion_matrix(y_test, base_pred).tolist(),
}
print("\n== Línea base (siempre 'pasa') ==")
print("Accuracy:", resultados["linea_base_siempre_pasa"]["accuracy"],
      "| Recall de falla: 0.0 (no detecta ninguna falla)")

lr, pred_lr, proba_lr = evaluar(
    "regresion_logistica", LogisticRegression(max_iter=2000, class_weight="balanced"), X_train_s, X_test_s)
rf, pred_rf, proba_rf = evaluar(
    "random_forest", RandomForestClassifier(n_estimators=300, random_state=42,
                                           class_weight="balanced", n_jobs=-1),
    X_train, X_test)

# ------------------------------------------------- Ajuste del umbral (clave aquí)
# Con solo 6.6% de fallas, el umbral por defecto (0.5) casi nunca dice "falla".
# Se elige el umbral que maximiza el F1 con predicciones fuera de muestra
# (validación cruzada de 5 pliegues) SOLO sobre el entrenamiento, y se
# aplica a la prueba. Así no se "mira" la prueba para elegir el umbral.
def evaluar_umbral(nombre, modelo, Xt_tr, Xt_te):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(modelo, Xt_tr, y_train, cv=cv, method="predict_proba")[:, 1]
    mejor_umbral, mejor_f1 = 0.5, -1.0
    for umbral in np.arange(0.05, 0.95, 0.05):
        f1 = f1_score(y_train, (oof >= umbral).astype(int), zero_division=0)
        if f1 > mejor_f1:
            mejor_f1, mejor_umbral = f1, umbral
    modelo.fit(Xt_tr, y_train)
    proba = modelo.predict_proba(Xt_te)[:, 1]
    pred = (proba >= mejor_umbral).astype(int)
    m = {
        "umbral": round(float(mejor_umbral), 2),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision_falla": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall_falla": round(recall_score(y_test, pred, zero_division=0), 4),
        "f1_falla": round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "matriz_confusion": confusion_matrix(y_test, pred).tolist(),
    }
    resultados[nombre] = m
    print(f"\n== {nombre} (umbral {mejor_umbral:.2f}) ==")
    print(classification_report(y_test, pred, target_names=["pasa", "falla"], zero_division=0))
    print("Matriz de confusión [[TN, FP],[FN, TP]]:", m["matriz_confusion"])
    return pred, proba

pred_lr_t, proba_lr_t = evaluar_umbral(
    "regresion_logistica_umbral_ajustado",
    LogisticRegression(max_iter=2000, class_weight="balanced"), X_train_s, X_test_s)
pred_rf_t, proba_rf_t = evaluar_umbral(
    "random_forest_umbral_ajustado",
    RandomForestClassifier(n_estimators=300, random_state=42,
                           class_weight="balanced", n_jobs=-1),
    X_train, X_test)

# Gráfica 3: matrices de confusión (LR con umbral 0.5 y RF con umbral ajustado)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (nombre, cm) in zip(axes, [
        ("Regresión logística (umbral 0.5)", confusion_matrix(y_test, pred_lr)),
        (f"Random forest (umbral {resultados['random_forest_umbral_ajustado']['umbral']})",
         confusion_matrix(y_test, pred_rf_t))]):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(nombre)
    ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pasa", "falla"]); ax.set_yticklabels(["pasa", "falla"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.tight_layout(); fig.savefig(OUT / "03_matrices_confusion.png", dpi=150); plt.close(fig)

# Gráfica 4: curvas ROC
fig, ax = plt.subplots(figsize=(5, 5))
for nombre, proba in [("Regresión logística", proba_lr), ("Random forest", proba_rf)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{nombre} (AUC={roc_auc_score(y_test, proba):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Azar (AUC=0.500)")
ax.set_title("Curva ROC — detección de fallas")
ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
ax.legend()
fig.tight_layout(); fig.savefig(OUT / "04_curva_roc.png", dpi=150); plt.close(fig)

# Gráfica 5: importancia de sensores (random forest, top 15)
importancias = pd.Series(rf.feature_importances_, index=X_limpio.columns).sort_values(ascending=False)
top15 = importancias.head(15)
print("\nTop 15 sensores por importancia (random forest):")
print(top15.round(4).to_string())
fig, ax = plt.subplots(figsize=(7, 5))
top15[::-1].plot.barh(ax=ax, color="#2e7d32")
ax.set_title("Top 15 sensores más importantes (random forest)")
ax.set_xlabel("Importancia")
fig.tight_layout(); fig.savefig(OUT / "05_importancia_sensores.png", dpi=150); plt.close(fig)

# Resumen de métricas
resultados["resumen_datos"] = {
    "piezas": int(X.shape[0]), "sensores_originales": int(X.shape[1]),
    "pasan": int((y == 0).sum()), "fallan": int((y == 1).sum()),
    "proporcion_falla": round(float((y == 1).mean()), 4),
    "fecha_min": str(fechas.min()), "fecha_max": str(fechas.max()),
    "celdas_faltantes": int(faltantes_col.sum()),
    "columnas_con_faltantes": int((faltantes_col > 0).sum()),
    "columnas_eliminadas_mas_50pct": n_mas_50,
    "sensores_finales": int(X_limpio.shape[1]),
    "top_sensor_importancia": {str(k): round(float(v), 4) for k, v in top15.head(5).items()},
}
with open(BASE / "resultados.json", "w", encoding="utf-8") as f:
    json.dump(resultados, f, indent=2, ensure_ascii=False)
print("\nGráficas en:", OUT)
print("Métricas en: resultados.json")
