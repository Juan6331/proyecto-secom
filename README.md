# Predicción de fallas en manufactura de semiconductores — Dataset SECOM

**Autor:** Juan Jesus Antonio González González — Analista de datos junior, Guadalajara, Jalisco
**Datos:** SECOM Data Set, UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/179/secom
**Herramientas:** Python, Pandas, NumPy, Matplotlib, scikit-learn (sin AWS)
**Archivos:** `analisis_secom.ipynb` (notebook ejecutado), `analisis_secom.py` (mismo análisis en script),
`data/` (dataset original de UCI), `resultados.json` (métricas)

> Proyecto sugerido por Jesús R. L. González (ingeniero industrial, ciencia de datos en calidad y manufactura):
> un primer proyecto público de manufactura + datos, sin depender de AWS.

## Problema

En una línea de semiconductores, cada pieza que se produce pasa por una prueba de rendimiento (pasa / falla).
La línea tiene cientos de sensores que registran señales durante el proceso. La pregunta es:

> **¿Se puede predecir si una pieza va a fallar la prueba a partir de las lecturas de los sensores?**

Si la respuesta es sí, ingeniería de proceso puede revisar la pieza **antes** de que llegue a la prueba final,
reducir retrabajo y encontrar qué sensores avisan de una falla. Es el mismo tipo de problema que en
líneas de producción de airbags: muchos sensores, pocas fallas, y el costo de no detectarlas.

## Metodología

1. **EDA:** forma del dataset, balance de la etiqueta, valores faltantes, correlación de sensores con la falla.
2. **Limpieza:** eliminar sensores con más de 50% de valores faltantes; imputar el resto con la mediana.
3. **Transformación:** división entrenamiento/prueba estratificada (80/20) y estandarización.
4. **Modelos:** línea base (siempre "pasa"), regresión logística y random forest, con `class_weight="balanced"`.
5. **Ajuste del umbral:** como las fallas son solo el 6.6%, el umbral 0.5 casi nunca predice "falla".
   Se elige el umbral que maximiza el F1 con validación cruzada de 5 pliegues **solo sobre el entrenamiento**.
6. **Métricas honestas:** se reporta precisión, recall y F1 sobre la clase **falla** (la minoritaria), no solo el accuracy.

## Limpieza

- Dataset original: **1,567 piezas × 590 sensores**, con fechas del 19 jul 2008 al 17 oct 2008.
- Etiqueta: **1,463 pasan (93.4%) y 104 fallan (6.6%)**. Dataset muy desbalanceado.
- Valores faltantes: **41,951 celdas (4.54% del total)**; 538 de 590 sensores tienen algún faltante
  y **todas** las piezas tienen al menos un valor faltante (por eso no se elimina ninguna fila).
- Se eliminaron **28 sensores** con más del 50% de valores faltantes (4 de ellos con más del 90%).
  Quedaron **562 sensores**.
- El resto de faltantes se imputó con la **mediana** de cada sensor (robusta a picos y ruido, comunes en sensores).
- No hay columnas constantes. 116 sensores tienen 2 valores únicos o menos (señales casi binarias).

## Transformación

- División **estratificada 80/20**: 1,253 piezas para entrenar, 314 para probar (21 fallas en prueba),
  con la misma proporción de fallas en ambos grupos.
- **Estandarización** (media 0, desviación 1) para la regresión logística, porque los sensores
  están en escalas muy distintas. El random forest no la necesita.

## Análisis

- Ningún sensor por sí solo explica la falla: la correlación máxima con la etiqueta es **0.16** (sensor 59);
  ningún sensor supera 0.2 y solo 19 superan 0.1.
- Los sensores más importantes según el random forest son el **103, 59, 33, 130 y 477**,
  pero cada uno aporta poco por separado (importancia máxima 0.0145 de 1.0).
- El random forest tiene ROC AUC 0.78: **sí ordena las fallas por encima de las que pasan**,
  pero con el umbral por defecto (0.5) no predice ninguna falla — todas sus probabilidades quedan por debajo de 0.5.
- Por eso el ajuste del umbral es el paso clave: con validación cruzada sobre el entrenamiento,
  el mejor umbral para el random forest es **0.25**.

Las 5 gráficas del análisis (distribución de la etiqueta, valores faltantes por sensor, matrices de confusión, curva ROC y sensores más importantes) están en el notebook `analisis_secom.ipynb`.

## Resultados

Conjunto de prueba: 314 piezas (293 pasan, 21 fallan).

| Modelo | Accuracy | Precisión (falla) | Recall (falla) | F1 (falla) | ROC AUC |
|---|---|---|---|---|---|
| Línea base (siempre "pasa") | 0.933 | 0.00 | 0.00 | 0.00 | 0.50 |
| Regresión logística (umbral 0.5) | 0.838 | 0.11 | 0.19 | 0.14 | 0.62 |
| Random forest (umbral 0.5) | 0.933 | 0.00 | 0.00 | 0.00 | 0.78 |
| Regresión logística (umbral 0.15) | 0.771 | 0.07 | 0.19 | 0.10 | 0.62 |
| **Random forest (umbral 0.25)** | **0.905** | **0.26** | **0.24** | **0.25** | **0.78** |

- El mejor modelo es el **random forest con umbral 0.25**: detecta **5 de las 21 fallas**,
  con 14 falsas alarmas (de cada 4 piezas que marca como falla, 1 sí falla).
- Su accuracy (0.90) es **menor** que la línea base (0.93), y aun así es el único modelo útil:
  la línea base no detecta ninguna falla. El accuracy engaña en datos desbalanceados.
- La regresión logística detecta 4 de 21 fallas con 34 falsas alarmas; bajar su umbral a 0.15 no la mejora.

## Conclusiones

1. **La señal existe, pero es débil.** El random forest ordena bien las piezas (ROC AUC 0.78),
   pero con solo 104 fallas en 1,567 piezas y 590 sensores con ruido, no se puede construir
   un clasificador confiable con estos datos.
2. **El accuracy engaña en datos desbalanceados.** Decir "todo pasa" da 93% de accuracy
   y 0% de fallas detectadas. La métrica que importa aquí es el recall de la clase falla.
3. **El ajuste del umbral es lo que hace usable al modelo.** Sin él, el random forest
   es idéntico a la línea base. Con umbral 0.25, detecta 1 de cada 4 fallas con pocas falsas alarmas.
4. **Próximos pasos:** más ejemplos de falla (el dataset tiene pocos), selección de características
   (reducir de 562 a los sensores más relevantes), y probar el dataset C-MAPSS de la NASA
   (desgaste de motores), donde el objetivo es predecir vida útil restante en lugar de pasa/falla.

*Nota honesta: este es un primer análisis. Los resultados no se inflaron: el modelo no es bueno
para producción, y eso también es un resultado válido — muestra exactamente dónde está el límite
de los datos.*

## Cómo reproducirlo

El archivo `data/secom.data` (5.4 MB) no está en el repositorio: se descarga del [dataset SECOM de UCI](https://archive.ics.uci.edu/dataset/179/secom) y se coloca en `data/`.

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy matplotlib scikit-learn
python analisis_secom.py
# o abrir analisis_secom.ipynb en Jupyter
```
