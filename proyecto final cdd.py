import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
import scipy.stats as stats

df = pd.read_csv(r"C:\Users\erick\Downloads\Archivo_Spotify_Limpio_Erik_Cruz_AL03022028.csv", encoding="utf-8-sig")

df = df[["shuffle", "skipped", "ms_played"]]

X = df[["shuffle", "skipped"]]
y = df[["ms_played"]]

print("\n*** ETAPA O FASE 1 Entrenar el modelo ***")

media_x1 = X["shuffle"].mean()
media_x2 = X["skipped"].mean()
media_y = y["ms_played"].mean()
print("\nPaso 1 Calcular las 3 medias")
print("\nMedia X1:", media_x1)
print("Media X2:", media_x2)
print("Media Y", media_y)

X_const = sm.add_constant(X)

modelo = sm.OLS(y, X_const).fit()

a  = modelo.params["const"]
b1 = modelo.params["shuffle"]
b2 = modelo.params["skipped"]

print("a:", a)
print("b1:", b1)
print("b2:", b2)

print(f"Y = {a:.2f} + {b1:.2f}*X1 + {b2:.2f}*X2")

print("\n*** ETAPA O FASE 4 Predecir")

predicciones = modelo.predict(X_const)
print("\nPredicciones:", predicciones.values)

print("\n*** ETAPA O FASE 5 Evaluar")

residuales = y["ms_played"] - predicciones
print("\nPaso 11 Residuales:", residuales.values)

print("\nPaso 12 Desviación estándar residuales ejemeplo1:", residuales.std())

print("Correlación de Pearson ejemplo1:")
print(df[["shuffle", "skipped", "ms_played"]].corr())

print("\nR²:", modelo.rsquared)

rmse = np.sqrt(mean_squared_error(y, predicciones))
print("El RMSE ejemplo 1 es:", rmse)

print("\n")
print(modelo.summary())

print("\n *** ETAPA O FASE 6 Diagnosticar")

plt.figure()
plt.scatter(predicciones, residuales, color='steelblue')
plt.axhline(y=0, color='red', linestyle='--')
plt.xlabel("Valores predichos")
plt.ylabel("Residuales")
plt.title("Paso 18 -  Residuos vs Predichos")
plt.show()

dw = durbin_watson(residuales)
print("\nPaso 19 - Durbin-Watson:", dw)
if dw >= 1.5 and dw <= 2.5:
    print("Los residuos son independientes, el supuesto se cumple")
else:
    print("Los reisudos no son independientes, el supuesto falla")

bp_test = het_breuschpagan(residuales, X_const)
print("\nPaso 20 - P-value Breusch-Pagan", bp_test[1])
if bp_test[1] > 0.05:
    print("Hay homocedasticidad, el supuesto se cumple")
else:
    print("Hay heterocedasticidad, el supuesto falla")

plt.figure()
stats.probplot(residuales, dist="norm", plot=plt)
plt.title("Paso 21 - QQ-plot de residuales")
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].scatter(predicciones, residuales, color='steelblue', alpha=0.3, s=10)
axes[0, 0].axhline(y=0, color='red', linestyle='--')
axes[0, 0].set_xlabel("Valores predichos (ms_played)")
axes[0, 0].set_ylabel("Residuales")
axes[0, 0].set_title("Paso 18 - Residuos vs Predichos")

stats.probplot(residuales, dist="norm", plot=axes[0, 1])
axes[0, 1].set_title("Paso 21 - QQ-plot de residuales")

axes[1, 0].hist(residuales, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
axes[1, 0].set_xlabel("Residuales")
axes[1, 0].set_ylabel("Frecuencia")
axes[1, 0].set_title("Distribucion de residuales")

axes[1, 1].scatter(y, predicciones, color='mediumseagreen', alpha=0.3, s=10)
axes[1, 1].plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--')
axes[1, 1].set_xlabel("ms_played real")
axes[1, 1].set_ylabel("ms_played predicho")
axes[1, 1].set_title("Real vs Predicho")

plt.tight_layout()
plt.show()