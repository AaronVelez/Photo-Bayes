# PhotoBayes

Desarrollo inicial para la inferencia bayesiana de parámetros fotosintéticos.
Esta versión, en la rama `reporte-papiit_2026`, documenta el avance de desarrollo
para el proyecto PAPIIT:

**Título:** Evaluación de la variabilidad genética de parámetros fotosintéticos en trigo usando estadística bayesiana para contribuir al mejoramiento genético del rendimiento.

**Código PAPIIT:** IN221126.

## Autores

En orden alfabético del primer apellido:

- Antonio Capella Kort
- J. Andres Christen
- Uriel G. Pérez-Guerrero
- Uriel M. Valenzuela-Zavala
- Aarón I. Vélez-Ramírez

## Resumen

PhotoBayes permite estimar parámetros de modelos de fotosíntesis a partir de
mediciones experimentales y cuantificar su incertidumbre mediante distribuciones
posteriores. Implementa inferencia por Monte Carlo vía cadenas de Markov (MCMC)
con el algoritmo t-walk, distribuciones previas uniformes independientes y un
modelo de error normal para las observaciones.

El repositorio incluye modelos de fotosíntesis C3 basados en
Farquhar–von Caemmerer–Berry (FvCB), herramientas de visualización y generación
de datos sintéticos con parámetros conocidos. Estas herramientas constituyen
una base metodológica para el proyecto; los ejemplos incluidos ilustran el uso
del software y no presentan todavía resultados de variabilidad genética en trigo.

## Contenido del repositorio

| Archivo o carpeta | Descripción |
| --- | --- |
| `PhotoBayes.py` | Núcleo de inferencia: clase base de modelos, distribuciones previas, verosimilitud, muestreo MCMC, simulación de observaciones y gráficas. Se importa desde un script de análisis. |
| `PHB_FvCB.py` | Define el modelo `FvCB3` y la variante `GEX_014`, que incorpora la respuesta del transporte de electrones a la luz y la respuesta térmica de parámetros cinéticos. Incluye `AnalyzePlantClassic`, que integra inferencia y gráficas, y un ejemplo ejecutable al final del archivo. |
| `ReadData.py` | Lee y adapta datos mediante `ReadUriel` y `ReadCinvestav`. Incluye cambios de nombres de columnas y, según el lector, filtros y conversiones de unidades. |
| `Data/` | Contiene 13 archivos CSV: siete identificados por planta (`P...`), cuatro de jitomate (`Jitomate_Q...`), un subconjunto de jitomate y `CINVESTAV_1.csv`. Sus columnas y formatos varían; incluyen mediciones de asimilación, CO₂, luz, oxígeno y, en algunos archivos, fluorescencia o temperatura. |

## Ejemplo mínimo: inferencia con datos reales

Ejecutar los ejemplos desde la raíz del repositorio, en un entorno con `numpy`,
`scipy`, `pandas`, `matplotlib`, `seaborn`, `pytwalk` y el módulo `pyplotfuncmc`
disponibles. Esta versión no incluye un archivo de entorno o dependencias.

- **`pytwalk`:** descargar la implementación para Python desde la
  [página oficial de t-walk en CIMAT](https://www.cimat.mx/~jac/twalk/), que
  incluye las instrucciones de instalación y un tutorial con ejemplos de uso.
- **`pyplotfuncmc`:** módulo auxiliar no incluido en este repositorio.
  `PHB_FvCB.py` importa su función `PlotSolnsMC` al cargar el archivo, por lo
  que actualmente debe estar disponible incluso para ejecutar los ejemplos
  mínimos. La función se usa en `PlotResult` para dibujar las bandas de
  cuantiles y la mediana de curvas generadas con muestras de parámetros;
  no interviene en el cálculo de la inferencia ni en la simulación de datos.

El ejemplo carga la planta `P11L7C` y estima seis parámetros del modelo `GEX_014`.
`ReadUriel` conserva las observaciones con CO₂ corregido entre 0 y 1500 y oxígeno
mayor que 36 mmol mol⁻¹. Se fija la temperatura en 25 °C y se usa la columna
`Error` como desviación estándar del error normal, sin reescalarla.

Los dos ejemplos ajustan únicamente la asimilación de CO₂ (`A`), seleccionando
las columnas necesarias. Esto también evita incorporar a la inferencia sintética
la fluorescencia (`Phi2`), para la cual `SimData` usa actualmente la misma
desviación estándar que para `A`, aunque las variables tienen escalas diferentes.

```python
import matplotlib.pyplot as plt
import ReadData
from PhotoBayes import PhotoBayes
from PHB_FvCB import GEX_014

# Sustituir en memoria la ruta local original de ReadData.py.
ReadData.path = "Data/"
data = ReadData.ReadUriel("P11L7C")
data = data[["A", "C", "O", "Qin", "Error"]].copy()

model = GEX_014(par=["Vmax", "Rd", "al", "th", "Jmax", "Tp"])
phb = PhotoBayes(data, model=model, T_ref=25)

burn_in = 50_000
phb.RunMCMC(T=600_000, burn_in=burn_in, fnam="mcmc_real.csv")

# Columnas de parámetros en el orden de model.par; excluir la energía final.
posterior = phb.ptw.Output[burn_in:, :-1]
print(dict(zip(model.par, posterior.mean(axis=0))))

phb.PlotAllPost(burn_in=burn_in)
plt.show()
```

`Vmax`, `Rd`, `al`, `th`, `Jmax` y `Tp` representan, respectivamente, la capacidad
máxima de carboxilación, respiración, pendiente inicial de la respuesta del
transporte de electrones a la luz, curvatura de esa respuesta, transporte máximo
de electrones y utilización de triosas fosfato.

El archivo `mcmc_real.csv` guarda la salida de MCMC. Las iteraciones y el periodo
inicial descartado (`burn_in`) son valores ilustrativos; la suficiencia del
muestreo debe evaluarse con los diagnósticos de la cadena.

## Ejemplo mínimo: inferencia con datos simulados

Este ejemplo es independiente del anterior. Reutiliza las condiciones de CO₂,
luz y oxígeno de una planta como diseño experimental, fija la temperatura en
25 °C y genera nuevas observaciones de `A` con parámetros conocidos. Se fija una
desviación estándar de 1 para el ruido de asimilación, tanto al simular como al
ajustar el modelo.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ReadData
from PhotoBayes import PhotoBayes
from PHB_FvCB import GEX_014

np.random.seed(2026)
ReadData.path = "Data/"
data = ReadData.ReadUriel("P11L7C")
data = data[["A", "C", "O", "Qin"]].copy()
data["Error"] = 1.0

model = GEX_014(par=["Vmax", "Rd", "al", "th", "Jmax", "Tp"])
phb = PhotoBayes(data, model=model, T_ref=25)

# Valores elegidos, en el mismo orden que model.par.
x_true = np.array([100.0, 1.0, 0.35, 0.85, 200.0, 10.0])
A_sim, Phi2_sim, x_true = phb.SimData(x=x_true)
phb.SetData(A_sim, Phi2_sim, true_x=x_true)
# Como data no contiene Phi2, la inferencia utiliza únicamente A_sim.

# Recuperar y guardar las observaciones usadas en la inferencia.
# SetData actualiza phb, pero no modifica el DataFrame original.
data_sim = data.copy()
data_sim["A"] = A_sim
data_sim["T"] = phb.T
data_sim.to_csv("datos_simulados.csv", index=False)
pd.Series(x_true, index=model.par, name="valor").rename_axis(
    "parametro"
).to_csv("parametros_simulados.csv")

burn_in = 50_000
phb.RunMCMC(T=600_000, burn_in=burn_in, fnam="mcmc_simulada.csv")
posterior = phb.ptw.Output[burn_in:, :-1]
print(dict(zip(model.par, posterior.mean(axis=0))))

# Las líneas negras indican los valores verdaderos de los parámetros.
phb.PlotAllPost(burn_in=burn_in)
plt.show()

# Recuperar posteriormente las observaciones desde el archivo guardado.
recuperados = pd.read_csv("datos_simulados.csv")
```

`data_sim` contiene los datos sintéticos en memoria y `datos_simulados.csv`
conserva las observaciones de `A`, las condiciones experimentales y su error.
`parametros_simulados.csv` registra los valores usados para generarlas;
`mcmc_simulada.csv` contiene el resultado de la inferencia. `Phi2_sim` también
queda disponible en memoria, pero no se ajusta ni se incluye en el CSV de este
ejemplo.

Al omitir `x` en `SimData`, se usan los valores `ref_val` de `model.var_info`.
Igualmente, `AnalyzePlantClassic(..., SimulateData=True)` usa esos valores de
referencia; la llamada explícita a `SimData(x=x_true)` permite elegirlos como en
el ejemplo. Para obtener predicciones sin ruido se puede usar
`model.Eval(phb.C, phb.I, phb.O, phb.T, x_true)`.
