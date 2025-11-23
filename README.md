# Proyecto Final: Clasificación de Especies de Iris
Universidad de la Costa – Minería de Datos
Docente: José Escorcia-Gutiérrez, Ph.D.
Proyecto Final – Clasificación de Especies de Iris

Integrantes del grupo:

- Arnoold Barbosa
- Edinson Serna
- Juan D. Salas

Descripción del proyecto:
Este proyecto desarrolla una aplicación interactiva usando Streamlit para clasificar flores del dataset Iris en una de tres especies:

* Iris-setosa
* Iris-versicolor
* Iris-virginica

El proyecto implementa todo el pipeline de Minería de Datos aprendido durante el semestre:
EDA → Preprocesamiento → Entrenamiento → Evaluación → Dashboard interactivo.

Objetivo general:
Desarrollar un sistema de clasificación capaz de predecir la especie de una flor a partir de sus características morfológicas y presentarlo en un dashboard interactivo.

Características del dataset:
El dataset Iris contiene 150 muestras, cada una con 4 características numéricas:

- Longitud del sépalo (cm)
- Ancho del sépalo (cm)
- Longitud del pétalo (cm)
- Ancho del pétalo (cm)

Variable objetivo: Especie (0 = setosa, 1 = versicolor, 2 = virginica).

Librerías utilizadas:

- streamlit
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- plotly
- joblib

Instalación:
pip install -r requirements.txt

Ejecución:
streamlit run Proyecto.py

Workflow del proyecto:
1. Análisis Exploratorio (EDA)

- Revisión de datos
- Histogramas
- Boxplots por especie
- Matriz de correlación
- Pairplot

2. Preprocesamiento

- Selección de características
- Mapeo de etiquetas
- División train/test (80/20)
- No se requirió normalización

3. Entrenamiento
Modelo elegido:
Random Forest Classifier

4. Evaluación
Métricas calculadas:

Accuracy

Precision (macro)

Recall (macro)

F1-score (macro)

Matriz de confusión

Dashboard en Streamlit
Sección EDA
Histogramas

Boxplots

Matriz de correlación

Pairplot

Vista previa del dataset

Sección Modelo y Predicción:
Métricas del modelo

Matriz de confusión

Formulario para ingresar valores:

Sepal Length

Sepal Width

Petal Length

Petal Width

Predicción de la especie en tiempo real

Gráfico 3D interactivo con:

Los 150 puntos del dataset

La nueva muestra resaltada en rojo

Estructura del repositorio:
├── Proyecto.py
├── requirements.txt
└── README.md

Conclusión:
Este proyecto integra los conceptos centrales del curso de Minería de Datos y permite visualizar, analizar y clasificar muestras del dataset Iris mediante un dashboard interactivo construido con Streamlit.
