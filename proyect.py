import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

st.set_page_config(page_title="Clasificación de Iris", layout="wide")

st.title("Clasificador de Especies de Iris")
st.markdown("""
Este dashboard interactivo presenta un proyecto de **Minería de Datos** para la clasificación de flores *Iris*. 
Utilizamos el famoso conjunto de datos Iris, que contiene 150 muestras de flores de iris con 4 características numéricas:
- Longitud y ancho del sépalo (cm)
- Longitud y ancho del pétalo (cm)

Cada muestra pertenece a una de **3 especies** de iris: *setosa*, *versicolor* o *virginica*.  
El objetivo es entrenar un modelo de clasificación capaz de predecir la especie de una flor a partir de sus medidas, 
y visualizar tanto el análisis de datos como las predicciones en este dashboard.
""")

iris = load_iris(as_frame=True)
df = iris.frame.copy()

df = df.rename(columns={
    'sepal length (cm)': 'Longitud Sépalo (cm)',
    'sepal width (cm)': 'Ancho Sépalo (cm)',
    'petal length (cm)': 'Longitud Pétalo (cm)',
    'petal width (cm)': 'Ancho Pétalo (cm)',
    'target': 'Especie'
})

species_map = {idx: name for idx, name in enumerate(iris.target_names)}
df['Nombre Especie'] = df['Especie'].map(species_map)

assert df.isnull().sum().sum() == 0, "Existen valores nulos en los datos!"

X = df.iloc[:, :4]
y = df['Especie']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')
conf_mat = confusion_matrix(y_test, y_pred)

joblib.dump(modelo, 'modelo_random_forest_iris.pkl')


tab1, tab2 = st.tabs(["Análisis Exploratorio de Datos", "Modelo y Predicción"])

with tab1:
    st.subheader("Información General del Dataset")
    num_samples = df.shape[0]
    num_features = 4
    st.write(f"**Número de muestras:** {num_samples}")
    st.write(f"**Número de características:** {num_features} (todas numéricas contínuas)")
    st.write("**Clases de especies:** 3 (Iris setosa, Iris versicolor, Iris virginica)")
    st.write("**Distribución de muestras por especie:**")
    dist_clases = df['Nombre Especie'].value_counts()
    st.dataframe(dist_clases.rename_axis("Especie").to_frame("Cantidad"), use_container_width=True)
    st.write("**Vista de las primeras 5 muestras del dataset:**")
    st.dataframe(df.head(), use_container_width=True)
    
    st.subheader("Histogramas de Características")
    fig_hist, axs = plt.subplots(2, 2, figsize=(10, 8))
    features = ['Longitud Sépalo (cm)', 'Ancho Sépalo (cm)', 'Longitud Pétalo (cm)', 'Ancho Pétalo (cm)']
    for ax, feature in zip(axs.flatten(), features):
        ax.hist(df[feature], bins=15, color='#69b3a2', edgecolor='black')
        ax.set_title(f"{feature}")
        ax.set_xlabel("")
        ax.set_ylabel("Frecuencia")
    fig_hist.tight_layout()
    st.pyplot(fig_hist)
    st.caption("Distribución de cada característica numérica (histogramas).")
    
    st.subheader("Boxplots por Especie")
    fig_box, axs_box = plt.subplots(2, 2, figsize=(10, 8))
    for ax, feature in zip(axs_box.flatten(), features):
        sns.boxplot(x='Nombre Especie', y=feature, data=df, ax=ax, palette="pastel")
        ax.set_title(f"{feature} según especie")
        ax.set_xlabel("Especie")
        ax.set_ylabel(feature)
    fig_box.tight_layout()
    st.pyplot(fig_box)
    st.caption("Distribución de las características separadas por especie (gráficos de cajas).")
    
    st.subheader("Matriz de Correlación")
    corr_matrix = df[features].corr()
    fig_corr, ax_corr = plt.subplots(figsize=(5, 4))
    sns.heatmap(corr_matrix, annot=True, cmap="YlGnBu", ax=ax_corr)
    ax_corr.set_title("Matriz de Correlación entre características")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    fig_corr.tight_layout()
    st.pyplot(fig_corr)
    st.caption("Matriz de correlación (coeficiente de Pearson) entre las 4 características numéricas.")
    
    st.subheader("Matriz de Dispersión (Pairplot)")
    pairplot_fig = sns.pairplot(df[features + ['Nombre Especie']], hue='Nombre Especie', height=2.0)
    st.pyplot(pairplot_fig.fig)
    st.caption("Gráfica de dispersión entre cada par de características, diferenciando las especies por color (Seaborn pairplot).")


with tab2:
    st.subheader("Métricas de Desempeño del Modelo")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy*100:.2f}%")
    col2.metric("Precision (macro)", f"{precision*100:.2f}%")
    col3.metric("Recall (macro)", f"{recall*100:.2f}%")
    col4.metric("F1-score (macro)", f"{f1*100:.2f}%")
    st.caption("**Nota:** Para problemas multiclase, Precision, Recall y F1-score se calculan aquí como promedio macro de las 3 clases.")
    
    st.write("**Matriz de Confusión (Test)**")
    fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap="Blues", cbar=False,
                xticklabels=list(species_map.values()), yticklabels=list(species_map.values()), ax=ax_cm)
    ax_cm.set_xlabel("Predicción")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title("Matriz de confusión")
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    
    st.subheader("Predicción de Nueva Muestra")
    st.write("Ingrese las características de la flor a continuación para predecir su especie:")
    colA, colB = st.columns(2)
    with colA:
        sl = st.number_input("Longitud de sépalo (cm)", min_value=0.0, max_value=10.0, value=5.8, step=0.1)
        sw = st.number_input("Ancho de sépalo (cm)", min_value=0.0, max_value=10.0, value=3.0, step=0.1)
    with colB:
        pl = st.number_input("Longitud de pétalo (cm)", min_value=0.0, max_value=10.0, value=3.7, step=0.1)
        pw = st.number_input("Ancho de pétalo (cm)", min_value=0.0, max_value=10.0, value=1.2, step=0.1)
    if st.button("Predecir"):
        nueva_muestra = np.array([[sl, sw, pl, pw]])
        clase_predicha = modelo.predict(nueva_muestra)[0]
        nombre_predicho = species_map[int(clase_predicha)]
        st.success(f"**Especie predicha:** {nombre_predicho.capitalize()}")
        
        st.write("**Visualización 3D de la muestra nueva en relación al dataset**")
        fig3d = px.scatter_3d(
            df, x="Longitud Sépalo (cm)", y="Ancho Sépalo (cm)", z="Longitud Pétalo (cm)",
            color='Nombre Especie', symbol='Nombre Especie',
            title="Distribución de especies en 3D (ejes: Long. Sépalo, Ancho Sépalo, Long. Pétalo)"
        )
        fig3d.add_trace(go.Scatter3d(x=[sl], y=[sw], z=[pl], mode='markers',
                                     marker=dict(color='red', size=8, symbol='diamond'),
                                     name='🌟 Nueva muestra'))
        st.plotly_chart(fig3d, use_container_width=True)
        st.caption("En el gráfico 3D, la nueva muestra ingresada está marcada en **rojo** (🌟) para ver su posición relativa a las flores del conjunto de datos.")
