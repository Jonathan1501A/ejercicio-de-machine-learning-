    
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn import datasets



def preparar_datos(df):
    """Escala los datos y devuelve solo columnas numéricas."""
    X = df.select_dtypes(include=[np.number]).fillna(df.mean())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled

def ejecutar_kmeans(X, nombre_dataset):
    """Ejecuta K-Means con k=2,4,5 y guarda los gráficos."""
    resultados = {}

   
    os.makedirs("imagenes", exist_ok=True)

    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    for k in [2, 4, 5]:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas = kmeans.fit_predict(X)

        sil_score = silhouette_score(X, etiquetas)
        resultados[k] = sil_score

        plt.figure(figsize=(6,5))
        plt.scatter(X_pca[:,0], X_pca[:,1], c=etiquetas, cmap='viridis', s=40)
        plt.title(f"{nombre_dataset.upper()} - K={k} (Silhouette={sil_score:.4f})")
        plt.xlabel("Componente principal 1")
        plt.ylabel("Componente principal 2")
        plt.tight_layout()

        ruta = f"imagenes/{nombre_dataset}_k{k}.png"
        plt.savefig(ruta)
        plt.close()
        print(f"Imagen guardada: {ruta}")

    return resultados

iris = datasets.load_iris(as_frame=True)
X_iris = preparar_datos(iris.frame)
resultados_iris = ejecutar_kmeans(X_iris, "iris")



wine = datasets.load_wine(as_frame=True)
X_wine = preparar_datos(wine.frame)
resultados_wine = ejecutar_kmeans(X_wine, "wine")


print("\n=== RESULTADOS DE SILHOUETTE SCORE ===")

print("\nDataset: IRIS")
for k, score in resultados_iris.items():
    print(f"k = {k} -> Silhouette Score: {score:.4f}")

print("\nDataset: WINE")
for k, score in resultados_wine.items():
    print(f"k = {k} -> Silhouette Score: {score:.4f}")

mejor_iris = max(resultados_iris, key=resultados_iris.get)
mejor_wine = max(resultados_wine, key=resultados_wine.get)

print("\n=== CONCLUSIONES ===")
print(f"Para el dataset IRIS, el mejor número de clústeres es k = {mejor_iris}, "
      f"con un Silhouette Score de {resultados_iris[mejor_iris]:.4f}")

print(f"Para el dataset WINE, el mejor número de clústeres es k = {mejor_wine}, "
      f"con un Silhouette Score de {resultados_wine[mejor_wine]:.4f}")

print("\nSe generaron las imágenes en la carpeta 'imagenes/'.")
