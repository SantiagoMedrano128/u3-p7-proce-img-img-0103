import numpy as np
import matplotlib.pyplot as plt
from funciones_frecuencia_0103 import (
    cargar_imagen, obtener_espectro, aplicar_filtro_frecuencia,
    normalizar_visualizacion, guardar_grafica
)

imagen = cargar_imagen()

# Kernel Sobel Y (detecta bordes horizontales)
sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

resultado_y = aplicar_filtro_frecuencia(imagen, sobel_y)
resultado_vis = normalizar_visualizacion(resultado_y)
espectro_filtrado = obtener_espectro(resultado_y)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(resultado_vis, cmap='gray')
axes[0].set_title('Filtro Sobel Y (Bordes Horizontales)')
axes[0].axis('off')

axes[1].imshow(espectro_filtrado, cmap='gray')
axes[1].set_title('Espectro tras Sobel Y')
axes[1].axis('off')

plt.tight_layout()
guardar_grafica(fig, "03_sobel_y_0103.png")
plt.show()