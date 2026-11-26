import matplotlib.pyplot as plt
from funciones_frecuencia_0103 import cargar_imagen, obtener_espectro, guardar_grafica

imagen = cargar_imagen()
espectro = obtener_espectro(imagen)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(imagen, cmap='gray')
axes[0].set_title('Imagen Original (data.text)')
axes[0].axis('off')

axes[1].imshow(espectro, cmap='gray')
axes[1].set_title('Espectro de Fourier (Centrado)')
axes[1].axis('off')

plt.tight_layout()
guardar_grafica(fig, "01_espectro_0103.png")
plt.show()