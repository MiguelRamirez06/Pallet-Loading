import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import numpy as np

# ======================================================
# ENTRADA: medidas de la tarima y la caja (en cm)
# ======================================================
Lp, Ap, Hp = 110, 130, 150   # Largo, Ancho, Altura de la tarima
Lc, Ac, Hc = 65, 40, 26      # Largo, Ancho, Alto de la caja

# ======================================================
# FUNCIÓN: empaquetar una sola capa con cajas (con rotación)
# - algoritmo: rectángulos libres (guillotine-like) voraz
# ======================================================
def pack_layer(Lp, Ap, Lc, Ac):
    """Empaqueta una sola capa (Lp x Ap) con cajas de tamaño Lc x Ac (permitiendo rotación 90°).
    Devuelve una lista de placements (x, y, lx, ly) en coordenadas de la tarima.
    Algoritmo: lista de rectángulos libres; para cada paso selecciona el hueco y orientación
    que deja menos área residual (heurística simple). Se escinden rectángulos por la derecha
    y por abajo y se depuran rects contenidos.
    """
    free_rects = [(0, 0, Lp, Ap)]  # (x, y, width, height)
    placements = []

    while True:
        best_score = None
        best_choice = None  # (free_idx, w, h)
        # buscar la mejor colocación entre todas las rects libres y orientaciones
        for idx, (rx, ry, rw, rh) in enumerate(free_rects):
            for (w, h) in ((Lc, Ac), (Ac, Lc)):
                if w <= rw + 1e-9 and h <= rh + 1e-9:
                    leftover = rw * rh - w * h
                    # favorecemos menor desperdicio (y en empate, mayor área del hueco)
                    score = (leftover, -rw * rh)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_choice = (idx, w, h)
        if best_choice is None:
            break
        idx, w, h = best_choice
        rx, ry, rw, rh = free_rects.pop(idx)
        # colocamos la caja en la esquina (rx, ry)
        placements.append((rx, ry, w, h))

        # generar rectángulos residuales (derecha y abajo)
        right_w = rw - w
        bottom_h = rh - h
        if right_w > 1e-9:
            free_rects.append((rx + w, ry, right_w, rh))
        if bottom_h > 1e-9:
            free_rects.append((rx, ry + h, w, bottom_h))

        # depurar: eliminar rects completamente contenidos en otros (reducción simple)
        pruned = []
        for a in free_rects:
            ax, ay, aw, ah = a
            contained = False
            for b in free_rects:
                if a is b:
                    continue
                bx, by, bw, bh = b
                if ax >= bx - 1e-9 and ay >= by - 1e-9 and ax + aw <= bx + bw + 1e-9 and ay + ah <= by + bh + 1e-9:
                    contained = True
                    break
            if not contained:
                pruned.append(a)
        free_rects = pruned

    return placements


# ======================================================
# FUNCIÓN: generar cajas acomodadas en capas (mejorada)
# - ahora usa un packer por capa que permite rotaciones mixtas
# - algoritmo: rectángulos libres (guillotine-like) voraz
# ======================================================
def generar_cajas(Lp, Ap, Hp, Lc, Ac, Hc):
    """Genera las posiciones de las cajas en capas apiladas hasta la altura Hp.
    Cada capa se empaqueta usando `pack_layer` y se permite rotación 90° por caja.
    Se coloca cada capa a la altura `z_actual` y todas las cajas usan la altura Hc.
    """
    cajas = []
    z_actual = 0
    while z_actual + Hc <= Hp:
        placements = pack_layer(Lp, Ap, Lc, Ac)
        if not placements:
            break
        for (x, y, lx, ly) in placements:
            cajas.append((x, y, z_actual, lx, ly, Hc))
        z_actual += Hc
    return cajas

# ======================================================
# FUNCIÓN: dibujar tarima y cajas con bordes definidos
# ======================================================
def dibujar_tarima_y_cajas(Lp, Ap, Hp, cajas):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_box_aspect((Lp, Ap, Hp))

    # --- Dibujar la tarima ---
    color_tarima = (0.75, 0.55, 0.3, 0.6)  # marrón madera translúcido
    tarima_vertices = np.array([
        [0, 0, 0],
        [Lp, 0, 0],
        [Lp, Ap, 0],
        [0, Ap, 0],
        [0, 0, 10],     # altura visual de la tarima
        [Lp, 0, 10],
        [Lp, Ap, 10],
        [0, Ap, 10]
    ])
    caras_tarima = [
        [tarima_vertices[j] for j in [0,1,2,3]],
        [tarima_vertices[j] for j in [4,5,6,7]],
        [tarima_vertices[j] for j in [0,1,5,4]],
        [tarima_vertices[j] for j in [2,3,7,6]],
        [tarima_vertices[j] for j in [1,2,6,5]],
        [tarima_vertices[j] for j in [0,3,7,4]]
    ]
    ax.add_collection3d(Poly3DCollection(caras_tarima, facecolors=color_tarima, edgecolors='gray', linewidths=1.2))

    # --- Dibujar las cajas ---
    for i, (x, y, z, lx, ly, lz) in enumerate(cajas):
        color = plt.cm.tab20(i % 20)
        vertices = np.array([
            [x, y, z + 10],            # se colocan sobre la tarima
            [x+lx, y, z + 10],
            [x+lx, y+ly, z + 10],
            [x, y+ly, z + 10],
            [x, y, z+lz + 10],
            [x+lx, y, z+lz + 10],
            [x+lx, y+ly, z+lz + 10],
            [x, y+ly, z+lz + 10]
        ])
        caras = [
            [vertices[j] for j in [0,1,2,3]],
            [vertices[j] for j in [4,5,6,7]],
            [vertices[j] for j in [0,1,5,4]],
            [vertices[j] for j in [2,3,7,6]],
            [vertices[j] for j in [1,2,6,5]],
            [vertices[j] for j in [0,3,7,4]]
        ]
        # Caras coloreadas
        ax.add_collection3d(Poly3DCollection(caras, facecolors=color, edgecolors='k', linewidths=1, alpha=0.65))

        # Aristas bien definidas
        edges = [
            [vertices[j] for j in [0,1]],
            [vertices[j] for j in [1,2]],
            [vertices[j] for j in [2,3]],
            [vertices[j] for j in [3,0]],
            [vertices[j] for j in [4,5]],
            [vertices[j] for j in [5,6]],
            [vertices[j] for j in [6,7]],
            [vertices[j] for j in [7,4]],
            [vertices[j] for j in [0,4]],
            [vertices[j] for j in [1,5]],
            [vertices[j] for j in [2,6]],
            [vertices[j] for j in [3,7]]
        ]
        ax.add_collection3d(Line3DCollection(edges, colors='black', linewidths=0.8))

    # --- Configuración general ---
    ax.set_xlim(0, Lp)
    ax.set_ylim(0, Ap)
    ax.set_zlim(0, Hp + 30)
    ax.set_xlabel("Largo (cm)")
    ax.set_ylabel("Ancho (cm)")
    ax.set_zlabel("Altura (cm)")
    ax.view_init(elev=25, azim=35)
    plt.title("Distribución 3D de cajas sobre la tarima", fontsize=14)
    plt.tight_layout()
    plt.show()

# ======================================================
# EJECUCIÓN
# ======================================================
cajas = generar_cajas(Lp, Ap, Hp, Lc, Ac, Hc)
print(f"✅ Cajas por cama: {len(cajas) // (Hp // Hc)}")
print(f"✅ Camas por tarima: {Hp // Hc}")
print(f"✅ Total de cajas: {len(cajas)}")
print(f"✅ Espacio utilizado: {len(cajas) * Lc * Ac * Hc / (Lp * Ap * Hp) * 100:.2f}%")
dibujar_tarima_y_cajas(Lp, Ap, Hp, cajas)
