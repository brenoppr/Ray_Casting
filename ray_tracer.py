# Como compilar e executar:
# 1. Certifique-se de ter Python 3 instalado.
# 2. Instale as bibliotecas necessárias executando no seu terminal:
#    pip install numpy Pillow
# 3. Execute o script a partir do terminal:
#    python ray_tracer.py
#
# O script irá gerar quatro arquivos de imagem no mesmo diretório:
# - spheres_scene_1.png (múltiplas esferas com reflexão)
# - spheres_scene_2.png (uma esfera de "vidro" com refração)
# - torus_scene_1.png (um toro metálico reflexivo)
# - torus_scene_2.png (um toro e uma esfera, mostrando interações)
# 
# Se quiser customizar as cenas (esferas, toros, luzes, materiais), você pode modificar as funções `create_scene_spheres_1`, `create_scene_spheres_2`, `create_scene_torus_1` e `create_scene_torus_2`, presentes a partir da linha 306.

import numpy as np
from PIL import Image
import math

# --- ESTRUTURAS DE DADOS E CLASSES ---

class Vector:
    """Classe para operações com vetores 3D usando numpy."""
    @staticmethod
    def create(*args):
        return np.array(args, dtype=float)

    @staticmethod
    def dot(v1, v2):
        return np.dot(v1, v2)

    @staticmethod
    def cross(v1, v2):
        return np.cross(v1, v2)

    @staticmethod
    def normalize(v):
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    @staticmethod
    def reflect(direction, normal):
        return direction - 2 * Vector.dot(direction, normal) * normal

class Color:
    """Classe para representar cores RGB."""
    @staticmethod
    def create(r, g, b):
        return np.array([r, g, b], dtype=float)

class Material:
    """Classe para definir as propriedades de um material."""
    def __init__(self, color=Color.create(1, 1, 1), ambient=0.1, diffuse=0.9, specular=0.9, shininess=200, reflection=0.0, transparency=0.0, ref_index=1.0):
        self.color = color
        self.ambient = ambient
        self.diffuse = diffuse
        self.specular = specular
        self.shininess = shininess
        self.reflection = reflection
        self.transparency = transparency
        self.refractive_index = ref_index

class Light:
    """Classe para representar uma fonte de luz pontual."""
    def __init__(self, position, color=Color.create(1, 1, 1)):
        self.position = position
        self.color = color

# --- OBJETOS DA CENA ---

class SceneObject:
    """Classe base para objetos na cena."""
    def __init__(self, material):
        self.material = material

    def intersect(self, ray_origin, ray_direction):
        raise NotImplementedError

class Sphere(SceneObject):
    """Representa uma esfera na cena."""
    def __init__(self, center, radius, material):
        super().__init__(material)
        self.center = center
        self.radius = radius

    def intersect(self, ray_origin, ray_direction):
        oc = ray_origin - self.center
        a = Vector.dot(ray_direction, ray_direction)
        b = 2.0 * Vector.dot(oc, ray_direction)
        c = Vector.dot(oc, oc) - self.radius * self.radius
        discriminant = b*b - 4*a*c
        if discriminant < 0:
            return None, None
        
        t1 = (-b - math.sqrt(discriminant)) / (2.0 * a)
        t2 = (-b + math.sqrt(discriminant)) / (2.0 * a)

        if t1 > 1e-4:
            return t1, self
        if t2 > 1e-4:
            return t2, self
        return None, None

    def normal_at(self, point):
        return Vector.normalize(point - self.center)

class Torus(SceneObject):
    """Representa um toro na cena."""
    def __init__(self, center, major_radius, minor_radius, material):
        super().__init__(material)
        self.center = center
        self.major_radius = major_radius # R
        self.minor_radius = minor_radius # r

    def intersect(self, ray_origin, ray_direction):
        # Move o raio para o espaço do objeto (toro na origem)
        ro = ray_origin - self.center
        rd = ray_direction

        # Coeficientes da equação de quarto grau (At^4 + Bt^3 + Ct^2 + Dt + E = 0)
        # Baseado na derivação de http://blog.marcinchwedczuk.pl/ray-tracing-torus
        sum_d_sq = Vector.dot(rd, rd)
        e = Vector.dot(ro, ro) - self.minor_radius*self.minor_radius - self.major_radius*self.major_radius
        f = Vector.dot(ro, rd)
        four_a_sq = 4 * self.major_radius * self.major_radius

        A = sum_d_sq * sum_d_sq
        B = 4 * sum_d_sq * f
        C = 2 * sum_d_sq * e + 4 * f * f + four_a_sq * rd[1] * rd[1]
        D = 4 * f * e + 2 * four_a_sq * ro[1] * rd[1]
        E = e * e - four_a_sq * (self.minor_radius*self.minor_radius - ro[1]*ro[1])

        coeffs = [A, B, C, D, E]
        roots = np.roots(coeffs)
        
        real_roots = [root.real for root in roots if np.isreal(root) and root.real > 1e-4]

        if not real_roots:
            return None, None
        
        min_t = min(real_roots)
        return min_t, self

    def normal_at(self, point):
        # Move o ponto para o espaço do objeto
        p = point - self.center
        
        param_squared = self.major_radius * self.major_radius + self.minor_radius * self.minor_radius
        
        # Fórmula da normal para um toro na origem alinhado com Y
        alpha = p[0]*p[0] + p[1]*p[1] + p[2]*p[2] - param_squared
        
        nx = 4 * p[0] * alpha
        ny = 4 * p[1] * (alpha + 2 * self.major_radius * self.major_radius)
        nz = 4 * p[2] * alpha
        
        return Vector.normalize(Vector.create(nx, ny, nz))

class Plane(SceneObject):
    """Representa um plano infinito (usado para o chão)."""
    def __init__(self, point, normal, material):
        super().__init__(material)
        self.point = point
        self.normal = Vector.normalize(normal)

    def intersect(self, ray_origin, ray_direction):
        denom = Vector.dot(ray_direction, self.normal)
        if abs(denom) > 1e-6:
            t = Vector.dot(self.point - ray_origin, self.normal) / denom
            if t > 1e-4:
                return t, self
        return None, None

    def normal_at(self, point):
        return self.normal

# --- ALGORITMO DE RAY TRACING ---

def find_nearest_object(ray_origin, ray_direction, scene):
    """Encontra o objeto mais próximo interceptado pelo raio."""
    min_dist = float('inf')
    nearest_obj = None
    for obj in scene:
        dist, obj_hit = obj.intersect(ray_origin, ray_direction)
        if dist and dist < min_dist:
            min_dist = dist
            nearest_obj = obj_hit
    return min_dist if nearest_obj else None, nearest_obj

def get_color(obj, point, scene, lights):
    """Calcula a cor no ponto de interseção usando o modelo de Phong."""
    final_color = Color.create(0, 0, 0)
    mat = obj.material
    normal = obj.normal_at(point)
    
    # Aplica checkerboard se for plano
    if isinstance(obj, Plane):
        checker_scale = 1.0
        if int((point[0] / checker_scale) + 1000) % 2 == int((point[2] / checker_scale) + 1000) % 2:
            mat_color = mat.color
        else:
            mat_color = Color.create(0, 0, 0)  # Preto
    else:
        mat_color = mat.color

    # Componente ambiente
    final_color += mat_color * mat.ambient


    for light in lights:
        light_dir = Vector.normalize(light.position - point)
        
        # Sombras (Shadow feeler)
        shadow_origin = point + normal * 1e-4
        dist_to_light = np.linalg.norm(light.position - shadow_origin)
        shadow_dist, shadow_obj = find_nearest_object(shadow_origin, light_dir, scene)
        
        in_shadow = shadow_dist is not None and shadow_dist < dist_to_light
        if in_shadow:
            continue

        # Componente difusa
        diffuse_intensity = max(0, Vector.dot(normal, light_dir))
        final_color += mat_color * mat.diffuse * diffuse_intensity * light.color

        # Componente especular
        view_dir = Vector.normalize(camera_pos - point)
        reflect_dir = Vector.reflect(-light_dir, normal)
        specular_intensity = max(0, Vector.dot(view_dir, reflect_dir)) ** mat.shininess
        final_color += light.color * mat.specular * specular_intensity

    return final_color

def refract(ray_dir, normal, n1, n2):
    """Calcula o vetor de refração usando a Lei de Snell."""
    cos_i = -Vector.dot(normal, ray_dir)
    eta = n1 / n2
    k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    if k < 0:
        return None # Reflexão interna total
    cos_t = math.sqrt(k)
    return eta * ray_dir + (eta * cos_i - cos_t) * normal

def ray_trace(ray_origin, ray_direction, scene, lights, max_depth):
    """Função principal e recursiva do Ray Tracing."""
    if max_depth == 0:
        return background_color

    dist, obj = find_nearest_object(ray_origin, ray_direction, scene)

    if not obj:
        return background_color

    intersection_point = ray_origin + ray_direction * dist
    normal = obj.normal_at(intersection_point)
    mat = obj.material

    # Iluminação local (Phong)
    local_color = get_color(obj, intersection_point, scene, lights)

    # Cor final começa com a cor local
    final_color = local_color

    # Computações Recursivas
    # Reflexão
    if mat.reflection > 0:
        reflect_dir = Vector.reflect(ray_direction, normal)
        reflect_origin = intersection_point + normal * 1e-4
        reflected_color = ray_trace(reflect_origin, reflect_dir, scene, lights, max_depth - 1)
        final_color += reflected_color * mat.reflection

    # Refração/Transparência
    if mat.transparency > 0:
        n1, n2 = 1.0, mat.refractive_index # Ar para objeto
        
        # Verifica se o raio está saindo do objeto
        if Vector.dot(ray_direction, normal) > 0:
            normal = -normal
            n1, n2 = mat.refractive_index, 1.0 # Objeto para ar

        refract_dir = refract(ray_direction, normal, n1, n2)
        if refract_dir is not None:
            refract_origin = intersection_point - normal * 1e-4
            refracted_color = ray_trace(refract_origin, refract_dir, scene, lights, max_depth - 1)
            final_color += refracted_color * mat.transparency

    return final_color

# --- CONFIGURAÇÃO DA CENA E RENDERIZAÇÃO ---

WIDTH, HEIGHT = 800, 600
MAX_DEPTH = 4
camera_pos = Vector.create(0, 1.5, -4)
background_color = Color.create(0.2, 0.7, 0.8) # Céu azul

# Materiais
mat_red = Material(Color.create(1, 0, 0), reflection=0.2)
mat_green = Material(Color.create(0, 1, 0), reflection=0.4)
mat_blue = Material(Color.create(0, 0, 1), reflection=0.1)
mat_glass = Material(Color.create(0.95, 0.95, 1.0), ambient=0.05, diffuse=0.1, specular=0.2, shininess=100, reflection=0.1, transparency=0.9, ref_index=1.5)
mat_mirror = Material(Color.create(0.9, 0.9, 0.9), reflection=0.9)
mat_gold = Material(Color.create(1.0, 0.84, 0.0), ambient=0.2, diffuse=0.8, specular=1.0, shininess=500, reflection=0.6)
mat_checker = Material(Color.create(1, 1, 1), ambient=0.2, diffuse=0.8, reflection=0.2)

# Cenas
def create_scene_spheres_1():
    lights = [Light(Vector.create(-5, 5, -5)), Light(Vector.create(5, 10, -2))]
    scene = [
        Sphere(Vector.create(-1.5, 0.5, 0), 0.5, mat_red),
        Sphere(Vector.create(0, 0.5, 0), 0.5, mat_mirror),
        Sphere(Vector.create(1.5, 0.5, 0), 0.5, mat_green),
        Plane(Vector.create(0, 0, 0), Vector.create(0, 1, 0), mat_checker) # Chão
    ]
    return scene, lights

def create_scene_spheres_2():
    lights = [Light(Vector.create(0, 10, -10))]
    scene = [
        Sphere(Vector.create(0, 1, 0), 1, mat_glass), # Esfera de vidro
        Sphere(Vector.create(-2.5, 0.5, 1), 0.5, mat_red),
        Plane(Vector.create(0, 0, 0), Vector.create(0, 1, 0), mat_checker)
    ]
    return scene, lights

def create_scene_torus_1():
    lights = [Light(Vector.create(-10, 10, -10))]
    scene = [
        Torus(Vector.create(0, 1, 0), 0.8, 0.3, mat_gold), # Toro dourado
        Plane(Vector.create(0, 0, 0), Vector.create(0, 1, 0), mat_checker)
    ]
    return scene, lights

def create_scene_torus_2():
    lights = [Light(Vector.create(10, 5, -5))]
    scene = [
        Torus(Vector.create(-1.2, 1, 1), 0.7, 0.2, mat_blue),
        Sphere(Vector.create(1.2, 0.7, 0), 0.7, mat_mirror),
        Plane(Vector.create(0, 0, 0), Vector.create(0, 1, 0), mat_checker)
    ]
    return scene, lights

def render(scene_creator, filename):
    """Função principal que renderiza uma cena e salva a imagem."""
    print(f"Renderizando cena para '{filename}'...")
    scene, lights = scene_creator()
    image = Image.new("RGB", (WIDTH, HEIGHT))
    
    aspect_ratio = WIDTH / HEIGHT
    fov_adjust = math.tan(math.pi/4 / 2) # Campo de visão de 90 graus

    for i in range(WIDTH):
        for j in range(HEIGHT):
            # Converte coordenadas de pixel para coordenadas de tela
            x = (2 * (i + 0.5) / WIDTH - 1) * aspect_ratio * fov_adjust
            y = (1 - 2 * (j + 0.5) / HEIGHT) * fov_adjust
            
            # Calcula a direção do raio
            ray_dir = Vector.normalize(Vector.create(x, y, 1))
            
            color = ray_trace(camera_pos, ray_dir, scene, lights, MAX_DEPTH)
            
            # Clamping da cor e conversão para 8-bit
            final_color = np.clip(color, 0, 1) * 255
            image.putpixel((i, j), tuple(final_color.astype(int)))

    image.save(filename)
    print(f"'{filename}' salvo com sucesso.")

if __name__ == "__main__":
    render(create_scene_spheres_1, "spheres_scene_1.png")
    render(create_scene_spheres_2, "spheres_scene_2.png")
    render(create_scene_torus_1, "torus_scene_1.png")
    render(create_scene_torus_2, "torus_scene_2.png")
    print("Todas as cenas foram renderizadas.")
