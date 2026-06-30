import math

import taichi as ti

ti.init(arch=ti.cpu)

WIDTH = 960
HEIGHT = 720
ASPECT_RATIO = WIDTH / HEIGHT
FOV_DEGREES = 45.0
FOV_SCALE = math.tan(math.radians(FOV_DEGREES) * 0.5)
EPSILON = 1e-4
INF = 1e8

image = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))

CAMERA_POS = ti.Vector([0.0, 0.0, 5.0])
LIGHT_POS = ti.Vector([2.0, 3.0, 4.0])
LIGHT_COLOR = ti.Vector([1.0, 1.0, 1.0])
BACKGROUND_COLOR = ti.Vector([0.02, 0.15, 0.16])

SPHERE_CENTER = ti.Vector([-1.2, -0.2, 0.0])
SPHERE_RADIUS = 1.2
SPHERE_COLOR = ti.Vector([0.8, 0.1, 0.1])

CONE_APEX = ti.Vector([1.2, 1.2, 0.0])
CONE_BASE_Y = -1.4
CONE_RADIUS = 1.2
CONE_COLOR = ti.Vector([0.6, 0.2, 0.8])
CONE_AXIS = ti.Vector([0.0, -1.0, 0.0])
CONE_HEIGHT = CONE_APEX[1] - CONE_BASE_Y
CONE_TAN_THETA = CONE_RADIUS / CONE_HEIGHT
CONE_COS2 = 1.0 / (1.0 + CONE_TAN_THETA * CONE_TAN_THETA)


@ti.func
def reflect(direction, normal):
    return direction - 2.0 * direction.dot(normal) * normal


@ti.func
def intersect_sphere(ray_origin, ray_dir):
    hit = 0
    best_t = INF
    hit_point = ti.Vector([0.0, 0.0, 0.0])
    normal = ti.Vector([0.0, 0.0, 0.0])

    oc = ray_origin - SPHERE_CENTER
    a = ray_dir.dot(ray_dir)
    b = 2.0 * oc.dot(ray_dir)
    c = oc.dot(oc) - SPHERE_RADIUS * SPHERE_RADIUS
    discriminant = b * b - 4.0 * a * c

    if discriminant >= 0.0:
        sqrt_disc = ti.sqrt(discriminant)
        t0 = (-b - sqrt_disc) / (2.0 * a)
        t1 = (-b + sqrt_disc) / (2.0 * a)

        if t0 > EPSILON:
            best_t = t0
            hit = 1
        elif t1 > EPSILON:
            best_t = t1
            hit = 1

        if hit == 1:
            hit_point = ray_origin + best_t * ray_dir
            normal = (hit_point - SPHERE_CENTER).normalized()

    return hit, best_t, hit_point, normal


@ti.func
def intersect_cone(ray_origin, ray_dir):
    hit = 0
    best_t = INF
    hit_point = ti.Vector([0.0, 0.0, 0.0])
    normal = ti.Vector([0.0, 0.0, 0.0])

    co = ray_origin - CONE_APEX
    dv = ray_dir.dot(CONE_AXIS)
    cov = co.dot(CONE_AXIS)

    a = dv * dv - CONE_COS2 * ray_dir.dot(ray_dir)
    b = 2.0 * (cov * dv - CONE_COS2 * co.dot(ray_dir))
    c = cov * cov - CONE_COS2 * co.dot(co)

    if ti.abs(a) > EPSILON:
        discriminant = b * b - 4.0 * a * c
        if discriminant >= 0.0:
            sqrt_disc = ti.sqrt(discriminant)
            t0 = (-b - sqrt_disc) / (2.0 * a)
            t1 = (-b + sqrt_disc) / (2.0 * a)

            for candidate_t in ti.static([0, 1]):
                t = t0 if candidate_t == 0 else t1
                if t > EPSILON and t < best_t:
                    p = ray_origin + t * ray_dir
                    q = p - CONE_APEX
                    axis_distance = q.dot(CONE_AXIS)
                    if 0.0 <= axis_distance <= CONE_HEIGHT:
                        best_t = t
                        hit = 1
                        hit_point = p
                        normal = (CONE_COS2 * q - axis_distance * CONE_AXIS).normalized()

    if ti.abs(ray_dir[1]) > EPSILON:
        t_base = (CONE_BASE_Y - ray_origin[1]) / ray_dir[1]
        if t_base > EPSILON and t_base < best_t:
            p_base = ray_origin + t_base * ray_dir
            dx = p_base[0] - CONE_APEX[0]
            dz = p_base[2] - CONE_APEX[2]
            if dx * dx + dz * dz <= CONE_RADIUS * CONE_RADIUS:
                best_t = t_base
                hit = 1
                hit_point = p_base
                normal = ti.Vector([0.0, -1.0, 0.0])

    return hit, best_t, hit_point, normal


@ti.func
def phong_shading(hit_point, normal, object_color, ka, kd, ks, shininess):
    light_dir = (LIGHT_POS - hit_point).normalized()
    view_dir = (CAMERA_POS - hit_point).normalized()
    reflection_dir = reflect(-light_dir, normal).normalized()

    ambient = ka * LIGHT_COLOR * object_color
    diffuse_strength = ti.max(0.0, normal.dot(light_dir))
    diffuse = kd * diffuse_strength * LIGHT_COLOR * object_color

    specular_strength = 0.0
    if diffuse_strength > 0.0:
        specular_strength = ti.pow(ti.max(0.0, reflection_dir.dot(view_dir)), shininess)
    specular = ks * specular_strength * LIGHT_COLOR

    return ti.math.clamp(ambient + diffuse + specular, 0.0, 1.0)


@ti.kernel
def render(ka: ti.f32, kd: ti.f32, ks: ti.f32, shininess: ti.f32):
    for x, y in image:
        u = ((x + 0.5) / WIDTH) * 2.0 - 1.0
        v = ((y + 0.5) / HEIGHT) * 2.0 - 1.0
        ray_dir = ti.Vector([u * ASPECT_RATIO * FOV_SCALE, v * FOV_SCALE, -1.0]).normalized()

        final_color = BACKGROUND_COLOR
        closest_t = INF

        sphere_hit, sphere_t, sphere_point, sphere_normal = intersect_sphere(CAMERA_POS, ray_dir)
        if sphere_hit == 1 and sphere_t < closest_t:
            closest_t = sphere_t
            final_color = phong_shading(sphere_point, sphere_normal, SPHERE_COLOR, ka, kd, ks, shininess)

        cone_hit, cone_t, cone_point, cone_normal = intersect_cone(CAMERA_POS, ray_dir)
        if cone_hit == 1 and cone_t < closest_t:
            closest_t = cone_t
            final_color = phong_shading(cone_point, cone_normal, CONE_COLOR, ka, kd, ks, shininess)

        image[x, y] = final_color


def main():
    window = ti.ui.Window("Experiment 4: Ambient, Diffuse, Specular", (WIDTH, HEIGHT))
    canvas = window.get_canvas()
    gui = window.get_gui()

    ka = 0.2
    kd = 0.7
    ks = 0.5
    shininess = 32.0

    while window.running:
        gui.begin("Phong Lighting Controls", 0.02, 0.02, 0.28, 0.28)
        gui.text("Adjust material parameters in real time")
        ka = gui.slider_float("Ka", ka, 0.0, 1.0)
        kd = gui.slider_float("Kd", kd, 0.0, 1.0)
        ks = gui.slider_float("Ks", ks, 0.0, 1.0)
        shininess = gui.slider_float("Shininess", shininess, 1.0, 128.0)
        gui.end()

        render(ka, kd, ks, shininess)
        canvas.set_image(image)
        window.show()


if __name__ == "__main__":
    main()
