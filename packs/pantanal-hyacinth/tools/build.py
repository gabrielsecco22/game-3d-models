"""Build an original, flowering Pantanal water hyacinth in Blender 4.5 LTS."""
import json
from math import cos, radians, sin, tau
from pathlib import Path
from random import Random

import bpy
from mathutils import Vector
import numpy as np  # Included with Blender.

HERE = Path(__file__).resolve().parents[1]
ID = "pantanal-hyacinth"
LABEL = "Pantanal Water Hyacinth"
DESCRIPTION = ("Floating Pontederia crassipes with swollen leaf stalks, lilac flowers "
               "and submerged roots. Place the origin on the water surface.")
TAGS = ["pantanal", "brazil", "wetland", "vegetation", "flower", "aguapé",
        "water hyacinth", "Pontederia crassipes"]
UP = Vector((0, 0, 1))
GREEN, LILAC = range(2)
SIZE = 1024
GUTTER = 8
# Repeated parts share atlas regions. Coordinates in pixels, starting at bottom left.
ATLAS = {
    "leaf": (0, 0, 512, 512), "young": (512, 0, 512, 512),
    "petal": (0, 512, 256, 512), "eye": (256, 512, 256, 512),
    "float": (512, 512, 256, 512), "stalk": (768, 512, 128, 512),
    "bud": (896, 512, 128, 192), "filament": (896, 704, 128, 128),
    "root": (896, 832, 128, 192),
}


def uv(tile, u, v):
    x, y, w, h = ATLAS[tile]
    return ((x + GUTTER + (w - 2 * GUTTER) * u) / SIZE,
            (y + GUTTER + (h - 2 * GUTTER) * v) / SIZE)


def paint(tile, u, v, rng):
    """Paint in sRGB so colors are shared by Blender and glTF."""
    def blend(a, b, weight):
        t = np.clip(weight, 0, 1)[..., None]
        return a * (1 - t) + b * t

    def bell(t):
        return np.exp(-t * t)

    x = 2 * u - 1
    waviness = np.sin(7 * v + 3 * x) + .5 * np.sin(13 * v - 5 * x)
    if tile in ("leaf", "young"):
        young = tile == "young"
        dark = np.array([22, 75, 34]) if not young else np.array([43, 97, 26])
        light = np.array([90, 150, 44]) if not young else np.array([144, 188, 51])
        base = blend(dark, light, .33 + .32 * v + .18 * waviness)
        # Parallel bundles fan out from the petiole, then return toward the apex.
        veins = x * (1 - .24 * v + .03 * waviness)
        shade = np.sin(veins * 153) * 3 + np.sin(veins * 237) * 2
        for k in range(-5, 6):
            d = veins - k * .161
            width = .014 if k else .034
            shade += (20 if k else 55) * bell(d / width) * (1 - .65 * v)
            shade -= 10 * bell((d - width) / .021)
        base += shade[..., None] * [1, .84, .32]
        # A narrow pale rim, branching flecks and occasional sun spots.
        border = np.minimum(1 - abs(x), 2 * (1 - v))
        base = blend(base, (176, 194, 66), .74 * bell(border / .017))
        for _ in range(15 if young else 35):
            cx, cy = rng.uniform(-1, 1), rng.random()
            r = rng.uniform(.002, .016)
            d = ((x - cx) / r) ** 2 + ((v - cy) / (.68 * r)) ** 2
            base = blend(base, (204, 179, 53), .47 * np.exp(-d * .2))
            base = blend(base, (112, 57, 17), .83 * np.exp(-d * 1.7))
    elif tile in ("eye", "petal"):
        w = x + .035 * waviness
        base = blend((100, 39, 184), (205, 175, 255),
                     .15 + .97 * v + .26 * x ** 2)
        streaks = bell(np.sin(14 * w) / .24) + .63 * bell(np.sin(32 * w) / .29)
        base -= (streaks * (1 - v) * 44)[..., None] * [1, .92, .59]
        base = blend(base, (250, 234, 255), .88 * bell(w / .29) * bell((v - .31) / .22))
        if tile == "eye":
            # Irregular cobalt field around the warm nectar guide.
            d = (w / .60) ** 2 + ((v - .598) / .28) ** 2
            base = blend(base, (65, 43, 202), 1.6 - d + .15 * streaks)
            base = blend(base, (36, 16, 133), 1.34 - d * 2)
            spot = (w / .26) ** 2 + ((v - .61) / .135) ** 2
            base = blend(base, (252, 168, 9), (1 - spot) * 9)
            base = blend(base, (255, 245, 49), (1 - spot) * 1.18)
    elif tile in ("float", "stalk"):
        base = blend((60, 113, 26), (170, 206, 67), .27 + .49 * v + .19 * np.sin(6 * v))
        streaks = np.sin(11 * tau * u) + np.sin(21 * tau * u + .6 * np.sin(4 * v))
        base += (7 * streaks + 2 * np.sin(97 * tau * u))[..., None] * [1, .85, .27]
        base = blend(base, (85, 47, 32), .90 * bell(v / .17))
        if tile == "float":
            base = blend(base, (42, 98, 21), .46 * bell((v - .67) / .21))
    elif tile == "bud":
        base = blend((93, 138, 43), (190, 147, 235), (v - .11) * 2)
        base -= bell(np.sin(3 * np.pi * u + 1.25 * v) / .48)[..., None] * [46, 44, 25]
    elif tile == "filament":
        base = blend((97, 47, 153), (235, 204, 255), v * 2)
        base = blend(base, (94, 41, 135), (v - .65) * 19)
        base = blend(base, (245, 180, 53), (v - .90) * 18)
    else:
        base = blend((49, 22, 32), (120, 66, 44), .08 + .81 * v)
    noise = rng.normal(0, 2.1, u.shape)
    return np.clip((base + noise[..., None]) / 255, 0, 1)


def make_texture():
    rgba = np.ones((SIZE, SIZE, 4), dtype=np.float32)
    rng = np.random.default_rng(563)
    for tile, (x, y, w, h) in ATLAS.items():
        def span(n):
            return np.clip((np.arange(n) + .5 - GUTTER) / (n - 2 * GUTTER), 0, 1)
        u, v = np.meshgrid(span(w), span(h))
        rgba[y:y+h, x:x+w, :3] = paint(tile, u, v, rng)
    image = bpy.data.images.new("Hyacinth pigments", width=SIZE, height=SIZE, alpha=False)
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    return image


def bearing(angle):
    return Vector((cos(angle), sin(angle), 0))


class Hyacinth:
    """Build in millimeters with a waterline origin, convert to meters on insertion."""

    def __init__(self):
        self.verts, self.faces, self.texcoords, self.materials = [], [], [], []
        self.rng = Random(922)

    def point(self, p):
        self.verts.append(p * .001)
        return len(self.verts) - 1

    def face(self, indices, coords, material):
        self.faces.append(indices)
        self.texcoords.extend(coords)
        self.materials.append(material)

    def panel(self, tile, material, nx, rows, position):
        # U spans the width, V runs along the panel from base to tip.
        last = []
        for v in rows:
            row = [self.point(position(2 * i / nx - 1, v)) for i in range(nx + 1)]
            if last:
                for i in range(nx):
                    a, b = i / nx, (i + 1) / nx
                    self.face((last[i], row[i], row[i + 1], last[i + 1]),
                              [uv(tile, a, t), uv(tile, a, v),
                               uv(tile, b, v), uv(tile, b, t)], material)
            last, t = row, v

    def tube(self, tile, segments, sides, material=GREEN):
        """Sweep rings using a transported frame. Segments hold center, radius, V."""
        previous = []
        for i, (p, r, v) in enumerate(segments):
            q = segments[min(i + 1, len(segments) - 1)][0]
            start = segments[max(i - 1, 0)][0]
            axis = (q - start).normalized()
            if not i:
                side = axis.orthogonal().normalized()
            side = (side - axis * side.dot(axis)).normalized()
            other = axis.cross(side)
            ring = []
            for j in range(sides):
                a = tau * j / sides
                ring.append(self.point(p + (cos(a) * side + sin(a) * other) * r))
            if i:
                for j in range(sides):
                    k = (j + 1) % sides
                    a, b = j / sides, (j + 1) / sides
                    self.face((previous[j], previous[k], ring[k], ring[j]),
                              [uv(tile, a, t), uv(tile, b, t),
                               uv(tile, b, v), uv(tile, a, v)], material)
            if i in (0, len(segments) - 1):
                cap = [uv(tile, .5 + .22 * cos(tau * j / sides),
                          .05 + .9 * v + .04 * sin(tau * j / sides)) for j in range(sides)]
                sign = 1 if i else -1
                self.face(ring[::sign], cap[::sign], material)
            previous, t = ring, v

    def leaf(self, angle, reach, rise, radius, length, width, incline, twist, young):
        d = bearing(radians(angle))
        lateral = UP.cross(d)
        bend = self.rng.uniform(-8, 8)
        # A low, inflated float narrows to a herbaceous neck at the blade.
        profile = [(0, .24), (.11, .44), (.21, .79), (.32, .98),
                   (.43, 1), (.55, .88), (.66, .65), (.76, .38),
                   (.84, .23), (.93, .175), (1, .115)]
        stalk = []
        for v, scale in profile:
            p = d * (5 + reach * (1.26 * v - .26 * v * v))
            p += UP * (-6 + rise * (.42 * v + .58 * v * v))
            p += lateral * (bend * sin(3.14 * v))
            stalk.append((p, radius * scale, v))
        self.tube("float", stalk, 13)
        base = stalk[-1][0] - UP * 1.5
        # A cupped blade with recurved tip, two basal lobes and a rolled edge.
        a = radians(incline)
        forward = d * cos(a) + UP * sin(a)
        normal = forward.cross(lateral)
        phase = self.rng.uniform(0, tau)

        def position(x, v):
            w = (.006 + sin(.5 * tau * v)) ** .46
            side = x * width * .5 * w
            roll = radians(twist) * (.26 + .74 * v)
            along = length * (v - .235 * x * x * w * (1 - v) ** 3)
            bow = length * (.139 * sin(v * 3.75) - .052 * v)
            bow += width * w * (.18 * x * x - .022 * abs(x) ** 6)
            bow += w * abs(x) ** 3 * 3.2 * sin(8.5 * v + x * 3 + phase)
            bow -= w * (1.1 if abs(x) < .02 else 0)
            transverse = lateral * cos(roll) + normal * sin(roll)
            return base + forward * along + transverse * side + normal * bow

        rows = [0, .018, .052, .106, .175, .26, .37, .5,
                .635, .74, .825, .895, .949, .981, 1]
        self.panel("young" if young else "leaf", GREEN, 12, rows, position)

    def roots(self):
        # Tapered roots below the pivot, with sparse fine lateral rootlets.
        for i in range(23):
            a = i * 2.4
            d = bearing(a)
            sideways = UP.cross(d)
            length = self.rng.uniform(40, 102)
            sweep = self.rng.uniform(9, 26)
            phase = self.rng.uniform(0, tau)

            def center(v):
                p = d * (radius_at_base + sweep * (1 - (1 - v) ** 3) + 2 * sin(10 * v + phase))
                p += sideways * (3 * sin(7 * v + phase))
                return p - UP * (length * v + 1)
            radius_at_base = self.rng.uniform(0, 6)
            self.tube("root", [(center(j / 7), 1.14 - j * .14, j / 7)
                               for j in range(8)], 4)
            for j in range(16):
                rank = self.rng.randrange(1, 7)
                f = self.rng.random()
                p = center(rank / 7).lerp(center((rank + 1) / 7), f)
                direction = bearing(a + j * 2.4)
                tangent = UP.cross(direction)
                tip = p + direction * self.rng.uniform(5, 12) - UP * self.rng.uniform(4, 13)
                self.face([self.point(p - tangent * .51), self.point(p + tangent * .51),
                           self.point(tip)],
                          [uv("root", .1, .3), uv("root", .8, .3), uv("root", .5, 1)], GREEN)

    def flower(self, base, azimuth, pitch, size):
        facing = bearing(radians(azimuth))
        axis = (facing + UP * pitch).normalized()
        side = UP.cross(axis).normalized()
        vertical = axis.cross(side)
        throat = base + size * (28 * facing + 17 * UP)
        self.tube("bud", [(base, 2.3, 0), (base + size * (10 * facing + 9 * UP), 2.4, .27),
                          (throat - 3 * axis, 3.2, .75), (throat, 4.2, 1)], 8, LILAC)
        for j in range(6):
            a = j * tau / 6 + self.rng.uniform(-.076, .076)
            along = vertical * cos(a) + side * sin(a)
            across = along.cross(axis)
            scale = size * self.rng.uniform(.90, 1.06)
            length = scale * (30 if j == 0 else 26)
            width = scale * (13.4 if j == 0 else 10.6)
            phase = self.rng.uniform(0, tau)
            lift = self.rng.uniform(-3, 3) + (2 if j % 2 else -2)
            roll = self.rng.uniform(-1.5, 1.5)

            def position(x, v):
                spread = (.035 + sin(.5 * tau * v)) ** .51 * (.59 + .65 * v)
                z = 9 * sin(v * 2.37) + lift * v - 1.8
                z += spread * (2.6 * x * x + 1.2 * abs(x) * sin(9 * v + 3 * x + phase))
                z += x * roll * v
                return (throat + along * (length * v + 2.6 * size)
                        + across * (width * spread * x) + axis * (size * z))

            self.panel("eye" if not j else "petal", LILAC, 6,
                       [0, .12, .28, .46, .65, .80, .91, .975, 1], position)

        # Two tiers of filaments terminate in contrasting pollen tips.
        for j in range(6):
            spread = (j % 3 - 1) * 4.4 + self.rng.uniform(-.6, .6)
            length = size * (18 if j < 3 else 12)
            start = throat + side * spread * .21
            tip = throat + side * spread + axis * length - vertical * (2.9 if j < 3 else .3)
            middle = start.lerp(tip, .5) - vertical * 2
            self.tube("filament", [(start, .41, 0), (middle, .36, .35), (tip, .35, .61),
                                   (tip + axis * .7, .86, .74),
                                   (tip + axis * 2.4 + vertical * .55, .57, 1)], 4, LILAC)

    def spike(self):
        def stem(z):
            return Vector((z * .053 - 6 * sin(z / 65), z * .034, z))
        self.tube("stalk", [(stem(z), radius, (z + 9) / 224) for z, radius in
                            [(-9, 7), (18, 6), (63, 5), (99, 4.5), (131, 4.2),
                             (150, 4), (172, 3.3), (191, 2.8), (215, 1.5)]], 11)
        for z, heading, angle, scale in [
            (129, -108, .35, 1.07), (135, 19, .32, 1.04), (143, 139, .36, .97),
            (159, -46, .53, 1.07), (164, 76, .52, .98), (170, -151, .56, .93),
            (198, -94, .68, .93), (197, 28, .91, .85),
        ]:
            self.flower(stem(z), heading, angle, scale)
        for z, direction, extent in [(199, 140, 28), (210, -120, 23), (213, 21, 17)]:
            base = stem(z)
            d = bearing(radians(direction))
            self.tube("bud", [(base + extent * (UP * v + d * v ** 1.3 * .48), radius, v)
                              for v, radius in [(0, 1.8), (.26, 3.2), (.56, 4.9),
                                                (.8, 3.7), (1, .65)]], 8, LILAC)

        # Small tapering spathe clasping the stem under the first flowers.
        def spathe(x, v):
            arc = x * (2.4 - 1.2 * v)
            return stem(97 + v * 38) + bearing(arc - 2.7) * (4.6 + 12 * v ** 2)
        self.panel("young", GREEN, 8, [0, .27, .61, .84, 1], spathe)

    def build(self):
        self.roots()
        self.rng = Random(195)
        self.tube("root", [(UP * z, r, v) for z, r, v in
                           [(-14, 6, 0), (-7, 13, .24), (1, 15, .75), (7, 10, 1)]], 12)
        # Heading, petiole reach / rise / girth, leaf length / width, pitch, roll, maturity.
        for spec in [
            (-128, 69, 52, 18, 80, 83, 9, 14, False),
            (-51, 67, 56, 19, 78, 78, 11, -13, False),
            (10, 64, 77, 21, 86, 86, 51, 16, False),
            (83, 66, 60, 18, 78, 84, 48, -23, False),
            (157, 68, 70, 20, 86, 91, 40, -18, False),
            (-81, 44, 74, 14, 54, 61, 68, -17, True),
            (44, 46, 96, 16, 76, 73, 67, 25, True),
            (125, 48, 91, 16, 74, 70, 69, -22, True),
        ]:
            self.leaf(*spec)
        self.spike()

    def create_object(self):
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata(self.verts, [], self.faces, shade_flat=False)
        mesh.update()
        assert not mesh.validate()
        coords = mesh.uv_layers.new(name="UVMap")
        coords.data.foreach_set("uv", np.asarray(self.texcoords, dtype=np.float32).ravel())
        image = make_texture()
        for name, roughness in [("Waxy blades", .395), ("Lilac corollas", .61)]:
            material = bpy.data.materials.new(name)
            material.use_nodes = True
            material.use_backface_culling = False
            nodes = material.node_tree.nodes
            tex = nodes.new("ShaderNodeTexImage")
            tex.location = (-565, 200)
            tex.image = image
            shader = nodes.get("Principled BSDF")
            shader.inputs["Roughness"].default_value = roughness
            material.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", self.materials)
        mesh.update()
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        obj["asset_id"] = ID
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        bpy.context.view_layer.update()
        return obj


TARGET = Vector((0, 0, .073))
VIEW = Vector((-.095, -1, .48))


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.filepath = str(HERE / "preview.png")
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (.33, .41, .55, 1)
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -.114))
    backdrop = bpy.data.materials.new("Slate")
    backdrop.use_nodes = True
    surface = backdrop.node_tree.nodes.get("Principled BSDF")
    surface.inputs["Base Color"].default_value = (.041, .078, .095, 1)
    surface.inputs["Roughness"].default_value = .84
    bpy.context.object.data.materials.append(backdrop)
    bpy.ops.object.camera_add(location=TARGET + VIEW)
    camera = bpy.context.object
    camera.rotation_euler = (-VIEW).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = .378
    scene.camera = camera
    for position, power, size, color in [
        ((-.35, -.41, .58), 8.3, .38, (1, .91, .79)),
        ((.24, .25, .45), 11.6, .26, (.77, .88, 1)),
        ((.40, -.26, .14), 2.8, .37, (.88, .90, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=position)
        light = bpy.context.object
        light.data.energy = power
        light.data.size = size
        light.data.shape = "DISK"
        light.data.color = color
        light.rotation_euler = (TARGET - light.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    plant = Hyacinth()
    plant.build()
    obj = plant.create_object()
    library = HERE / "library" / f"{ID}.blend"
    glb = HERE / "exports" / f"{ID}.glb"
    for path in [library, glb]:
        path.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(glb), use_selection=True,
                              export_extras=True, export_yup=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": ID, "kind": "mesh", "label": LABEL,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{ID}/library/{library.name}", "object": LABEL},
        "glb": f"packs/{ID}/exports/{glb.name}",
        "dimensions_m_xyz_blender": [round(n, 4) for n in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "waterline-center"
    }
    (HERE / "entry.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                space.clip_start = .001
                space.region_3d.view_distance = .55
                space.region_3d.view_rotation = (-VIEW).to_track_quat("-Z", "Y")
                space.region_3d.view_location = TARGET
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(library))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(HERE / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)


if __name__ == "__main__":
    main()
