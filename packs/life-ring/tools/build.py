"""Rebuild the deck lifebuoy and its studio portrait in Blender 4.5 LTS."""
import json
from math import asin, cos, dist, pi, sin, tau
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import bpy
from mathutils import Vector
import numpy as np


PACK = Path(__file__).resolve().parents[1]
ID = "life-ring"
NAME = "Deck Life Ring"
DESCRIPTION = ("Molded orange lifebuoy with four silver reflector wraps, "
               "reinforced fairleads and a three-strand grab line.")
TAGS = ["marine", "lifebuoy", "rescue", "deck equipment", "rope"]
BLEND = PACK / "library" / f"{ID}.blend"
GLB = PACK / "exports" / f"{ID}.glb"
PREVIEW = PACK / "preview.png"
LAYOUT = 1536
SIZE = 2048

# Radius and height in mm, starting on the mold joint on the outside edge.
UPPER = [
    (373, 0), (373, 1.4), (372, 2.6), (371, 2.9), (370, 13),
    (366, 24), (359, 34), (350, 42), (340, 47), (333, 49),
    (331, 48.6), (329, 50), (316, 52), (298, 53), (278, 52),
    (260, 49), (247, 44), (236, 36), (229, 26), (225, 14),
    (224, 3), (223, 1.6), (223, 0),
]
PROFILE = UPPER + [(r, -z) for r, z in reversed(UPPER[1:-1])]
LENGTHS = [0]
for point, other in zip(PROFILE, PROFILE[1:] + PROFILE[:1]):
    LENGTHS.append(LENGTHS[-1] + dist(point, other))

# Each part has a dedicated, padded area of the shared atlas.
SHELL, REFLECTOR, CORD, EYE, BUSH, STUD = range(6)
SURFACES = [
    ("Vermilion polyethylene", .42, 0),
    ("Silver prism film", .29, .32),
    ("Ivory rope with blue tracer", .71, 0),
    ("Orange grip molding", .48, 0),
    ("Black liner", .61, 0),
    ("Satin steel fasteners", .30, .88),
]


def radial(angle, radius, y, z):
    """Rotate a point from a local frame with +X pointing out of the ring."""
    return (radius * cos(angle) - y * sin(angle),
            radius * sin(angle) + y * cos(angle), z)


class Buoy:
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.uvs = []
        self.slots = []

    def vertex(self, xyz):
        self.vertices.append(tuple(value * .001 for value in xyz))
        return len(self.vertices) - 1

    def face(self, indices, coords, surface):
        self.faces.append(indices)
        self.uvs.extend((u / LAYOUT, v / LAYOUT) for u, v in coords)
        self.slots.append(surface)

    def patch(self, a, b, j, x, x1, y, y1, surface):
        k = (j + 1) % len(a)
        self.face((a[j], b[j], b[k], a[k]),
                  ((x, y), (x1, y), (x1, y1), (x, y1)), surface)

    def shell(self):
        # The film has straight parallel edges in plan view even at the inner rim.
        # Its raised shoulders and the shell share vertices across the entire wrap.
        columns = []
        stops = [-380 + 322 * i / 12 for i in range(12)]
        stops += [-58, -55, -53, 0, 53, 55, 58]
        stops += [58 + 322 * i / 12 for i in range(1, 12)]
        for quadrant in range(4):
            center = pi / 4 + quadrant * pi / 2
            for u in stops:
                ring = []
                lift = 1.05 if abs(u) <= 53 else (.72 if abs(u) == 55 else 0)
                for i, (r, z) in enumerate(PROFILE):
                    before, after = PROFILE[i - 1], PROFILE[(i + 1) % len(PROFILE)]
                    normal = Vector((after[1] - before[1], before[0] - after[0])).normalized()
                    radius = r + lift * normal.x
                    if abs(u) < 58:
                        angle = asin(.62 * abs(u) / radius)
                    else:
                        edge = asin(.62 * 58 / radius)
                        angle = edge + (pi / 4 - edge) * (abs(u) - 58) / 322
                    angle = center + (angle if u > 0 else -angle)
                    ring.append(self.vertex(radial(angle, radius, 0, z + normal.y * lift)))
                columns.append(ring)
        for i, a in enumerate(columns):
            q, pos = divmod(i, len(stops))
            b = columns[(i + 1) % len(columns)]
            u, u1 = stops[pos], (stops + [380])[pos + 1]
            x = 388 + (q % 2) * 760
            y = 8 + 562 * (q // 2)
            surface = REFLECTOR if max(abs(u), abs(u1)) <= 55 else SHELL
            for j in range(len(a)):
                self.patch(a, b, j, x + u, x + u1, y + 546 * LENGTHS[j] / LENGTHS[-1],
                           y + 546 * LENGTHS[j+1] / LENGTHS[-1], surface)

    def rope(self):
        # A periodic centerline bulges out into four handholds between the eyes.
        # A moving orthonormal frame keeps the strand cross sections circular.
        turns, count, sides = 48, 432, 6
        for strand in range(3):
            sections = []
            for i in range(count):
                t = tau * i / count
                angle = t + pi / 4
                radius = 391 + 58 * sin(2 * t)**2
                slope = 116 * sin(4 * t)
                normal = Vector((radius, -slope)).normalized()
                phase = tau * strand / 3 + turns * t
                ring = []
                for j in range(sides):
                    a = phase + j * tau / sides
                    offset = 3.33 * cos(phase) + 3.38 * cos(a)
                    z = 3.33 * sin(phase) + 3.38 * sin(a)
                    ring.append(self.vertex(radial(angle, radius + offset * normal.x,
                                                   offset * normal.y, z)))
                sections.append(ring)
            for i, ring in enumerate(sections):
                part, n = divmod(i, count // 4)
                x = 8 + (part % 2) * 768
                y = 1134 + (2 * strand + part // 2) * 32
                step = 752 / (count // 4)
                for j in range(sides):
                    self.patch(ring, sections[(i+1) % count], j,
                               x + step * n, x + step * (n + 1), y + 4 * j, y + 4 * (j + 1), CORD)

    def eye(self, index):
        # A flared saddle grows into the body. The inner wall forms a real bore.
        angle = pi / 4 + index * pi / 2
        profile = [(-22, 10), (-22, 11.8), (-20, 12.5), (-20, 15), (-18, 18),
                   (-15, 19), (15, 19), (18, 18), (20, 15), (20, 12.5),
                   (22, 11.8), (22, 10), (21, 9), (-21, 9)]
        segments = 16
        rings = []
        for y, radius in profile:
            ring = []
            for j in range(segments):
                a = tau * j / segments
                reach = max(0, (radius - 12.5) / 6.5)
                dx = cos(a) * (radius + reach * (10 if cos(a) < 0 else -3))
                z = sin(a) * radius
                ring.append(self.vertex(radial(angle, 391 + dx, y, z)))
            rings.append(ring)
        base = 8 + index * 380
        for i, ring in enumerate(rings):
            slot = EYE if 2 <= i < 9 else BUSH
            for j in range(segments):
                self.patch(ring, rings[(i+1) % len(rings)], j, base + i * 15,
                           base + (i+1) * 15, 1332 + j * 12, 1332 + (j+1) * 12, slot)
        for side in (-1, 1):
            self.stud(angle, side, base + 222, 1332 if side < 0 else 1434)

    def stud(self, angle, side, x, y):
        # A shallow dished fastener with a dark insulating washer on each face.
        profile = [(7, 14), (7, 19), (6.4, 19.6), (5.5, 19.6), (5.3, 20.4),
                   (4.2, 21), (2.4, 21), (1.9, 20.4)]
        rings = []
        for radius, z in profile:
            ring = []
            for j in range(12):
                t = tau * j / 12
                ring.append(self.vertex(radial(angle, 389 + radius * cos(t),
                                               side * radius * sin(t), side * z)))
            rings.append(ring)
        for i, (a, b) in enumerate(zip(rings, rings[1:])):
            for j in range(12):
                k = (j + 1) % 12
                u, v = x + 8 * j, y + 11 * i
                self.face((a[j], a[k], b[k], b[j]),
                          ((u, v), (u+8, v), (u+8, v+11), (u, v+11)),
                          BUSH if i < 3 else STUD)
        for ring, sign, row in ((rings[0], -1, 21), (rings[-1], 1, 64)):
            uv = [(x + 122 + 16 * cos(tau * j / 12), y + row + sign * 16 * sin(tau * j / 12))
                  for j in range(12)]
            self.face(ring[::sign], uv[::sign], BUSH if sign < 0 else STUD)

    def build(self):
        self.shell()
        self.rope()
        for index in range(4):
            self.eye(index)
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(self.vertices, [], self.faces)
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        uv = mesh.uv_layers.new(name="UV0")
        uv.data.foreach_set("uv", np.asarray(self.uvs, dtype=np.float32).ravel())
        image = paint()
        for label, rough, metal in SURFACES:
            mat = bpy.data.materials.new(label)
            mat.use_nodes = True
            shader = mat.node_tree.nodes.get("Principled BSDF")
            tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = image
            tex.location = (-600, 300)
            mat.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
            shader.inputs["Roughness"].default_value = rough
            shader.inputs["Metallic"].default_value = metal
            mesh.materials.append(mat)
        for face, slot in zip(mesh.polygons, self.slots):
            face.use_smooth = True
            face.material_index = slot
        mesh.calc_loop_triangles()
        assert not mesh.validate()
        return obj


def paint():
    """Paint the two shell strips, six rope strips and four sets of hardware in UV space."""
    pixels = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rng = np.random.default_rng(218)
    # Sample the UV layout at the pixel centers of a power-of-two texture.
    scale = SIZE / LAYOUT
    def row(value):
        return round(scale * value)

    y, x = np.ogrid[:row(1124), :SIZE]
    y, x = (y + .5) / scale - .5, (x + .5) / scale - .5
    u = (x - 8 + .5) % 760 - 380
    v = ((y - 8 + .5) % 562) / 546
    arc = np.minimum(v, 1-v) * LENGTHS[-1]
    field = (np.sin(3.7 * np.cos(.032 * y) + .038 * x) * 1.7
             + np.sin(.13 * x + .2 * y + np.sin(.08 * x)) * .9)
    grain = rng.normal(0, 2.2, field.shape)
    # Faint rub marks outside the glossy lip left by the mold.
    ridge = np.minimum(arc, LENGTHS[-1] / 2 - arc)
    shade = 1 - .16 * np.exp(-((ridge-3.1) / 1.3)**2) - .045 * np.exp(-ridge / 42)
    shade = shade * (1 - .14 * np.exp(-((abs(u)-56) / 2)**2))
    body = np.rint(np.array([250, 74, 19]) * shade[..., None]) + np.rint(field + grain)[..., None]
    for _ in range(115):
        i = rng.integers(10, SIZE - 24)
        j = rng.integers(10, row(1110))
        width = rng.integers(3, 18)
        a = np.arange(width)
        body[j + np.rint(a * rng.uniform(-.42, .42)).astype(int), i + a] += (
            np.sin(pi * a / width)[:, None] * np.array([2., 21., 15.]))
    # Diamond facets under a narrow sealed border on the reflective film.
    diag1, diag2 = (u + 1.26 * arc) % 11, (u - 1.26 * arc) % 11
    lattice = np.where((diag1 < 1.45) | (diag2 < 1.45), -23, 0)
    facets = np.where(diag1 > diag2, 5, -3)
    film = np.where(abs(u) < 50, lattice + facets, np.where(abs(u) < 52, -38, 5))
    silver = np.array([220, 230, 231]) + (film + grain)[..., None]
    pixels[:row(1124)] = np.clip(np.where((abs(u) < 55)[..., None], silver, body), 0, 255)
    for i in range(6):
        bottom = 1130 + i * 32
        y, x = np.ogrid[row(bottom):row(bottom+32), :SIZE]
        y, x = (y + .5) / scale - .5 - bottom, (x + .5) / scale - .5
        twist = (y - 4 + .5 + 3 * (x - 8 + .5) / 16) % 24
        tracer = (i >= 4) & (twist < 6)
        fiber = np.cos(twist * pi / 1.5) * 9 + rng.normal(0, 5, twist.shape)
        rope = np.where(tracer[..., None], [44, 82, 108], [236 - 6 * (i // 2), 222, 191])
        rope = (rope + fiber[..., None]) * (1 - .19 * np.sin((y-4) * pi/24)**4)[..., None]
        pixels[row(bottom):row(bottom+32)] = np.clip(rope, 0, 255)
    pixels[row(1322):] = [41, 48, 52]
    for q in range(4):
        x = 8 + q * 380
        pixels[row(1322):, row(x+30):row(x+135)] = [212, 54, 17]
        for y in (1332, 1434):
            pixels[row(y+33):row(y+85), row(x+217):row(x+324)] = [169, 181, 182]
            pixels[row(y+44):row(y+85), row(x+324):row(x+366)] = [104, 117, 123]

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind+data))

    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels[::-1])
    with TemporaryDirectory() as temp:
        path = Path(temp) / "Life Ring Albedo.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                         + chunk(b"IDAT", zlib.compress(rows, 8)) + chunk(b"IEND", b""))
        image = bpy.data.images.load(str(path))
        image.pack()
        image.filepath_raw = image.packed_files[0].filepath = "//" + path.name
        return image


def portrait():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 18
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -.65
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x, scene.render.resolution_y = 1040, 920
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(PREVIEW)
    scene.render.image_settings.color_mode = "RGB"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (.55, .69, .93, 1)
    background.inputs["Strength"].default_value = .38
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -.0541))
    mat = bpy.data.materials.new("Slate")
    mat.use_nodes = True
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.024, .046, .071, 1)
    bpy.context.object.data.materials.append(mat)

    def aim(item):
        item.rotation_euler = (-item.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.24, -1.27, 1.76))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 75
    scene.camera.data.shift_y = -.04
    aim(scene.camera)
    for position, power, size, color in [
        ((-.9, -.75, 1.6), 63, 1.1, (1, .89, .75)),
        ((.75, 1.07, 1.23), 88, .85, (.70, .86, 1)),
        ((1.15, -.85, .61), 24, .73, (.92, .98, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=position)
        light = bpy.context.object
        light.data.energy = power
        light.data.size = size
        light.data.color = color
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    obj = Buoy().build()
    obj.asset_mark()
    obj["asset_id"] = ID
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                space.region_3d.view_distance = 1.30
                space.region_3d.view_rotation = Vector((-.24, 1.27, -1.76)).to_track_quat("-Z", "Y")
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(GLB), export_format="GLB", use_selection=True,
                              export_yup=True, export_extras=True)
    entry = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(PACK.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(v, 6) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    portrait()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
