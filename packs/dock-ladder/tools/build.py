"""Build a fixed quay ladder in Blender 4.5 LTS. All shop dimensions are in mm."""
from math import cos, pi, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct
import zlib

import bpy
from mathutils import Vector
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ID = "dock-ladder"
TITLE = "Fixed Dock Ladder"
BLEND = ROOT / "library" / f"{ID}.blend"
GLB = ROOT / "exports" / f"{ID}.glb"
PREVIEW = ROOT / "preview.png"
DESCRIPTION = ("Eight ribbed steps on yellow return rails with galvanized deck sockets "
               "and six wall brackets. Place the origin on the quay edge with water toward -Y.")
TAGS = ["marine", "quay", "ladder", "dock", "access", "industrial"]
X, Y, Z = (Vector(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
FRONT, REAR = -235, 315
POST = 270
STEPS = range(-140, -2200, -280)
WIDTH, HEIGHT = 2048, 1024
RAIL, ENAMEL, STEP, RUBBER, ZINC, NUT, GASKET = range(7)


def outline(radius, sides, flat, phase):
    """Counterclockwise cross section with optional flats between corner arcs."""
    for i in range(sides):
        if flat:
            q, k = divmod(i, sides // 4)
            a = (q + k / (sides // 4 - 1)) * pi / 2
            x = flat[0] if q in (0, 3) else -flat[0]
            y = flat[1] if q in (0, 1) else -flat[1]
        else:
            a = phase + tau * i / sides
            x = y = 0
        yield x + radius * cos(a), y + radius * sin(a)


class Fabrication:
    def __init__(self):
        self.world = []
        self.exposure = []
        self.faces = []
        self.smooth = []
        self.finish = []
        self.charts = []
        self.loop_count = 0

    def face(self, vertices, uv, finish, smooth=False):
        self.faces.append(vertices)
        self.smooth.append(smooth)
        self.finish.append(finish)
        self.charts[-1][1].extend(uv)
        self.loop_count += len(vertices)

    def start_chart(self):
        self.charts.append((self.loop_count, []))

    def shell(self, sections, finish, smooth=True, cuts=()):
        """Connect sections into a closed shell with distinct UV charts for the ends."""
        rings, local = [], []
        for center, u, v, section, wear in sections:
            ring = []
            for a, b in section:
                ring.append(len(self.world))
                self.world.append(center + a * u + b * v)
                self.exposure.append(wear)
            rings.append(ring)
            local.append(section)
        n = len(rings[0])
        profile = np.array(max(local, key=lambda xy: max(a for a, _ in xy)))
        widths = np.linalg.norm(np.roll(profile, -1, axis=0) - profile, axis=1)
        widths = np.r_[0, widths.cumsum()]
        for j, (bottom, top) in enumerate(zip(rings, rings[1:])):
            if j == 0 or j in cuts:
                self.start_chart()
                h = 0.
            end = h + sum((self.world[b] - self.world[a]).length
                          for a, b in zip(bottom, top)) / n
            for i in range(n):
                k = (i + 1) % n
                left, right = widths[i:i + 2]
                self.face((bottom[i], bottom[k], top[k], top[i]),
                          ((left, h), (right, h), (right, end), (left, end)),
                          finish, smooth)
            h = end
        self.start_chart()
        self.face(rings[0][::-1], [(-a, b) for a, b in local[0][::-1]], finish)
        self.start_chart()
        self.face(rings[-1], local[-1], finish)

    def extrusion(self, center, axis, levels, finish, sides=16, flat=None, phase=0):
        u = Y if axis == X else X
        v = axis.cross(u)
        sections = [(Vector(center) + axis * h, u, v,
                     list(outline(r, sides, flat, phase)), wear)
                    for h, r, wear in levels]
        self.shell(sections, finish, smooth=sides > 6)

    def rail(self, x):
        # One bent tube, including the underwater leg and the return to the deck.
        stations = [(FRONT, -2230, 0), (FRONT, -770, 0), (FRONT, 730, 0)]
        for i in range(1, 15):
            a = i * pi / 28
            stations.append((FRONT + 210 * (1 - cos(a)), 730 + 210 * sin(a), a))
        for i in range(15):
            a = (14 + i) * pi / 28
            stations.append((REAR - 210 * (1 + cos(a)), 730 + 210 * sin(a), a))
        stations.append((REAR, 30, pi))
        circle = list(outline(27, 24, None, 0))
        self.shell([(Vector((x, y, z)), X, Y * cos(a) - Z * sin(a), circle, .16)
                    for y, z, a in stations], RAIL, cuts=(1, 2, 31))

        # A pair of rolled edges protects the end plug.
        self.extrusion((x, FRONT, -2250), Z, [
            (0, 24, .1), (2, 28, .6), (6, 29, .3), (12, 29, .15),
            (13, 28, .1), (16, 28, .1), (17, 29, .25), (29, 29, .2),
            (31, 27, .4)], RUBBER, 20)

    def bolt(self, p, axis):
        # Captive washer, chamfered nut and exposed anchor stud.
        angle = Vector(p).dot(Vector((.17, -.1, .13)))
        self.extrusion(p, axis, [(-.2, 16, .1), (2.5, 16, .2), (3.4, 15, .6)], ZINC, 12)
        self.extrusion(p, axis, [(3, 11, .2), (4.2, 12, .5),
                                 (14, 12, .5), (15.5, 10.4, .8)], NUT, 6, phase=angle)
        self.extrusion(p, axis, [(15, 6.5, .2), (20, 6.5, .5), (21, 5.5, .7)], NUT, 10)

    def socket(self, x):
        origin = (x, REAR, 0)
        self.extrusion(origin, Z, [(0, 19, .1), (4, 19, .1)], GASKET, flat=(55, 66))
        self.extrusion(origin, Z, [(3.8, 19, .12), (5, 21, .35), (16, 21, .22),
                                   (18, 19, .6), (18, 15, .14)], ZINC, 20, (55, 66))
        self.extrusion(origin, Z, [(17.8, 51, .1), (22, 49, .3), (25, 42, .1),
                                   (31, 38, .4), (80, 35, .15), (82, 36, .55),
                                   (89, 36, .5), (92, 33, .45), (92, 29, .1)], ZINC, 24)
        self.extrusion(origin, Z, [(91, 30, 0), (96, 30, .1), (97, 28, .3)], GASKET)
        for i in (-1, 1):
            for j in (-1, 1):
                self.bolt((x + i * 50, REAR + j * 58, 18), Z)

    def bracket(self, x, z):
        self.extrusion((x, 0, z), -Y, [(0, 19, .1), (4, 19, .1)], GASKET, flat=(34, 85))
        self.extrusion((x, 0, z), -Y, [(3.7, 19, .2), (6, 21, .4), (17, 21, .16),
                                       (19, 19, .65), (19, 16, .1)], ZINC, 16, (34, 85))
        for s in (-1, 1):
            self.bolt((x, -19, z + s * 77), -Y)
        self.extrusion((x, FRONT, z), Z, [
            (-53, 27, .05), (-51, 31, .65), (-47, 33, .28),
            (47, 33, .28), (51, 31, .65), (53, 27, .05)], ZINC, 20)
        self.extrusion((x, FRONT, z), Y, [
            (15, 5, .1), (38, 5, .34), (192, 5, .13), (217, 5, .1)], ZINC, 12, (18, 25))
        # Two thin triangular webs welded under the square standoff.
        profile = [(-133, -29), (-21, -86), (-18, -86), (-18, -29)]
        for dx in (-15, 15):
            self.shell([(Vector((x + dx + side, 0, z)), Y, Z, profile, .2)
                        for side in (-3, 3)], ZINC, False)

    def step(self, z):
        for x in (-POST, POST):
            self.extrusion((x, FRONT, z), Z, [
                (-34, 26, .05), (-30, 32, .52), (-25, 35, .25),
                (25, 35, .26), (30, 32, .55), (34, 26, .04)], ENAMEL, 20)
        self.extrusion((0, FRONT, z), X, [
            (-264, 6, .06), (-225, 6, .24), (225, 6, .24), (264, 6, .06)],
            STEP, 16, (26, 12))
        # Separate grip ribs have a shallow chamfer at each end.
        for dy in (-16, 0, 16):
            self.extrusion((0, FRONT + dy, z + 19), X, [
                (-216, 1, .2), (-213, 2, .42), (213, 2, .42), (216, 1, .2)],
                RUBBER, 8, (4, .7))

    def build(self):
        for x in (-POST, POST):
            self.rail(x)
            self.socket(x)
            for z in (-280, -1120, -1960):
                self.bracket(x, z)
        for z in STEPS:
            self.step(z)

    def layout(self):
        """Pack all strips horizontally by height, reserving space for bleed."""
        charts = []
        for start, coords in self.charts:
            points = np.asarray(coords, dtype=float)
            if np.ptp(points[:, 1]) > np.ptp(points[:, 0]):
                points = points[:, ::-1] * (-1, 1)
            points -= points.min(axis=0)
            charts.append((start, points, *points.max(axis=0)))
        charts.sort(key=lambda item: -item[3])
        uv = np.empty((self.loop_count, 2))
        for density in np.arange(.89, .2, -.015):
            skyline = np.zeros(WIDTH, dtype=int)
            for start, pts, w, h in charts:
                width, height = np.ceil(np.array((w, h)) * density).astype(int) + 9
                heights = np.lib.stride_tricks.sliding_window_view(skyline, width).max(axis=1)
                x = np.argmin(heights)
                y = heights[x]
                if y + height > HEIGHT:
                    break
                skyline[x:x + width] = y + height
                uv[start:start + len(pts)] = (pts * density + [x + 4.5, y + 4.5]) / (WIDTH, HEIGHT)
            else:
                return uv
        raise ValueError("Increase texture resolution")

    def object(self):
        mesh = bpy.data.meshes.new(TITLE)
        mesh.from_pydata([p * .001 for p in self.world], [], self.faces)
        mesh.polygons.foreach_set("use_smooth", self.smooth)
        mesh.update()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", self.layout().astype(np.float32).ravel())
        mesh.calc_loop_triangles()
        obj = bpy.data.objects.new(TITLE, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.context.view_layer.update()
        return obj


def atlas(mesh, assembly):
    """Rasterize positions, edge exposure and coating IDs into the mesh UV layout."""
    size = (HEIGHT, WIDTH)
    values = np.zeros((*size, 4), np.float32)
    ids = np.full(size, -1, np.int8)
    source = np.column_stack((assembly.world, assembly.exposure)).astype(np.float32)
    coords = np.asarray([loop.uv for loop in mesh.uv_layers.active.data]) * (WIDTH, HEIGHT) - .5
    for tri in mesh.loop_triangles:
        a, b, c = coords[list(tri.loops)]
        minimum = np.ceil(np.minimum(np.minimum(a, b), c)).astype(int)
        maximum = np.floor(np.maximum(np.maximum(a, b), c)).astype(int) + 1
        x0, y0 = minimum
        x1, y1 = maximum
        if x0 >= x1 or y0 >= y1:
            continue
        ab, ac = b - a, c - a
        y, x = np.ogrid[y0:y1, x0:x1]
        area = ab[0] * ac[1] - ab[1] * ac[0]
        assert abs(area) > 1e-9
        s = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / area
        t = ((y - a[1]) * ab[0] - (x - a[0]) * ab[1]) / area
        mask = (s >= 0) & (t >= 0) & (s + t <= 1)
        v0, v1, v2 = source[list(tri.vertices)]
        values[y0:y1, x0:x1][mask] = v0 + (v1 - v0) * s[mask, None] + (v2 - v0) * t[mask, None]
        ids[y0:y1, x0:x1][mask] = assembly.finish[tri.polygon_index]
    inside = ids >= 0
    return inside, ids[inside], values[inside]


def texture_fields(mesh, assembly):
    """Paint the tube, treads and brackets in object space before glTF export."""
    mask, kind, data = atlas(mesh, assembly)
    x, y, z, edge = data.T
    rng = np.random.default_rng(3157)

    def grain(scale):
        # Object-space interpolation avoids joining different patterns at UV seams.
        q = data[:, :3] / np.asarray(scale, dtype=np.float32)
        base = np.floor(q).astype(np.int32)
        frac = q - base
        frac = frac * frac * (3 - 2 * frac)
        field = rng.random((79, 79, 79), dtype=np.float32) - .5
        result = np.zeros(len(q), dtype=np.float32)
        for corner in np.ndindex(2, 2, 2):
            offset = np.asarray(corner, np.int32)
            weight = np.prod(np.where(offset, frac, 1 - frac), axis=1)
            result += field[tuple(((base + offset) % 79).T)] * weight
        return result

    def fade(v):
        return np.clip(v, 0, 1)

    large = grain(82)
    streak = grain((8, 8, 73))
    flecks = grain(9)
    chips = grain(3.8)
    grit = rng.random(len(z), dtype=np.float32) - .5
    tube = kind == RAIL
    step = kind == STEP
    bright = tube | step | (kind == ENAMEL)
    metal = (kind == ZINC) | (kind == NUT)
    grip = kind == RUBBER
    rgb = np.array([(247, 162, 9), (237, 153, 12), (244, 161, 14),
                    (39, 46, 45), (162, 174, 179), (192, 195, 194),
                    (33, 37, 40)], dtype=np.float32)[kind]
    rough = np.array([.37, .45, .4, .81, .47, .33, .76], dtype=np.float32)[kind]
    metallic = metal.astype(np.float32) * .89

    # Double reflective bands around each handle, just below the bend.
    h = z + .45 * chips
    wrap = tube & (h > 597) & (h < 702)
    reflector = wrap & (((h > 611) & (h < 636)) | ((h > 647) & (h < 687)))
    rgb[wrap] = (32, 41, 44)
    rgb[reflector] = (221, 223, 206)
    rough[wrap] = .31
    metallic[reflector] = .24

    # Worn tread noses and salt spray concentrate on the lower third.
    height = z % 280 - 140
    nose = step * fade((height - 5) / 10) * fade((abs(y - FRONT) - 20) / 7)
    tide = fade((-z - 1340) / 770 + .44 * large + .18 * streak)
    salt = fade(.45 + (-z - 1750) / 110 + large + .56 * flecks + .45 * chips)
    patina = fade(.6 + .86 * streak + .62 * flecks + .6 * grit)
    wear = edge + .23 * nose + .23 * tide + .1 * salt
    wear += .43 * flecks + .42 * chips + .2 * streak + .25 * grit
    wear += .14 * tube * (z > 780)
    worn = bright & (wear > .72)
    oxidation = bright & (wear > .653) & (wear <= .72) & (streak + .25 * tide > -.04)
    rgb[worn] = (144, 150, 148)
    metallic[worn] = .85
    rough[worn] = .49
    rgb[oxidation] = (136, 70, 32)
    rough[oxidation] = .81
    rgb += (10 * large + 7 * streak + 11 * chips + 8 * grit)[:, None]
    rgb[metal] += (25 * flecks + 22 * chips + 30 * grit)[metal, None]
    rgb[grip] += (25 * grit + 17 * chips + 12 * flecks)[grip, None]
    rough += .06 * streak + .09 * chips + .06 * grit
    # The high-water stain includes a narrow pale rim above a darker green deposit.
    rim = (1 - abs(salt * 2 - 1)) * patina
    deposit = fade(salt * (.25 + .43 * patina + .35 * large))
    rgb *= 1 - (.16 * tide * patina)[:, None]
    rgb += (np.array([59, 69, 51]) - rgb) * deposit[:, None]
    rgb += (54 * rim)[:, None]
    rough += .17 * deposit
    metallic *= 1 - deposit

    pixels = np.zeros((HEIGHT, WIDTH, 6), dtype=np.uint8)
    pixels[mask, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    pixels[mask, 3] = 255
    pixels[mask, 4] = np.rint(63 * fade(rough)).astype(np.uint8) * 4
    pixels[mask, 5] = np.rint(255 * metallic).astype(np.uint8)
    # Give each island four extra pixels for mipmap and bilinear sampling.
    for _ in range(4):
        previous = mask.copy()
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            grow = np.roll(previous, shift, axis) & ~mask
            pixels[grow] = np.roll(pixels, shift, axis)[grow]
            mask |= grow
    return pixels


def image_bytes(rgb):
    """Encode linear byte rows or sRGB byte rows without additional tone mapping."""
    def block(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\x00" + row.tobytes() for row in rgb[::-1])
    return b"\x89PNG\r\n\x1a\n" + block(b"IHDR", header) + block(b"IDAT", zlib.compress(scanlines)) + block(b"IEND", b"")


def coat(obj, assembly):
    material = bpy.data.materials.new("Quay ladder | Marine enamel and zinc")
    material.use_nodes = True
    material.use_backface_culling = True
    nodes = material.node_tree.nodes
    connect = material.node_tree.links.new
    shader = nodes["Principled BSDF"]
    split = nodes.new("ShaderNodeSeparateColor")
    split.location = (-335, 0)
    pixels = texture_fields(obj.data, assembly)
    with TemporaryDirectory() as tmp:
        for name, layer, space, target, pos in (
            ("Ladder color", 0, "sRGB", shader.inputs["Base Color"], 330),
            ("Ladder roughness and metal", 3, "Non-Color", split.inputs["Color"], -20),
        ):
            path = Path(tmp) / (name + ".png")
            path.write_bytes(image_bytes(pixels[:, :, layer:layer + 3]))
            tex = nodes.new("ShaderNodeTexImage")
            tex.location = (-660, pos)
            tex.image = bpy.data.images.load(str(path))
            tex.image.colorspace_settings.name = space
            tex.image.pack()
            tex.image.filepath_raw = "//" + path.name
            tex.image.packed_files[0].filepath = "//" + path.name
            connect(tex.outputs["Color"], target)
    connect(split.outputs["Green"], shader.inputs["Roughness"])
    connect(split.outputs["Blue"], shader.inputs["Metallic"])
    obj.data.materials.append(material)


def studio(obj):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.cycles.samples = 14
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 900
    scene.render.resolution_y = 1440
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (.46, .58, .72, 1)
    bg.inputs["Strength"].default_value = .28

    # A temporary plinth makes the location of both mounting faces unambiguous.
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 12, -4))
    block = bpy.context.object
    block.scale = (20, 12, 4)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    edge = block.modifiers.new("Eased edge", "BEVEL")
    edge.width = .015
    edge.segments = 5
    material = bpy.data.materials.new("Studio slate")
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (.037, .062, .089, 1)
    bsdf.inputs["Roughness"].default_value = .87
    block.data.materials.append(material)

    target = Vector((0, -.11, -.62))
    bpy.ops.object.camera_add(location=(4.6, -7.5, 3.8))
    camera = scene.camera = bpy.context.object
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    bpy.context.view_layer.update()
    transform = camera.matrix_world.inverted()
    screen = np.array([transform @ v.co for v in obj.data.vertices])
    center = (screen.min(axis=0) + screen.max(axis=0)) * .5
    camera.location += camera.rotation_euler.to_matrix() @ Vector((center[0], center[1], 0))
    camera.data.ortho_scale = np.ptp(screen[:, 1]) * 1.12
    for position, power, size, color, height in (
        ((-2.1, -3.2, 2.8), 350, 1.95, (1, .87, .71), -.45),
        ((1.9, 1.7, 2.2), 285, 1.5, (.63, .82, 1), .37),
        ((2.2, -2, -.6), 110, 1.7, (.65, .83, 1), -1.3),
    ):
        bpy.ops.object.light_add(type="AREA", location=position)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.shape = "DISK"
        lamp.data.size = size
        lamp.data.color = color
        direction = Vector((0, -.18, height)) - lamp.location
        lamp.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = "METRIC"
    for path in (BLEND, GLB):
        path.parent.mkdir(exist_ok=True)
    assembly = Fabrication()
    assembly.build()
    obj = assembly.object()
    coat(obj, assembly)
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    obj["asset_id"] = ID
    obj["pivot"] = "quay-edge-center"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "TEXTURE"
                view.region_3d.view_distance = 5.2
                view.region_3d.view_location = (0, -.1, -.62)
                view.region_3d.view_rotation = Vector((-4, 7, -4)).to_track_quat("-Z", "Y")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True,
                              export_yup=True, export_format="GLB")
    obj.data.calc_loop_triangles()
    catalog = {
        "id": ID, "kind": "mesh", "label": TITLE, "description": DESCRIPTION,
        "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": TITLE},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(value, 4) for value in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": obj["pivot"],
    }
    (ROOT / "entry.json").write_text(json.dumps(catalog, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio(obj)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[TITLE]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
