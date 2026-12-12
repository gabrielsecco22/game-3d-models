"""Build a horizontal pontoon fender and bake its finish for Blender and glTF."""
import json
from math import cos, sin, tau, dist
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector, geometry

ROOT = Path(__file__).resolve().parents[1]
KEY = "ferry-berth-pad"
TITLE = "Ferry Berth Pad"
INFO = ("Horizontal pontoon fender with six black wear plates, recessed bolts, twin rubber "
        "mounts and a yellow frame. The contact surface faces -X in Blender.")
TAGS = ["marine", "fender", "ferry", "berthing", "pontoon", "rubber"]
LIB = ROOT / "library" / (KEY + ".blend")
MODEL = ROOT / "exports" / (KEY + ".glb")
STILL = ROOT / "preview.png"
SIZE = 2048
RUBBER, RAIL, PLATE, SOCKET, WASHER, ZINC, TREAD = range(1, 8)


def octagon(x, y, w, h, cut):
    """Corners in order from lower left, viewed from the contact side."""
    a, b = x - w / 2, x + w / 2
    c, d = y - h / 2, y + h / 2
    ll, lr, ur, ul = (cut,) * 4 if isinstance(cut, (float, int)) else cut
    return [(a + ll, c), (b - lr, c), (b, c + lr), (b, d - ur),
            (b - ur, d), (a + ul, d), (a, d - ul), (a, c + ll)]


def round_section(x, y, r, n, angle=0):
    return [(x + r * cos(angle + tau * i / n), y + r * sin(angle + tau * i / n))
            for i in range(n)]


class Pad:
    """Work in millimetres measured out from the wall, across the face, and up."""

    def __init__(self):
        self.points, self.brightness = [], []
        self.faces, self.coords, self.parts, self.smooth = [], [], [], []

    def ring(self, depth, path, light):
        start = len(self.points)
        self.points.extend((depth, w, z) for w, z in path)
        self.brightness.extend([light] * len(path))
        return list(range(start, len(self.points)))

    def polygon(self, ids, coords, material, smooth=False):
        self.faces.append(ids)
        self.coords.extend(coords)
        self.parts.append(material)
        self.smooth.append(smooth)

    def end(self, ring, material, density=1.0, back=False):
        ids = ring[::-1] if back else ring
        sign = -1 if back else 1
        uv = [(self.points[i][1] * density * sign, self.points[i][2] * density) for i in ids]
        self.polygon(ids, uv, material)

    def shell(self, levels, material, density=1.0, smooth=False):
        """Connect successive sections, using a single UV strip for the perimeter."""
        rings = [self.ring(*level) for level in levels]
        n = len(rings[0])
        u = [0]
        for i in range(n):
            width = sum(dist(self.points[r[i]], self.points[r[(i + 1) % n]]) for r in rings)
            u.append(u[-1] + width * density / len(rings))
        v = 0
        for a, b in zip(rings, rings[1:]):
            t = v + max(dist(self.points[p], self.points[q]) for p, q in zip(a, b)) * density
            for i in range(n):
                j = (i + 1) % n
                self.polygon([a[i], a[j], b[j], b[i]],
                             [(u[i], v), (u[i+1], v), (u[i+1], t), (u[i], t)], material, smooth)
            v = t
        return rings[0], rings[-1]

    def solid(self, levels, material, density=1.0, smooth=False):
        low, high = self.shell(levels, material, density, smooth)
        self.end(low, material, density * .65, back=True)
        self.end(high, material, density)

    def stud(self, x, z, depth, size, sign=1):
        """Washer, bevelled hex nut and protruding thread end."""
        phase = (x * .031 + z * .023) % tau

        def turn(profile, count, material, angle=0):
            levels = [(depth + sign * k * size, round_section(x, z, r * size, count, angle), light)
                      for k, r, light in profile]
            self.solid(levels[::sign], material, .78, smooth=count > 6)

        turn([(-1, 37, .35), (2, 40, .52), (6, 40, .7), (8, 38, 1)], 16, WASHER)
        turn([(7, 27, .4), (10, 31, .7), (29, 31, .74), (33, 26, 1)], 6, ZINC, phase)
        turn([(32, 16, .3), (37, 16, .52), (39, 14, .79)], 12, WASHER)

    def rubber_mount(self, x):
        # Moulded collar with a narrower waist and a small parting rib.
        profile = [
            (0, 1090, 1320, .38), (9, 1110, 1340, .76), (49, 1110, 1340, .68),
            (58, 1092, 1322, .92), (58, 814, 1216, .32), (69, 794, 1196, .45),
            (84, 773, 1174, .62), (163, 642, 1080, .53), (188, 626, 1064, .51),
            (193, 626, 1064, .46), (195, 637, 1075, .83), (202, 637, 1075, .69),
            (204, 626, 1064, .45), (216, 630, 1068, .52), (241, 654, 1092, .53),
            (317, 781, 1189, .55), (333, 814, 1216, .31), (333, 1092, 1322, .93),
            (342, 1110, 1340, .73), (390, 1110, 1340, .63), (398, 1094, 1324, .35),
        ]
        self.solid([(d, octagon(x, 0, w, h, 90), e) for d, w, h, e in profile], RUBBER, .72)
        for side in (-1, 1):
            for z in (-480, 0, 480):
                self.stud(x + side * 477, z, 58, 1.34)
                self.stud(x + side * 477, z, 333, 1.34, -1)

    def frame(self):
        # A recessed steel box beam with two projecting rims.
        profile = [
            (397, 2440, 1428, .41), (401, 2448, 1436, .95), (417, 2448, 1436, .78),
            (420, 2442, 1430, .85), (420, 2398, 1386, .25), (425, 2388, 1376, .44),
            (524, 2388, 1376, .53), (529, 2398, 1386, .27), (529, 2464, 1442, .75),
            (533, 2472, 1450, 1), (553, 2472, 1450, .93), (556, 2466, 1444, .48),
        ]
        back, front = self.shell([(d, octagon(0, 0, w, h, 116), e)
                                  for d, w, h, e in profile], RAIL, 1.14)
        self.end(back, RAIL, .59, back=True)
        self.end(front, RAIL, .73)
        for x in (-622, 622):
            self.rubber_mount(x)

    def plank(self, side, row):
        """Machine four real counterbores into the high-density contact surface."""
        x, z = side * 630, row * 470
        corners = [23] * 4
        if row:
            corners[{(-1, -1): 0, (1, -1): 1, (1, 1): 2, (-1, 1): 3}[side, row]] = 116

        def outline(t):
            # Leave the outboard edges at full width even on the foremost plane.
            return octagon(x + side * t / 2, z, 1240 - t, 450 - 2*t, corners)

        levels = [(555, outline(6), .31), (561, outline(0), .64), (637, outline(0), .79),
                  (647, outline(10), 1), (650, outline(16), .72)]
        back, front = self.shell(levels, PLATE, 1.16)
        self.end(back, PLATE, .49, back=True)
        rims = [front]
        for dx in (-412, 412):
            for dz in (-103, 103):
                px, pz = x + dx, z + dz
                profile = [(650, 59, .83), (646, 54, 1), (641, 52, .57),
                           (603, 52, .35), (599, 48, .17)]
                mouth, bottom = self.shell(
                    [(d, round_section(px, pz, r, 20), e) for d, r, e in profile],
                    SOCKET, 1.11, True)
                self.end(bottom, SOCKET, .68)
                rims.append(mouth[::-1])
                self.stud(px, pz, 599, 1)

        ids = [index for rim in rims for index in rim]
        contours = [[Vector((*self.points[i][1:], 0)) for i in ring] for ring in rims]
        for tri in geometry.tessellate_polygon(contours):
            self.end([ids[i] for i in tri], TREAD, 2.48)

    def assemble(self):
        self.frame()
        for side in (-1, 1):
            for row in (-1, 0, 1):
                self.plank(side, row)
        mesh = bpy.data.meshes.new(TITLE)
        mesh.from_pydata([(-d*.001, -x*.001, z*.001) for d, x, z in self.points], [], self.faces)
        mesh.polygons.foreach_set("use_smooth", np.asarray(self.smooth, dtype=bool))
        mesh.update()
        assert not mesh.validate()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.asarray(self.coords, dtype=np.float32).ravel() * .0005)
        obj = bpy.data.objects.new(TITLE, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.pack_islands(margin_method='FRACTION', margin=.0021,
                                shape_method='AABB', rotate_method='CARDINAL')
        bpy.ops.object.mode_set(mode='OBJECT')
        return obj


def atlas(mesh, pad):
    """Sample local position and edge exposure once for both portable maps."""
    result = np.zeros((SIZE, SIZE, 5), dtype=np.float32)
    uvs = np.array([p.uv[:] for p in mesh.uv_layers.active.data]) * SIZE - .5
    data = np.column_stack((pad.points, pad.brightness))
    for tri in mesh.loop_triangles:
        uv = uvs[list(tri.loops)]
        left, bottom = np.ceil(uv.min(axis=0)).astype(int)
        right, top = np.floor(uv.max(axis=0)).astype(int)
        if left > right or bottom > top:
            continue
        y, x = np.ogrid[bottom:top+1, left:right+1]
        a, b, c = uv
        dx, dy = b - a
        ex, ey = c - a
        area = dx*ey - dy*ex
        if abs(area) < 1e-9:
            raise ValueError("Zero-area UV triangle")
        v = ((x-a[0])*ey - (y-a[1])*ex) / area
        w = ((y-a[1])*dx - (x-a[0])*dy) / area
        ok = (v >= -1e-6) & (w >= -1e-6) & (v+w <= 1.000001)
        p, q, r = data[list(tri.vertices)]
        target = result[bottom:top+1, left:right+1]
        target[ok, :4] = p + v[ok, None] * (q-p) + w[ok, None] * (r-p)
        target[ok, 4] = pad.parts[tri.polygon_index]
    return result


def finish(texels):
    """Encode blue-black polymer, chalky skid marks and chipped signal yellow."""
    d, x, z, edge, part = texels.T
    rng = np.random.default_rng(1016)
    lattice = rng.standard_normal((521, 521), dtype=np.float32)

    def noise(u, v):
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        a, b = u - i, v - j
        a, b = a*a*(3-2*a), b*b*(3-2*b)
        i, j = i % 520, j % 520
        lo = (1-a)*lattice[i, j] + a*lattice[i+1, j]
        hi = (1-a)*lattice[i, j+1] + a*lattice[i+1, j+1]
        return (1-b)*lo + b*hi

    u, v = x + .57*d, z - d*.61
    wash = noise(u/140, v/122)
    rain = noise(u/7, v/159)
    chip = noise(u/10, v/9)
    sand = noise((u+v)/3, (u-v)/4)
    dust = rng.standard_normal(len(u), dtype=np.float32)
    grain = 2.5*wash + 1.8*chip + 1.5*rain + sand + dust*1.5
    factor = (.51 + .71 * edge)
    rgb = np.zeros((len(x), 3), dtype=np.float32)
    rough = np.full(len(x), .68, dtype=np.float32)
    metallic = np.zeros_like(rough)

    def tint(selected, base, value):
        rgb[selected] = base * factor[selected, None] + value[selected, None]

    # Material on the mounting flanges is a duller, warmer charcoal.
    tint(part == RUBBER, (40, 40, 41), grain * .77)
    metal = (part == WASHER) | (part == ZINC)
    tint(part == WASHER, (129, 136, 139), grain * 2.2)
    tint(part == ZINC, (178, 181, 176), grain * 1.5)
    rough[metal], metallic[metal] = .37, .81

    paint = part == RAIL
    marker = ((abs(x) > 1160) & (((z + d*.73) % 405) < 127)) | (
        (abs(z) > 670) & (abs(x) > 680) & (((abs(x) - d*.66) % 247) < 91))
    tint(paint, (246, 165, 31), grain * 1.6)
    tint(paint & marker, (40, 43, 44), grain * 1.2)
    rough[paint] = .46
    damage = edge + .08*wash + .21*chip + .14*sand + .1*dust
    exposed = paint & (damage > 1.13)
    tint(exposed, (129, 75, 39), grain * 1.6)
    rough[exposed] = .73
    steel = paint & (damage > 1.32)
    tint(steel, (145, 149, 143), grain * 2.6)
    metallic[steel], rough[steel] = .75, .41
    # Dark bedding between the separate wear plates.
    tint(paint & (d >= 555.9) & (abs(z) <= 710), (19, 22, 24), grain*.42)

    poly = (part == TREAD) | (part == PLATE) | (part == SOCKET)
    tint(poly, (36, 40, 43), grain)
    rough[poly] = .56
    face = (part == TREAD) | ((part == PLATE) & (d > 633))
    # Several passes at slightly different trim angles leave discontinuous fines.
    h = z + x*.014 + 2.5*noise(x/350, z/57)
    stripe = noise(x/273, h/2.6)
    stroke = noise((x-z)/190, (z - .038*x)/4.1)
    contact = np.clip(.6 + .4*noise(x/470, h/46) + .18*wash - .89*(z/725)**2, 0, 1)
    grooves = np.maximum(0, stripe + .13*chip - .83)
    mark = contact * (6.5 + 3.6*stripe + 4*stroke + 22*grooves)
    transfer = np.maximum(0, stroke - 1.56) * np.clip(wash + .6, 0, 1)
    variation = 2.3 * np.sin(2 * np.sign(x) + np.round(z / 470)*2.45)
    rgb[face] += variation[face, None]
    rgb[face] += mark[face, None] + transfer[face, None] * (47, 30, 17)
    rough[face] += (-.15*contact + .023*stripe)[face]
    rough += .03 * wash + .022 * chip + .018 * dust
    maps = np.column_stack((np.clip(rgb, 6, 255), np.full_like(rough, 255),
                            np.rint(np.clip(rough, .24, .89)*32)*8, metallic*255))
    return maps.astype(np.uint8)


def textures(obj, pad):
    values = atlas(obj.data, pad)
    valid = values[:, :, 4] > 0
    pixels = np.zeros((SIZE, SIZE, 6), dtype=np.uint8)
    pixels[valid] = finish(values[valid])
    # Extend colour beyond each island for bilinear filtering and mipmaps.
    for _ in range(4):
        previous = valid.copy()
        for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            rows, cols = np.where(~valid & np.roll(previous, (a, b), (0, 1)))
            pixels[rows, cols] = pixels[(rows-a) % SIZE, (cols-b) % SIZE]
            valid[rows, cols] = True
    return pixels


def png(pixels):
    """Write 8-bit RGB without a colour transform."""
    def block(tag, payload):
        crc = zlib.crc32(tag + payload)
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    header = struct.pack(">2I5B", pixels.shape[1], pixels.shape[0], 8, 2, 0, 0, 0)
    rows = b"".join(bytes([0]) + row.tobytes() for row in pixels[::-1])
    return (bytes.fromhex("89504e470d0a1a0a") + block(b"IHDR", header) +
            block(b"IDAT", zlib.compress(rows, 6)) + block(b"IEND", b""))


def apply_maps(obj, pixels):
    mat = bpy.data.materials.new("Berth pad | polymer, zinc and enamel")
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    link = mat.node_tree.links.new
    separate = mat.node_tree.nodes.new("ShaderNodeSeparateColor")
    separate.location = (-340, -40)
    with TemporaryDirectory() as tmp:
        for i, (label, space) in enumerate([("Pad finish", "sRGB"), ("Pad ORM", "Non-Color")]):
            file = Path(tmp) / (label + ".png")
            channels = pixels[:, :, 3*i:3*i+3]
            if i:
                # The roughness and metal channels need less detail than the colour.
                blocks = channels.reshape(SIZE//2, 2, SIZE//2, 2, 3)
                channels = np.rint(blocks.mean(axis=(1, 3))).astype(np.uint8)
            file.write_bytes(png(channels))
            image = bpy.data.images.load(str(file))
            image.colorspace_settings.name = space
            image.pack()
            image.filepath_raw = image.packed_files[0].filepath = "//" + file.name
            node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            node.location = (-710, 315 - i*355)
            node.image = image
            link(node.outputs["Color"], separate.inputs["Color"] if i else shader.inputs["Base Color"])
    link(separate.outputs["Green"], shader.inputs["Roughness"])
    link(separate.outputs["Blue"], shader.inputs["Metallic"])
    obj.data.materials.append(mat)


def point_at(obj):
    obj.rotation_euler = (Vector((-.293, -.055, -.085)) - obj.location).to_track_quat("-Z", "Y").to_euler()


def studio():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 18
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 2
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 850
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(STILL)
    scene.render.image_settings.color_mode = 'RGB'
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    world = scene.world.node_tree.nodes["Background"]
    world.inputs["Color"].default_value = (.72, .84, 1, 1)
    world.inputs["Strength"].default_value = .54
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.7252))
    ground = bpy.data.materials.new("Backdrop")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.168, .219, .261, 1)
    bpy.context.object.data.materials.append(ground)
    bpy.ops.object.camera_add(location=(-4.58, -4.0, 2.03))
    camera = scene.camera = bpy.context.object
    camera.data.lens = 73
    point_at(camera)
    for location, color, energy, size in [
        ((-3.1, 2.1, 3.1), (1, .88, .74), 530, 2.55),
        ((1.5, -2.1, 2.35), (.78, .87, 1), 400, 1.7),
        ((-2, -3.4, .54), (.86, .94, 1), 155, 2),
        ((1.6, 2, 2.9), (.88, .94, 1), 275, 1.4),
    ]:
        bpy.ops.object.light_add(type='AREA', location=location)
        light = bpy.context.object
        point_at(light)
        light.data.energy = energy
        light.data.size = size
        light.data.color = color
    bpy.ops.render.render(write_still=True)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.render.use_stamp_filename = False
    scene.render.filepath = "//"
    scene.unit_settings.system = 'METRIC'
    LIB.parent.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    pad = Pad()
    obj = pad.assemble()
    apply_maps(obj, textures(obj, pad))
    obj.asset_mark()
    obj["asset_id"] = KEY
    obj.asset_data.description = INFO
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                # Remove the build machine's home directory, including buffer padding.
                if space.type == 'FILE_BROWSER' and space.params:
                    space.params.directory = b" " * 1023
                    space.params.directory = b"//"
            if area.type == 'VIEW_3D':
                viewport = area.spaces.active
                viewport.shading.color_type = 'TEXTURE'
                view = viewport.region_3d
                view.view_location = (-.325, 0, 0)
                view.view_distance = 3.45
                view.view_rotation = Vector((4.24, 4, -2)).to_track_quat("-Z", "Y")
    dims = [round(v, 5) for v in obj.dimensions]
    assert dims == [.65, 2.5, 1.45]
    entry = dict(id=KEY, kind="mesh", label=TITLE, description=INFO, tags=TAGS,
                 blender=dict(path=LIB.relative_to(ROOT.parents[1]).as_posix(), object=TITLE),
                 glb=MODEL.relative_to(ROOT.parents[1]).as_posix(),
                 dimensions_m_xyz_blender=dims, triangles=len(obj.data.loop_triangles),
                 pivot="wall-center")
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.export_scene.gltf(filepath=str(MODEL), use_selection=True, export_extras=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(LIB))
    with bpy.context.temp_override(id=bpy.data.objects[TITLE]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(STILL))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)


if __name__ == "__main__":
    build()
