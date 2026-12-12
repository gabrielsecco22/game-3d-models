"""Build an original twin cone quay fender with Blender 4.5 LTS."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import bmesh
import bpy
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
import numpy as np

PACK = Path(__file__).resolve().parents[1]
ID = "quay-fender"
NAME = "Twin Cone Quay Fender"
TAGS = ["marine", "berthing", "ferry", "quay", "fender", "rubber"]
DESCRIPTION = ("Ferry berth fender with two rubber cones, six yellow wear pads, "
               "recessed bolts and paired support chains. Contact face points toward -Y in Blender.")
LIBRARY = PACK / "library" / (ID + ".blend")
GLB = PACK / "exports" / (ID + ".glb")
RENDER = PACK / "preview.png"
PAINT, POLYMER, RUBBER, ZINC, IRON = range(5)
RES = 2048


def circle(radius, count, start=0):
    return [(radius * math.cos(start + i * math.tau / count),
             radius * math.sin(start + i * math.tau / count)) for i in range(count)]


def corners(w, h, cuts, inset):
    """Clipped plate corners specified from bottom right, counterclockwise."""
    result = []
    for (u, v), cut in zip([(1, -1), (1, 1), (-1, 1), (-1, -1)], cuts):
        x, y = u * (w / 2 - inset), v * (h / 2 - inset)
        a = max(1, cut - inset * (2 - math.sqrt(2)))
        pts = [(x - u * a, y), (x, y - v * a)]
        result.extend(pts if u != v else pts[::-1])
    return result


class Assembly:
    """Work in millimeters along width, elevation and distance from the quay."""
    def __init__(self):
        self.xyz = []
        self.faces = []
        self.uvs = []
        self.parts = []
        self.soft = []
        self.edge = []

    def point(self, p, wear=0):
        self.xyz.append(Vector(p))
        self.edge.append(wear)
        return len(self.xyz) - 1

    def face(self, indices, uv, mat, soft=False, scale=1):
        self.faces.append(indices)
        self.uvs.extend((u * scale, v * scale) for u, v in uv)
        self.parts.append(mat)
        self.soft.append(soft)

    def skin(self, rows, mat, soft=True):
        """UV strips use true profile distances. Cut long strips for compact packing."""
        n = len(rows[0])
        lengths = [0]
        for a, b in zip(rows, rows[1:]):
            lengths.append(lengths[-1] + (self.xyz[a[0]] - self.xyz[b[0]]).length)
        u = 0
        for i in range(n):
            j = (i + 1) % n
            if not soft or u > 1550:
                u = 0
            sample = rows[len(rows) // 2]
            v = u + (self.xyz[sample[i]] - self.xyz[sample[j]]).length
            for a, b, lo, hi in zip(rows, rows[1:], lengths, lengths[1:]):
                self.face((a[i], a[j], b[j], b[i]),
                          [(u, lo), (v, lo), (v, hi), (u, hi)], mat, soft)
            u = v

    def cap(self, ring, mat, holes=(), scale=1, side=False):
        indices = ring + [i for hole in holes for i in hole]
        project = lambda i: self.xyz[i].yz if side else self.xyz[i].xy
        if holes:
            polygons = [[project(i) for i in loop] for loop in (ring, *holes)]
            for tri in tessellate_polygon(polygons):
                verts = [indices[i] for i in tri]
                # The tessellator may flip its preferred projection.
                p, q, r = map(project, verts)
                if (q - p).cross(r - p) < 0:
                    verts.reverse()
                self.face(verts, map(project, verts), mat, scale=scale)
        else:
            self.face(indices, map(project, indices), mat, scale=scale)

    def turned(self, center, levels, mat, count=16, phase=0, side=False, closed=False):
        rows = []
        for d, radius, exposure in levels:
            row = []
            for x, z in circle(radius, count, phase):
                offset = (d, x, z) if side else (x, z, d)
                row.append(self.point(Vector(center) + Vector(offset), exposure))
            rows.append(row)
        if closed:
            rows.append(rows[0])
        else:
            self.cap(rows[0][::-1], mat, side=side)
            self.cap(rows[-1], mat, side=side)
        self.skin(rows, mat, count > 6)

    def plate(self, x, z, back, front, w, h, clip, bevel, mat=PAINT, holes=()):
        cuts = clip if isinstance(clip, tuple) else [clip] * 4
        rows = []
        for inset, d, exposure in [(bevel, back, .7), (0, back + bevel, .28),
                                   (0, front - bevel, .35), (bevel, front, .8)]:
            rows.append([self.point((x + u, z + v, d), exposure)
                         for u, v in corners(w, h, cuts, inset)])
        self.skin(rows, mat, False)
        self.cap(rows[0][::-1], mat, scale=.65)
        sockets = []
        for height in holes:
            # Flared mouth, straight counterbore, shadowed seat beneath the washer.
            rings = [[self.point((x + u, z + height + v, d), weight)
                      for u, v in circle(rad, 20)]
                     for d, rad, weight in [(front, 51, .84), (front - 6, 44, .05),
                                            (front - 43, 44, 0), (front - 45, 40, 0)]]
            self.skin(rings, mat)
            self.cap(rings[-1], mat)
            sockets.append(rings[0][::-1])
            self.fastener(x, z + height, front - 45)
        self.cap(rows[-1], mat, sockets, scale=2.45 if holes else .85)

    def fastener(self, x, z, d):
        center = x, z, d
        self.turned(center, [(-1, 33, 0), (5, 33, 0), (7, 31, 0)], IRON, 12)
        self.turned(center, [(6, 23, 0), (9, 27, 0), (26, 27, 0), (30, 23, 0)],
                    ZINC, 6, phase=x * .029 + z * .038)

    def spring(self, z):
        self.plate(0, z, 0, 36, 990, 1060, 124, 5)
        for sign in (-1, 1):
            for offset in (-380, 0, 380):
                self.fastener(sign * 444, z + offset, 36)
            self.fastener(0, z + sign * 478, 36)
        # Hollow conical rubber body with integral flanges and molded parting lines.
        self.turned((0, z, 0), [
            (35, 413, .12), (43, 424, .5), (106, 424, .32), (117, 416, .52),
            (120, 372, .25), (127, 354, .01), (146, 340, .07),
            (171, 334, .24), (190, 330, .18), (194, 333, .42), (199, 332, .48),
            (203, 327, .2), (477, 259, .28), (536, 249, .18), (585, 250, .24),
            (590, 254, .48), (595, 254, .5), (599, 251, .17),
            (625, 254, .2), (647, 263, .13), (658, 281, .04),
            (662, 338, .33), (670, 346, .45), (750, 346, .24), (758, 339, .38),
            (758, 175, 0), (660, 175, .15), (585, 154, 0),
            (160, 229, .09), (35, 238, .02),
        ], RUBBER, 40, closed=True)
        for x, dz in circle(390, 10, .15):
            self.fastener(x, z + dz, 119)
        self.turned((0, z, 0), [(755, 365, .26), (760, 371, .72),
                                (778, 371, .22)], PAINT, 40)

    def chain(self, sign):
        x = sign * 592
        self.plate(x, 1010, 0, 34, 191, 348, 32, 5)
        for dz in (-120, 120):
            self.fastener(x, 1010 + dz, 34)
        start = Vector((x, 1010, 129))
        end = Vector((x, 392, 680))
        along = (end - start).normalized()
        across = Vector((1, 0, 0))
        for center, direction in [(start, -1), (end, 1)]:
            # Parallel cheek plates with a common retaining pin.
            for shift in (-61, 61):
                self.plate(x + shift, center.y, center.z + direction * 25 - 79,
                           center.z + direction * 25 + 79, 24, 144, 7, 3)
            self.turned(center, [(-85, 24, 0), (85, 24, 0)], IRON, 14, side=True)
            for shift in (-84, 84):
                self.turned(center, [(shift - 12, 33, 0), (shift + 8, 33, 0),
                                     (shift + 12, 29, 0)], ZINC, 6, side=True)

        # Straight sides and semi-circular crowns form interlocking oval links.
        pitch = ((end - start).length - 40) / 8
        for link in range(9):
            center = start + along * (20 + link * pitch)
            wide = across if link % 2 else along.cross(across)
            normal = wide.cross(along)
            rows = []
            for turn in (1, -1):
                for i in range(7):
                    t = math.pi * i / 6
                    delta = turn * (math.cos(t) * wide + math.sin(t) * along)
                    c = center + turn * 30 * along + 35 * delta
                    rows.append([self.point(c + a * delta + b * normal)
                                 for a, b in circle(13, 8)])
            self.skin(rows + rows[:1], ZINC)

    def build(self):
        for sign in (-1, 1):
            self.spring(sign * 640)
            self.chain(sign)
        self.plate(0, 0, 776, 805, 1350, 2690, 166, 6)
        self.plate(0, 0, 802, 929, 1306, 2646, 149, 9)
        self.plate(0, 0, 926, 960, 1350, 2690, 166, 6)
        for col in (-1, 0, 1):
            for row in (-1, 1):
                cuts = tuple(157 if (col, row) == corner else 28
                             for corner in [(1, -1), (1, 1), (-1, 1), (-1, -1)])
                self.plate(col * 427, row * 650, 959, 1044, 415, 1286, cuts, 12,
                           POLYMER, (-444, 0, 444))

        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata([(x * .001, -d * .001, z * .001) for x, z, d in self.xyz],
                         [], self.faces)
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", np.asarray(self.uvs, dtype=np.float32).ravel())
        mesh.polygons.foreach_set("use_smooth", np.array(self.soft, dtype=bool))
        bm = bmesh.new()
        bm.from_mesh(mesh)
        assert all(e.is_manifold for e in bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        bm.free()
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION", margin=.0016,
                                rotate=True, rotate_method="CARDINAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        mesh.polygons.foreach_set("material_index", np.asarray(self.parts, dtype=np.int32))
        return obj


def sample_atlas(mesh, assembly):
    """Recover positions on the five materials after the UVs are packed."""
    uv = np.array([v.uv for v in mesh.uv_layers.active.data], dtype=np.float32) * RES - .5
    coords = np.column_stack((assembly.xyz, assembly.edge)).astype(np.float32)
    data = np.zeros((RES, RES, 4), np.float32)
    kind = np.full((RES, RES), -1, np.int8)
    for tri in mesh.loop_triangles:
        tag = mesh.polygons[tri.polygon_index].material_index
        points = uv[list(tri.loops)]
        left, low = np.maximum(0, np.ceil(points.min(axis=0)).astype(int))
        right, high = np.minimum(RES, np.floor(points.max(axis=0)).astype(int) + 1)
        if left >= right or low >= high:
            continue
        a, b, c = points
        axes = np.array([b - a, c - a]).T
        if abs(np.linalg.det(axes)) < 1e-6:
            continue
        y, x = np.mgrid[low:high, left:right].astype(np.float32)
        ab = np.linalg.inv(axes) @ np.stack([(x - a[0]).ravel(), (y - a[1]).ravel()])
        weights = np.vstack((1 - ab.sum(axis=0), ab))
        inside = (weights.min(axis=0) >= -1e-6)
        xx = x.ravel()[inside].astype(int)
        yy = y.ravel()[inside].astype(int)
        data[yy, xx] = weights.T[inside] @ coords[list(tri.vertices)]
        kind[yy, xx] = tag
    return data, kind


def weather(mesh, assembly):
    """Paint salt, abrasion and splash marks in object space, across UV seams."""
    data, kind = sample_atlas(mesh, assembly)
    active = kind >= 0
    x, h, d, bevel = data[active].T
    component = kind[active]
    rng = np.random.default_rng(932)
    table = rng.standard_normal((179, 179), dtype=np.float32)

    def field(u, v):
        i = np.floor(u).astype(np.int32)
        j = np.floor(v).astype(np.int32)
        a, b = u - i, v - j
        row1 = (1 - a) * table[i % 179, j % 179] + a * table[(i + 1) % 179, j % 179]
        row2 = (1 - a) * table[i % 179, (j + 1) % 179] + a * table[(i + 1) % 179, (j + 1) % 179]
        return row1 + b * (row2 - row1)

    # Two skewed projections keep the marks legible along the edges as well.
    u, v = x + d * .65, h - d * .32
    patches = field(u / 137, v / 141)
    erosion = field((x - d * .82) / 23, (h + d * .33) / 21)
    grain = field(u / 6, v / 7) + rng.standard_normal(len(u), dtype=np.float32) * .45
    drip = field(u / 10, v / 160)
    rub = field(x / 245, (h - .068 * x + 1.8 * patches) / 4)
    smear = field(x / 318, (h - .067 * x) / 33)
    palette = np.array([[23, 60, 75], [244, 164, 17], [34, 40, 43],
                        [163, 170, 173], [77, 84, 90]], dtype=np.float32)
    rgb = palette[component]
    panel = component == PAINT
    pad = component == POLYMER
    cone = component == RUBBER
    # Two high-visibility bands around the steel edge.
    band = panel & (d > 785) & (abs(h) > 950) & (abs(h) < 1050)
    rgb[band] = (239, 170, 47)
    # Rust forms near the exposed edges and weeps from the anchor bolts.
    edge = np.minimum(495 - abs(x), 530 - abs(abs(h) - 640))
    rear = (d < 37) & (abs(x) < 496)
    from_anchor = np.exp(-((abs(x) - 444 + 4 * patches) / 14)**2)
    stain = from_anchor * np.exp(-((h - 580 + 190) % 380) / 140)
    bevel[rear] *= .55 + .45 * np.clip(1 - edge[rear] / 75, 0, 1)
    rgb[rear] += (stain[rear] * .9)[:, None] * [82, -10, -26]
    chipped = panel & (bevel + .23 * erosion + .14 * patches + .13 * grain > 1.01)
    rgb[chipped] = (126, 72, 40)
    rgb[chipped & (erosion + grain > 1.7)] = (144, 147, 140)
    rgb += (patches * 5 + grain * 4 + erosion * 4 + drip * 3)[:, None]
    rgb[cone] += (bevel[cone, None] * 18 - 6)
    # Vertical movement leaves long tracks. Horizontal scuffs follow the ferry.
    scuff = np.clip((.38 * rub + .32 * smear + .19 * patches + .14 * grain - .26) * 1.5, 0, .85)
    scuff *= np.exp(-((h + 160) / 765)**4)
    scuff += np.clip(.32 * drip + .14 * grain - .3, 0, .32)
    scuff *= pad & (d > 1032)
    rgb += (np.array([69, 71, 65]) - rgb) * scuff[:, None]
    rgb[pad] += bevel[pad, None] * [7, 11, 19]
    rgb[pad & (d < 1020)] *= .76
    # A muted tide stain along the lower part.
    water = np.clip((-h - 820 + patches * 45 + 12 * erosion) / 290, 0, 1)
    rgb *= 1 - water[:, None] * [.28, .18, .08]
    pixels = np.zeros((RES, RES, 3), np.uint8)
    # Limit entropy of the finest salt grain for a compact lossless atlas.
    pixels[active] = np.clip(np.rint(rgb / 7) * 7, 3, 255).astype(np.uint8)
    for _ in range(4):
        previous = active.copy()
        for axis in (0, 1):
            for shift in (-1, 1):
                margin = np.roll(previous, shift, axis) & ~active
                pixels[margin] = np.roll(pixels, shift, axis)[margin]
                active |= margin
    return pixels


def materials(obj, colors):
    # Encode the sRGB atlas once, then share its packed image across five slots.
    import struct
    import zlib

    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    with TemporaryDirectory() as folder:
        path = Path(folder) / "Fender.png"
        header = struct.pack(">2I5B", RES, RES, 8, 2, 0, 0, 0)
        payload = b"".join(b"\0" + row.tobytes() for row in reversed(colors))
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + block(b"IHDR", header)
                         + block(b"IDAT", zlib.compress(payload, 8)) + block(b"IEND", b""))
        image = bpy.data.images.load(str(path))
        image.pack()
        image.filepath_raw = image.packed_files[0].filepath = "//Fender.png"
    for name, base, metal, rough in [
        ("Quay blue enamel", (.024, .065, .09), .19, .42),
        ("Amber polyethylene", (.88, .42, .014), 0, .52),
        ("Molded rubber", (.022, .025, .034), 0, .67),
        ("Galvanized steel", (.37, .405, .415), .83, .4),
        ("Darkened hardware", (.075, .09, .1), .72, .5)
    ]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = (*base, 1)
        tree = mat.node_tree
        shader = tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*base, 1)
        shader.inputs["Metallic"].default_value = metal
        shader.inputs["Roughness"].default_value = rough
        texture = tree.nodes.new("ShaderNodeTexImage")
        texture.location = (-530, 330)
        texture.image = image
        tree.links.new(texture.outputs[0], shader.inputs["Base Color"])
        obj.data.materials.append(mat)


def render(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 14
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x, scene.render.resolution_y = 960, 1080
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(RENDER)
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (.52, .63, .72, 1)
    bg.inputs[1].default_value = .53
    bpy.ops.mesh.primitive_plane_add(size=300, location=(0, 0, -1.346))
    mat = bpy.data.materials.new("Stage")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.075, .113, .145, 1)
    bpy.context.object.data.materials.append(mat)

    def aim(obj):
        obj.rotation_euler = (Vector((0, -.575, -.055)) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(5.87, -6.12, 2.14))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 84
    aim(scene.camera)
    for position, size, power, tint in [
        ((-3.1, -4.4, 4), 3.8, 555, (1, .88, .78)),
        ((1.1, 2.5, 3.2), 2.8, 710, (.74, .85, 1)),
        ((3.2, -1.9, .6), 2, 205, (.93, .97, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=position)
        lamp = bpy.context.object
        aim(lamp)
        lamp.data.energy = power
        lamp.data.color = tint
        lamp.data.size = size
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    LIBRARY.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    assembly = Assembly()
    obj = assembly.build()
    materials(obj, weather(obj.data, assembly))
    obj.asset_mark()
    obj["asset_id"] = ID
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "TEXTURE"
                view.region_3d.view_distance = 4.3
                view.region_3d.view_location = (0, -.56, 0)
                view.region_3d.view_rotation = Vector((5, -6, 2)).to_track_quat("Z", "Y")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True)
    entry = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": LIBRARY.relative_to(PACK.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(value, 4) for value in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "wall-center"
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)
    render(scene)
    bpy.ops.wm.open_mainfile(filepath=str(LIBRARY))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(RENDER))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)


if __name__ == "__main__":
    main()
