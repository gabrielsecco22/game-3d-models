"""Build a suspended pilot ladder in Blender 4.5 LTS. Geometry is authored in mm."""
from pathlib import Path
from math import cos, sin, tau, pi, dist
from tempfile import TemporaryDirectory
import json
import struct
import zlib

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

PACK = Path(__file__).resolve().parents[1]
SLUG = "pilot-ladder"
NAME = "Pilot Ladder"
BLEND = PACK / "library" / (SLUG + ".blend")
GLB = PACK / "exports" / (SLUG + ".glb")
STILL = PACK / "preview.png"
DESCRIPTION = ("Suspended nine-step pilot ladder with paired manila ropes, steel thimbles, "
               "seized chocks, a hardwood spreader and four ribbed rubber steps.")
TAGS = ["marine", "pilot transfer", "boarding", "rope", "ladder"]
WOOD, RUBBER, ROPE, CHOCK, SEIZING, MARKER, METAL = range(7)
LEVELS = [-350 - 330 * i for i in range(9)]
UP = Vector((0, 0, 1))
EYE_X = Vector((cos(.35), sin(.35), 0))
EYE_NORMAL = UP.cross(EYE_X)


def rounded_rect(x, y, w, d, r, segments=3):
    for q in range(4):
        a = x + (w - r) * (1 if q in (0, 3) else -1)
        b = y + (d - r) * (1 if q in (0, 1) else -1)
        for k in range(segments + 1):
            angle = .5 * pi * (q + k / segments)
            yield (a + r * cos(angle), b + r * sin(angle))


def circle(x, y, radius, count=12):
    return [(x + radius * cos(tau * k / count), y + radius * sin(tau * k / count))
            for k in range(count)]


class Ladder:
    def __init__(self):
        self.points = []
        self.faces = []
        self.uv = []
        self.slots = []
        self.smooth = []
        self.valleys = set()
        self.offset = (0, 0)

    def vertex(self, xyz):
        self.points.append(Vector(xyz))
        return len(self.points) - 1

    def row(self, xy, z):
        return [self.vertex((x, y, z)) for x, y in xy]

    def face(self, ids, mat, coords=None, smooth=False):
        if coords is None:
            coords = [self.points[i].xy for i in ids]
        # One tile covers a board, a turn of rope lay or a small area of rubber.
        w, h = {WOOD: (1280, 320), ROPE: (67, 102), RUBBER: (320, 160)}.get(mat, (125, 125))
        self.faces.append(ids)
        self.slots.append(mat)
        self.smooth.append(smooth)
        self.uv.extend([(x / w + self.offset[0], y / h + self.offset[1]) for x, y in coords])

    def bridge(self, a, b, mat, smooth=True, v=0, length=None, circumference=None):
        u = 0
        if length is None:
            length = dist(self.points[a[0]], self.points[b[0]])
        for i in range(len(a)):
            j = (i + 1) % len(a)
            span = dist(self.points[a[i]], self.points[a[j]])
            if circumference:
                span = circumference / len(a)
            coords = [(u, v), (u + span, v), (u + span, v + length), (u, v + length)]
            self.face([a[i], a[j], b[j], b[i]], mat, coords, smooth)
            u += span
        return v + length

    def deck(self, borders, mat, top):
        """Fill a planar step face, keeping all bores and tread recesses open."""
        ids = [i for loop in borders for i in loop]
        pts = [self.points[i].xy for i in ids]
        edges = []
        n = 0
        for border in borders:
            size = len(border)
            edges.extend((n + i, n + (i + 1) % size) for i in range(size))
            n += size
        _, _, triangles, source, _, _ = delaunay_2d_cdt(pts, edges, [], 1, .00001)
        for tri in triangles:
            face = [ids[source[i][0]] for i in tri]
            center = sum((self.points[i].xy for i in face), Vector((0, 0))) / 3
            # CDT mode 1 fills interiors too. Ignore any face inside a convex cutout.
            if any(all((self.points[j].xy - self.points[i].xy).cross(center - self.points[i].xy) >= 0
                       for i, j in zip(hole, hole[1:] + hole[:1])) for hole in borders[1:]):
                continue
            self.face(face if top else face[::-1], mat)

    def step(self, number, z):
        mat = WOOD if number < 5 else RUBBER
        half = 900 if number == 4 else 270
        self.offset = (number * .31, number * .187)
        rings = [self.row(rounded_rect(0, 0, half - bevel, 63 - bevel, 11 - bevel), z + height)
                 for height, bevel in ((-17, 4), (-16, 1.5), (-13, 0), (13, 0), (16, 1.5), (17, 4))]
        v = 0
        for a, b in zip(rings, rings[1:]):
            v = self.bridge(a, b, mat, v=v)
        top, bottom = [rings[-1]], [rings[0]]
        for x in (-230, 230):
            for y in (-33, 33):
                hole = [self.row(circle(x, y, radius), z + height)
                        for height, radius in ((17, 14), (15, 12), (-15, 12), (-17, 14))]
                top.append(hole[0])
                bottom.append(hole[-1])
                for a, b in zip(hole, hole[1:]):
                    self.bridge(a, b, mat)
        # Milled grooves in the wood and raised bars molded into the rubber.
        for y in range(-45, 46, 15):
            depth = -3 if mat == WOOD else 3
            width = 3.1 if mat == WOOD else 4.8
            def tread(w, x, h):
                return self.row([(-x, y-w), (x, y-w), (x, y+w), (-x, y+w)], h)
            rim = tread(width, 190, z + 17)
            inner = tread(width - 1.6, 188, z + 17 + depth)
            top.append(rim)
            self.bridge(rim, inner, mat, False)
            self.face(inner, mat)
        self.deck(top, mat, True)
        self.deck(bottom, mat, False)

    def wedge(self, x, z, sign):
        profile = [(16, 23, 22), (19, 24, 22), (25, 24, 21.5),
                   (59, 14, 5), (65, 11, 2.8)]
        if sign < 0:
            profile.reverse()
        rings = [self.row(rounded_rect(x, 0, w, d, min(3, d * .8), 1), z + sign * h)
                 for h, w, d in profile]
        for a, b in zip(rings, rings[1:]):
            self.bridge(a, b, CHOCK, False)
        self.face(rings[0][::-1], CHOCK)
        self.face(rings[-1], CHOCK)

    def bind(self, center, along, turns, marked=False, single=False):
        """Stack close, rounded turns of marline around one rope or a pinched pair."""
        across = UP.cross(along)
        profile = [(-.5, 11.75), (0, 14.1)]
        last = None
        v = 0
        for i in range(turns + 1):
            mat = MARKER if marked and i not in (0, turns) else SEIZING
            for dh, radius in (profile if i < turns else profile[:1]):
                z = (i + dh - (turns - 1) * .5) * 5.1
                ring = []
                for side in (1, -1):
                    for k in range(4 if single else 5):
                        angle = pi * (k / 4 - .5)
                        a = side * (radius * cos(angle) + (0 if single else 10.8))
                        b = side * radius * sin(angle)
                        ring.append(self.vertex(center + a * along + b * across + z * UP))
                # A normal split at the valley keeps each wrap round in the light.
                if dh == -.5:
                    self.valleys.update(tuple(sorted(pair)) for pair in zip(ring, ring[1:] + ring[:1]))
                if last is None:
                    self.face(ring[::-1], mat)
                else:
                    v = self.bridge(last, ring, mat, v=v)
                last = ring
        self.face(last, mat)
        if not single:
            # Tuck the seizing end back under the outer two turns.
            length = turns * 2.55
            lead = [(7.5, -6, -length), (13.9, -6, -length + 1),
                    (14.7, 0, 0), (13.9, 6, length - 1), (7.5, 6, length)]
            tuck = [center - across * a + along * b + UP * h for a, b, h in lead]
            self.sweep(tuck, circle(0, 0, 1.8, 5), SEIZING, along)

    def sweep(self, path, shape, mat, axis, smooth=True):
        """Parallel-transport the section, measuring V along the rope centerline."""
        side = axis
        v = 0
        for n, point in enumerate(path):
            tangent = (path[min(n+1, len(path)-1)] - path[max(0, n-1)]).normalized()
            side = (side - side.dot(tangent) * tangent).normalized()
            other = tangent.cross(side)
            ring = [self.vertex(point + a * side + b * other) for a, b in shape]
            if n:
                v = self.bridge(previous, ring, mat, smooth, v, dist(point, path[n-1]),
                                67 if mat == ROPE else None)
            else:
                self.face(ring[::-1], mat, shape[::-1])
            previous = ring
        self.face(previous, mat, shape)

    def rig(self, x):
        origin = Vector((x, 0, 0))
        self.offset = (.09 * x, 0)
        for index, z in enumerate(LEVELS):
            for sign in (-1, 1):
                self.wedge(x, z, sign)
                self.bind(origin + UP * (z + sign * 93), Vector((0, 1, 0)), 5,
                          marked=(index % 3 == 0 and sign > 0))

        def leg(sign):
            line = [Vector((x, sign * 13.8, LEVELS[-1] - 155))]
            self.bind(line[0] + UP * 14, Vector((0, 1, 0)), 4, single=True)
            for z in reversed(LEVELS):
                for dz in (-105, -76, -57, -23, 23, 57, 76, 105):
                    offset = {105: 10.8, 76: 10.8, 57: 16.7, 23: 33}[abs(dz)]
                    line.append(Vector((x, sign * offset, z + dz)))
            # Turn each pair toward the plane of its steel thimble.
            for angle, h in ((1.23, -212), (.78, -183), (.35, -154), (.35, -106)):
                line.append(origin + sign * 10.8 * Vector((cos(angle), sin(angle), 0)) + h * UP)
            return line

        def eye(sign):
            return [origin + sign * w * EYE_X + h * UP for w, h in
                    ((15, -87), (26, -61), (36, -36), (42, -16))]

        crown = [origin + 44 * (-cos(pi*i/16) * EYE_X + sin(pi*i/16) * UP) for i in range(17)]
        eye_path = eye(-1) + crown + eye(1)[::-1]
        self.sweep(leg(-1) + eye_path + leg(1)[::-1], circle(0, 0, 10.7), ROPE, EYE_NORMAL)
        channel = [(-13, -2), (-13, -8), (-9, -14), (9, -14), (13, -8),
                   (13, -2), (10, -2), (9, -6), (6, -10), (-6, -10), (-9, -6), (-10, -2)]
        self.sweep(eye_path, channel, METAL, EYE_NORMAL)
        self.bind(origin - UP * 130, EYE_X, 8, marked=True)

    def object(self):
        for index, z in enumerate(LEVELS):
            self.step(index, z)
        for x in (-230, 230):
            self.rig(x)
        data = bpy.data.meshes.new(NAME)
        data.from_pydata([p * .001 for p in self.points], [], self.faces)
        data.update()
        uv_map = data.uv_layers.new(name="Surface")
        uv_map.data.foreach_set("uv", np.asarray(self.uv, dtype=np.float32).ravel())
        for material in materials():
            data.materials.append(material)
        data.polygons.foreach_set("material_index", self.slots)
        data.polygons.foreach_set("use_smooth", self.smooth)
        # MikkTSpace needs triangles or quads. Keep the editable quad strips intact.
        editable = bmesh.new()
        editable.from_mesh(data)
        for edge in editable.edges:
            if tuple(sorted(v.index for v in edge.verts)) in self.valleys:
                edge.smooth = False
        caps = [face for face in editable.faces if len(face.verts) > 4]
        bmesh.ops.triangulate(editable, faces=caps)
        editable.to_mesh(data)
        editable.free()
        data.update()
        data.calc_loop_triangles()
        obj = bpy.data.objects.new(NAME, data)
        bpy.context.collection.objects.link(obj)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        obj["asset_id"] = SLUG
        obj["suspension_spacing_m"] = .46
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        bpy.context.view_layer.update()
        return obj


def textures():
    """Generate seamless, reusable tiles in sRGB and a tangent-space normal map."""
    rng = np.random.default_rng(1084)

    def tile(width, height):
        return np.meshgrid((np.arange(width) + .5) / width, (np.arange(height) + .5) / height)

    def noise(u, v, cols, rows):
        grid = rng.uniform(-1, 1, (rows, cols))
        a, b = (u * cols) % cols, (v * rows) % rows
        i, j = np.floor(a).astype(int), np.floor(b).astype(int)
        a -= i
        b -= j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        bottom = grid[j, i] * (1 - a) + grid[j, (i + 1) % cols] * a
        top = grid[(j + 1) % rows, i] * (1 - a) + grid[(j + 1) % rows, (i + 1) % cols] * a
        return bottom * (1 - b) + top * b

    def tint(rgb, signal, gains):
        return np.clip(rgb + signal[:, :, None] * np.array(gains), 0, 255).astype(np.uint8)

    u, v = tile(2048, 512)
    growth = v + .014 * noise(u, v, 3, 4) + .007 * np.cos(tau * (u + 2 * v))
    growth += .003 * noise(u, v, 9, 14)
    rings = .5 + .5 * np.cos(tau * (growth * 34 + .67 * noise(u, growth, 2, 7)))
    streak = noise(u, growth, 12, 190)
    pores = noise(u, growth, 127, 338)
    wood = (23 * noise(u, growth, 4, 12) + 11 * noise(u, growth, 5, 57) - 19 * rings**6
            + 14 * streak + 17 * pores + 7 * noise(u, v, 590, 384) - 15 * (pores > .51))
    timber = tint([196, 136, 78], wood, [.96, 1.06, .91])

    u, v = tile(256, 512)
    phase = 3 * (u - v) + .024 * noise(u, v, 5, 8)
    crown = (.5 + .5 * np.cos(tau * phase)) ** .45
    fiber = np.cos(tau * (43 * u + 13 * v + .31 * noise(u, v, 14, 20)))
    grain = rng.uniform(-1, 1, u.shape)
    yarn = 14 * fiber + 18 * noise(u + v, v, 32, 58) + 11 * grain
    manila = tint([220, 192, 146], yarn + 125 * (crown - .9), [1., 1., .9])
    relief = 2.4 * crown + .076 * fiber + .027 * grain
    normal = np.stack([(np.roll(relief, 1, axis=i) - np.roll(relief, -1, axis=i)) * (1.9 if i == 1 else 2.5)
                       for i in (1, 0)] + [np.ones_like(u)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    twist = np.uint8(127.5 + 127.5 * normal)

    u, v = tile(512, 256)
    speckle = 9 * noise(u, v, 10, 5) + 5 * noise(u, v, 85, 32)
    speckle += 9 * rng.uniform(-1, 1, u.shape) + 27 * (noise(u, v, 320, 160) > .74)
    rubber = tint([48, 54, 58], speckle, [1, 1, 1])
    return timber, rubber, manila, twist


def png(array):
    """Write compact, lossless RGB pixels without any external image utilities."""
    def block(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data)))
    rows, cols, _ = array.shape
    payload = b"".join(b"\0" + r.tobytes() for r in array[::-1])
    return (b"\x89PNG\r\n\x1a\n" +
            block(b"IHDR", struct.pack(">IIBBBBB", cols, rows, 8, 2, 0, 0, 0)) +
            block(b"IDAT", zlib.compress(payload, 8)) + block(b"IEND", b""))


def materials():
    timber, rubber, manila, twist = textures()
    specs = [
        ("Sawn hardwood", (.55, .30, .12), .62, timber),
        ("Vulcanized rubber", (.03, .04, .045), .71, rubber),
        ("Manila", (.63, .41, .21), .83, manila),
        ("Safety orange chocks", (.89, .107, .009), .43, None),
        ("Navy marline", (.009, .029, .047), .63, None),
        ("Measuring bands", (.975, .43, .014), .50, None),
        ("Galvanized thimble", (.46, .55, .63), .32, None),
    ]
    with TemporaryDirectory() as tmp:
        for index, (name, color, rough, pixels) in enumerate(specs):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            mat.diffuse_color = (*color, 1)
            shader = mat.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value = (*color, 1)
            shader.inputs["Roughness"].default_value = rough
            if index == METAL:
                shader.inputs["Metallic"].default_value = .85

            def paint(tile, suffix, space, location):
                file = Path(tmp) / (name + suffix + ".png")
                file.write_bytes(png(tile))
                node = mat.node_tree.nodes.new("ShaderNodeTexImage")
                node.location = location
                node.image = bpy.data.images.load(str(file))
                node.image.colorspace_settings.name = space
                node.image.pack()
                node.image.filepath_raw = "//" + file.name
                node.image.packed_files[0].filepath = "//" + file.name
                return node.outputs["Color"]

            link = mat.node_tree.links.new
            if pixels is not None:
                link(paint(pixels, " color", "sRGB", (-600, 260)), shader.inputs["Base Color"])
            if index == ROPE:
                normal = mat.node_tree.nodes.new("ShaderNodeNormalMap")
                normal.location = (-320, -130)
                link(paint(twist, " lay", "Non-Color", (-600, -130)), normal.inputs["Color"])
                link(normal.outputs["Normal"], shader.inputs["Normal"])
            yield mat


def studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 14
    scene.cycles.max_bounces = 5
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 984
    scene.render.resolution_y = 1440
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(STILL)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.use_nodes = True
    env = scene.world.node_tree.nodes["Background"]
    env.inputs["Strength"].default_value = .27
    env.inputs["Color"].default_value = (.50, .63, .82, 1)
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, .37, -1.5), rotation=(pi/2, 0, 0))
    wall = bpy.data.materials.new("Slate")
    wall.use_nodes = True
    shader = wall.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.034, .062, .080, 1)
    shader.inputs["Roughness"].default_value = .94
    bpy.context.object.data.materials.append(wall)
    target = Vector((0, 0, -1.546))

    def aim(obj):
        obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=target + Vector((3.6, -7.8, 4.72)))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 3.22
    scene.camera = camera
    aim(camera)
    for pos, energy, size, tint in [
        ((-2.8, -3.6, 1.1), 430, 1.65, (1, .83, .67)),
        ((2.3, -1.3, -1.1), 165, 1.8, (.67, .83, 1)),
        ((-1.7, -.62, .96), 91, .95, (1, .88, .66)),
        ((-1.7, -1.4, -3.4), 82, 1.35, (.72, .87, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        lamp = bpy.context.object
        lamp.data.energy = energy
        lamp.data.shape = "DISK"
        lamp.data.size = size
        lamp.data.color = tint
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = "METRIC"
    obj = Ladder().object()
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    entry = {
        "id": SLUG, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(PACK.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(v, 4) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "suspension-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                view = space.region_3d
                view.view_distance = 4.3
                view.view_location.z = -1.546
                view.view_rotation = Vector((-2, 6, -2.5)).to_track_quat("-Z", "Y")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_yup=True,
                              export_extras=True, export_tangents=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(STILL))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
