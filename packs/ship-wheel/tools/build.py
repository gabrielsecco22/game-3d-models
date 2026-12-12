"""Build an original 420 mm marine steering wheel with Blender 4.5 LTS."""
import json
from math import cos, sin, radians, pi, tau, dist
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IDENT = "ship-wheel"
LABEL = "Ship Wheel"
DESCRIPTION = (
    "Five slotted stainless spokes, a molded grip with a center index, "
    "a spinner knob and a compass rose inlay. Steers around Blender Y or glTF Z."
)
TAGS = ["marine", "bridge", "helm", "steering wheel", "spinner knob"]
BINARY = ROOT / "exports" / (IDENT + ".glb")
LIBRARY = ROOT / "library" / (IDENT + ".blend")
PICTURE = ROOT / "preview.png"

# Materials are identified by these indices in both the mesh and the builder.
STEEL, BRUSH, GRIP, DARK, AMBER, SHADOW = range(6)


def texture(material, data, name):
    """Pack a portable linear RGB map. Keep its source name relative after packing."""
    with TemporaryDirectory() as folder:
        filename = name + ".png"
        path = str(Path(folder) / filename)
        src = bpy.data.images.new(name, data.shape[1], data.shape[0], alpha=False)
        src.colorspace_settings.name = "Non-Color"
        rgba = np.ones((*data.shape[:2], 4), dtype=np.float32)
        rgba[:, :, :3] = data
        src.pixels.foreach_set(rgba.ravel())
        src.filepath_raw = path
        src.file_format = "PNG"
        src.save()
        bpy.data.images.remove(src)
        img = bpy.data.images.load(path)
        img.colorspace_settings.name = "Non-Color"
        img.pack()
        img.filepath_raw = "//" + filename
        img.packed_files[0].filepath = img.filepath_raw
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.location = (-760, 120)
    return node.outputs["Color"]


def finishes():
    rng = np.random.default_rng(245)
    for index, (name, color, metallic, roughness) in enumerate([
        ("Helm | Mirror steel", (.68, .74, .78), 1, .175),
        ("Helm | Satin steel", (.55, .61, .66), 1, .305),
        ("Helm | Molded graphite", (.020, .027, .036), 0, .51),
        ("Helm | Blue-black anodizing", (.019, .038, .058), .69, .32),
        ("Helm | Saffron enamel", (.97, .28, .014), .18, .27),
        ("Helm | Socket recess", (.004, .006, .009), .36, .59),
    ]):
        mat = bpy.data.materials.new(name)
        mat.use_backface_culling = True
        mat.diffuse_color = (*color, 1)
        mat.metallic = metallic
        mat.roughness = roughness
        mat.use_nodes = True
        tree = mat.node_tree
        bsdf = tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = mat.diffuse_color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if index == BRUSH:
            # Horizontal grain follows the UVs of the spoke faces and turned rings.
            grain = rng.normal(size=(1024, 1024)).astype(np.float32)
            broad = sum(np.roll(grain, i, 1) for i in range(20)) / 20 ** .5
            orm = np.ones((1024, 1024, 3), dtype=np.float32)
            orm[:, :, 1] = np.rint(np.clip(20 + broad * 1.7 + grain * .7, 15, 26)) / 64
            split = tree.nodes.new("ShaderNodeSeparateColor")
            split.location = (-430, 120)
            tree.links.new(texture(mat, orm, "Helm satin finish"), split.inputs[0])
            for channel, prop in [(1, "Roughness"), (2, "Metallic")]:
                tree.links.new(split.outputs[channel], bsdf.inputs[prop])
        elif index == GRIP:
            # A fine stipple remains visible at cockpit viewing distances.
            h = rng.normal(size=(1024, 1024)).astype(np.float32)
            xy = [(np.roll(h, 1, ax) - np.roll(h, -1, ax)) * .039 for ax in (1, 0)]
            vec = np.stack([*xy, np.ones_like(h)], axis=2)
            vec = np.rint(vec * 44) / 44
            normals = vec / np.linalg.norm(vec, axis=2, keepdims=True)
            normal = tree.nodes.new("ShaderNodeNormalMap")
            normal.location = (-420, 120)
            tree.links.new(texture(mat, normals * .5 + .5, "Helm stipple"), normal.inputs["Color"])
            tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
        yield mat


class Wheel:
    """Build in millimeters in the face plane. Depth is positive toward the operator."""
    def __init__(self):
        self.points, self.faces, self.uvs, self.ids, self.smooth = [], [], [], [], []

    def point(self, x, y, depth):
        self.points.append((x, y, depth))
        return len(self.points) - 1

    def face(self, verts, uv, finish, smooth=True):
        self.faces.append(verts)
        self.uvs.extend(uv)
        self.ids.append(finish)
        self.smooth.append(smooth)

    def planar(self, verts, finish, sign=1, turn=0):
        # Project along the spindle axis. Rotate each spoke into its own grain direction.
        coords = []
        for i in verts:
            x, y, _ = self.points[i]
            coords.append((x * cos(turn) + y * sin(turn), sign * (y * cos(turn) - x * sin(turn))))
        if len(verts) > 4:
            # Triangle fans let the exporter compute a consistent tangent basis.
            center = self.point(*np.mean([self.points[i] for i in verts], axis=0))
            mid = tuple(np.mean(coords, axis=0))
            for i, vertex in enumerate(verts):
                self.face((center, verts[i-1], vertex), (mid, coords[i-1], coords[i]), finish, False)
        else:
            self.face(verts, coords, finish, False)

    def band(self, a, b, mat, v=0, arc=None, smooth=True, split=1):
        """Connect two closed loops and return the next strip coordinate."""
        n = len(a)
        if arc is None:
            arc = [0]
            for i in range(n):
                arc.append(arc[-1] + dist(self.points[a[i]], self.points[a[(i+1) % n]]))
        v2 = v + dist(self.points[a[0]], self.points[b[0]])
        for i in range(n):
            j = (i+1) % n
            start = (i // (n // split)) * (n // split)
            u, u2 = arc[i] - arc[start], arc[i+1] - arc[start]
            self.face((a[i], a[j], b[j], b[i]), ((u, v), (u2, v), (u2, v2), (u, v2)), mat, smooth)
        return v2

    def turn(self, center, profile, sides, hollow=False, angle=0):
        # A profile gives (radius, depth, finish of the outgoing surface).
        x, y = center
        rings = []
        for radius, depth, _ in profile:
            rings.append([self.point(x + radius*cos(angle + tau*i/sides),
                                     y + radius*sin(angle + tau*i/sides), depth)
                          for i in range(sides)])
        if hollow:
            rings.append(rings[0])
        else:
            self.planar(rings[0][::-1], profile[0][2], -1)
            self.planar(rings[-1], profile[-1][2])
        arc = np.linspace(0, tau * max(p[0] for p in profile), sides + 1)
        v = 0
        for i, (a, b) in enumerate(zip(rings, rings[1:])):
            v = self.band(a, b, profile[i][2], v, arc, sides > 6)

    def rim(self):
        # A narrow registration band sits exactly at twelve o'clock.
        # The raised shoulders at both edges retain the enamel insert.
        count = 180
        cross = 24
        rings = []
        for j in range(cross):
            phi = tau * j / cross
            ring = []
            for i in range(count):
                theta = pi/2 + tau * (i - 3) / count
                # Gently scallop the back for the fingertips, leaving the face smooth.
                recess = (1 + cos(30 * theta)) * 1.35 * max(0, -sin(phi)) ** 2
                crown = .38 if i in (1, 5) else .0
                r = 194 + (16 + crown) * cos(phi)
                depth = 63 + (18 + crown) * sin(phi) + recess
                ring.append(self.point(r*cos(theta), r*sin(theta), depth))
            rings.append(ring)
        arc = np.linspace(0, tau * 194, count + 1)
        v = 0
        for j, a in enumerate(rings):
            start = len(self.ids)
            v = self.band(a, rings[(j+1) % cross], GRIP, v, arc, split=4)
            self.ids[start:start+6] = [STEEL, GRIP, AMBER, AMBER, GRIP, STEEL]

    def spoke(self, theta):
        # A tapered capsule between two tangent semicircles surrounds a through slot.
        def loop(inner, inset, high):
            ends = [(133, 5), (78, 8)] if inner else [(181, 15), (44, 21)]
            verts = []
            for j, (cx, radius) in enumerate(ends):
                for i in range(11):
                    phi = -pi/2 + (j + i/10)*pi
                    x = cx + (radius + inset)*cos(phi)
                    y = (radius + inset)*sin(phi)
                    verts.append(self.point(x*cos(theta) - y*sin(theta),
                                            y*cos(theta) + x*sin(theta),
                                            29 + .242*(x-44) + high))
            return verts

        flat = {}
        for inner in [False, True]:
            s = -1 if inner else 1
            rings = [loop(inner, inset*s, depth*s) for inset, depth in
                     [(-1.7, -4.5), (-.51, -4.01), (0, -2.8), (0, 2.8),
                      (-.51, 4.01), (-1.7, 4.5)]]
            v = 0
            for a, b in zip(rings, rings[1:]):
                v = self.band(a, b, STEEL, v)
            flat[inner] = rings[0], rings[-1]
        for side, sign in ((0, -1), (1, 1)):
            a = flat[False][side]
            b = flat[True][1-side]
            for i in range(len(a)):
                j = (i+1) % len(a)
                face = [a[i], a[j], b[j], b[i]]
                self.planar(face[::sign], BRUSH, sign, theta)

    def screw(self, center, depth, angle):
        # A relieved countersink and an actual six-sided socket.
        self.turn(center, [(6.1, depth-1, DARK), (6.1, depth+.12, DARK),
                           (5.7, depth+.42, SHADOW), (5.1, depth+.42, SHADOW)], 24)
        x, y = center
        rings = []
        for radius, height, is_hex in [(4.9, .32, False), (4.9, .82, False), (4.1, 1.36, False),
                                       (3.5, 1.37, False), (2.58, 1.37, True),
                                       (2.15, .98, True), (2.15, .52, True)]:
            loop = []
            for i in range(24):
                if is_hex:
                    a = angle + (i//4)*tau/6
                    b = a + tau/6
                    t = (i%4)/4
                    dx, dy = (1-t)*cos(a) + t*cos(b), (1-t)*sin(a) + t*sin(b)
                else:
                    dx, dy = cos(angle+i*tau/24), sin(angle+i*tau/24)
                loop.append(self.point(x+radius*dx, y+radius*dy, depth+height))
            rings.append(loop)
        self.planar(rings[0][::-1], SHADOW, -1)
        arc = np.linspace(0, tau*4.9, 25)
        v = 0
        for i, mat in enumerate([STEEL, STEEL, BRUSH, BRUSH, STEEL, SHADOW]):
            v = self.band(rings[i], rings[i+1], mat, v, arc, i < 2)
        self.planar(rings[-1], SHADOW)

    def hub(self):
        # Shaft socket at the mounting plane, hub, gasket, bolted retaining plate.
        self.turn((0, 0), [
            (26, 0, STEEL), (28, 1.5, BRUSH), (28, 11, STEEL), (31, 14, STEEL),
            (43, 18, STEEL), (52, 19.5, BRUSH), (53, 21, STEEL), (53, 24, DARK),
            (51, 25, DARK), (51, 35, DARK), (12, 35, DARK), (12, 1, STEEL),
            (13, 0, BRUSH)
        ], 64, True)
        self.turn((0, 0), [
            (54, 34, DARK), (56, 35, DARK), (56, 37, STEEL), (55.1, 38, STEEL),
            (55, 39, STEEL), (55.8, 39.8, STEEL), (55.8, 41, STEEL),
            (54, 42.8, BRUSH), (52, 43, BRUSH), (38, 43, DARK),
            (36, 42, DARK), (35, 39, DARK)
        ], 72)
        for i in range(5):
            angle = pi/2 + i*tau/5
            self.screw((46*cos(angle), 46*sin(angle)), 43, i*.33)
        self.turn((0, 0), [
            (37, 41.5, DARK), (38.5, 43, DARK), (38.5, 44, STEEL), (37.6, 45.5, STEEL),
            (36, 46.1, DARK), (34, 46.1, DARK), (33.5, 46.5, AMBER), (32.8, 46.5, DARK),
            (32, 46.5, DARK), (31, 47, DARK)
        ], 72)
        self.compass()

    def compass(self):
        # An eight-point mariner's rose with alternating polished and satin facets.
        top, bottom = [], []
        for i in range(16):
            theta = pi/2 + i*tau/16
            radius = 7 if i%2 else 16 if i%4 else 24
            x, y = radius*cos(theta), radius*sin(theta)
            top.append(self.point(x, y, 47.32 if i%2 else 47.55))
            bottom.append(self.point(x, y, 46.8))
        center = self.point(0, 0, 48.7)
        back = self.point(0, 0, 46.8)
        self.band(bottom, top, STEEL, smooth=False)
        for i in range(16):
            finish = AMBER if i in (0, 1) else STEEL if i%2 else BRUSH
            self.planar([center, top[i-1], top[i]], finish)
            self.planar([back, bottom[i], bottom[i-1]], SHADOW, -1)
        for i in range(32):
            theta = tau * i / 32
            length, width = (4.3, .96) if i % 4 == 0 else (2.1, .43)
            finish = AMBER if i == 8 else STEEL
            pts = [(30-length, -width), (30, -width), (30, width), (30-length, width)]
            base, tip = [[self.point(r*cos(theta) - w*sin(theta),
                                     r*sin(theta) + w*cos(theta), z) for r, w in pts]
                         for z in (46.8, 47.3)]
            self.planar(base[::-1], finish, -1)
            self.band(base, tip, finish, smooth=False)
            self.planar(tip, finish)

    def spinner(self):
        theta = radians(18)
        center = (158*cos(theta), 158*sin(theta))
        self.turn(center, [
            (10.5, 48, STEEL), (12, 50, BRUSH), (12, 55, DARK), (13, 56, DARK),
            (13, 64.5, STEEL), (13.8, 65, STEEL), (13.8, 67, STEEL), (12, 69, BRUSH),
            (9, 70, STEEL), (8, 72, STEEL), (8, 84, BRUSH), (10.5, 85, STEEL),
            (11.8, 86, STEEL), (11.8, 89, DARK), (11, 90, DARK), (11, 92, STEEL),
            (14, 93, STEEL), (15.5, 95, BRUSH), (16, 99, STEEL)
        ], 40)
        self.turn(center, [
            (15, 98, GRIP), (16.5, 99, GRIP), (16.8, 102, GRIP), (16.4, 107, GRIP),
            (16.3, 109, GRIP), (16.2, 110, GRIP), (15.6, 110.5, DARK),
            (15.5, 111.5, GRIP), (16.3, 112, GRIP), (17, 118, GRIP), (19, 124, GRIP), (22, 131, GRIP),
            (23, 135, GRIP), (23.3, 139, GRIP), (23.1, 144, GRIP), (22.1, 148, GRIP),
            (20, 151, GRIP), (17.6, 153, GRIP), (14, 154, DARK)
        ], 48)
        self.turn(center, [
            (14, 153, DARK), (14.8, 154, STEEL), (14.4, 155, STEEL), (13, 155.6, DARK),
            (12, 155.6, AMBER), (10, 155.6, DARK), (9.6, 155.6, DARK), (9, 156, DARK)
        ], 40)
        self.screw(center, 156, -.27)

    def build(self):
        self.rim()
        for i in range(5):
            self.spoke(pi/2 + i*tau/5)
        self.hub()
        self.spinner()
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata([(x/1000, -d/1000, y/1000) for x, y, d in self.points], [], self.faces)
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for mat in finishes():
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", np.asarray(self.ids, dtype=np.int32))
        mesh.polygons.foreach_set("use_smooth", np.asarray(self.smooth, dtype=np.bool_))
        uv = mesh.uv_layers.new(name="Helm UV")
        uv.data.foreach_set("uv", np.asarray(self.uvs, dtype=np.float32).ravel())
        assert not mesh.validate()
        mesh.update()
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION",
                                margin=.0019, rotate=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        mesh.calc_loop_triangles()
        return obj


def picture():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.device = "CPU"
    scene.cycles.max_bounces = 5
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1050
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.use_stamp_filename = False
    scene.render.filepath = str(PICTURE)
    scene.world = bpy.data.worlds.new("Steel blue softbox")
    scene.world.use_nodes = True
    world = scene.world.node_tree.nodes["Background"]
    world.inputs[0].default_value = (.36, .45, .58, 1)
    world.inputs[1].default_value = .59
    scene.view_settings.look = "AgX - Medium High Contrast"
    focus = Vector((.009, -.058, -.002))

    def aim(item):
        item.rotation_euler = (focus - item.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(-.63, -1.10, .455))
    camera = bpy.context.object
    camera.data.lens = 86
    scene.camera = camera
    aim(camera)
    # The mounting plane doubles as a studio tabletop.
    bpy.ops.mesh.primitive_plane_add(size=12, rotation=(pi/2, 0, 0), location=(0, .001, 0))
    floor = bpy.data.materials.new("Slate")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.092, .139, .186, 1)
    bpy.context.object.data.materials.append(floor)

    for place, watts, width, height, color in [
        ((-.45, -.51, .47), 8, .64, .20, (1, .86, .7)),
        ((.38, -.35, .5), 5, .17, .64, (.74, .89, 1)),
        ((.42, -.55, -.18), 3, .23, .38, (1, .95, .87)),
        ((-.62, -.065, -.26), 6, .44, .085, (.63, .8, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=place)
        lamp = bpy.context.object
        lamp.data.shape = "RECTANGLE"
        lamp.data.energy = watts
        lamp.data.size, lamp.data.size_y = width, height
        lamp.data.color = color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    LIBRARY.parent.mkdir(exist_ok=True)
    BINARY.parent.mkdir(exist_ok=True)
    obj = Wheel().build()
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    obj["asset_id"] = IDENT
    obj["axis_blender"] = "Y"
    obj["axis_gltf"] = "Z"
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params is not None:
                    space.params.directory = b" " * 256
                    space.params.directory = b"//"
                if space.type == "VIEW_3D":
                    space.shading.color_type = "MATERIAL"
                    space.region_3d.view_rotation = Vector((.4, 1, -.3)).to_track_quat("-Z", "Y")
                    space.region_3d.view_distance = .63
                    space.region_3d.view_location = (0, -.06, 0)
                    space.clip_start = .001
    bpy.context.view_layer.update()
    entry = {
        "id": IDENT, "kind": "mesh", "label": LABEL,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": LIBRARY.relative_to(ROOT.parents[1]).as_posix(), "object": LABEL},
        "glb": BINARY.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(d, 5) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "shaft-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.export_scene.gltf(filepath=str(BINARY), use_selection=True, export_extras=True,
                              export_tangents=True, export_yup=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)
    picture()
    bpy.ops.wm.open_mainfile(filepath=str(LIBRARY))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PICTURE))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)


if __name__ == "__main__":
    main()
