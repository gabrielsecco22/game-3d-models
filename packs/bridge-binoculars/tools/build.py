"""Model a pair of marine binoculars in Blender 4.5. All profile dimensions are in mm."""
from math import cos, dist, pi, radians, sin, tau
from pathlib import Path
import json

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
KEY = "bridge-binoculars"
NAME = "Marine Binoculars"
DESCRIPTION = "Porro prism binoculars with amber armor, ribbed grips, blue-green optics and a bearing dial."
TAGS = ["marine", "binoculars", "bridge", "navigation", "optics"]
BLEND = ROOT / "library" / (KEY + ".blend")
GLB = ROOT / "exports" / (KEY + ".glb")
PREVIEW = ROOT / "preview.png"

# A handful of finishes with per-corner sRGB tints keeps the GLB texture-free.
RUBBER, SHELL, METAL, OPTIC, ENAMEL = range(5)
FINISHES = [
    ("Graphite elastomer", .58, .0),
    ("Molded armor", .37, .02),
    ("Machined alloy", .30, .79),
    ("Optical coating", .115, .62),
    ("Dial enamel", .28, .06),
]
BOOT = (RUBBER, "202932")
GRIP = (RUBBER, "303b43")
SEAL = (RUBBER, "10151b")
YELLOW = (SHELL, "ffab0b")
OCHRE = (SHELL, "c17e15")
DARK = (SHELL, "1f2937")
GUN = (METAL, "4e6069")
STEEL = (METAL, "b7c2c2")
BRASS = (METAL, "c6944e")
IVORY = (ENAMEL, "fff4d6")
RED = (ENAMEL, "ff442a")


def paint(hex_value):
    return tuple(c / 255 for c in bytes.fromhex(hex_value)) + (1,)


def rounded(w, h, radius, steps):
    """Sample a rounded rectangle, starting at the right edge, counterclockwise."""
    result = []
    for quadrant, (dx, dz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for i in range(steps + 1):
            a = (quadrant + i / steps) * pi / 2
            result.append((dx * (w - radius) + radius * cos(a),
                           dz * (h - radius) + radius * sin(a)))
    return result


class Binoculars:
    def __init__(self):
        self.vertices, self.faces, self.slots = [], [], []
        self.uv, self.tints, self.smooth = [], [], []

    def face(self, indices, uv, finish, smooth=False, end_color=None):
        self.faces.append(indices)
        self.slots.append(finish[0])
        self.uv.extend(uv)
        self.smooth.append(smooth)
        base = paint(finish[1])
        if end_color:
            edge = paint(end_color)
            self.tints.extend([base, edge, edge, base])
        else:
            self.tints.extend([base] * len(indices))

    def loft(self, rings, surfaces, *, closed=False, smooth=True, gradient=False):
        """Build a capped solid or a closed annulus. Each run has a continuous strip UV."""
        n = len(rings[0])
        start = len(self.vertices)
        for ring in rings:
            self.vertices.extend(ring)
        if closed:
            rings = [*rings, rings[0]]
        count = len(rings) - int(closed)
        arc = [0]
        for j in range(n):
            arc.append(arc[-1] + sum(dist(r[j], r[(j+1) % n]) for r in rings) / len(rings))
        length = 0
        for k, (a, b) in enumerate(zip(rings, rings[1:])):
            front = start + k*n
            back = start + ((k+1) % count)*n
            end = length + sum(dist(p, q) for p, q in zip(a, b)) / n
            next_tint = surfaces[k+1][1] if gradient else None
            for j in range(n):
                j2 = (j+1) % n
                self.face([front+j, back+j, back+j2, front+j2],
                          [(length, arc[j]), (end, arc[j]), (end, arc[j+1]), (length, arc[j+1])],
                          surfaces[k], smooth, next_tint)
            length = end
        if closed:
            return
        for pos, reverse, finish in ((0, False, surfaces[0]), (count-1, True, surfaces[-1])):
            indices = list(range(start+pos*n, start+pos*n+n))
            if reverse:
                indices.reverse()
            points = [Vector(self.vertices[i]) for i in indices]
            center = sum(points, Vector()) / len(points)
            x = (points[0] - center).normalized()
            normal = x.cross(points[n//3] - center).normalized()
            y = normal.cross(x)
            self.face(indices, [((p-center).dot(x), (p-center).dot(y)) for p in points], finish)

    def lathe(self, cx, levels, sides=40, *, cz=36, top=None, closed=False,
              knurl=0, gradient=False):
        """Revolve a list of (depth, radius, finish to next level) about Y, or about Z."""
        rings = []
        for depth, radius, finish in levels:
            ring = []
            for i in range(sides):
                a = tau * i / sides - pi/2
                r = radius - (knurl if i % 4 in (0, 1) else 0)
                dx, dz = r * cos(a), r * sin(a)
                if top is None:
                    ring.append((cx+dx, depth, cz+dz))
                else:
                    ring.append((cx+dx, top-dz, depth))
            rings.append(ring)
        self.loft(rings, [s[2] for s in levels], closed=closed, gradient=gradient)

    def bar(self, center, half_sizes, finish, angle=0, radius=0):
        x, y, z = center
        w, d, h = half_sizes
        if radius:
            cross = rounded(w, h, radius, 2)
        else:
            cross = [(w,h), (-w,h), (-w,-h), (w,-h)]
        c, s = cos(angle), sin(angle)
        rings = [[(x+c*u-s*v, y+s*u+c*v, z+t) for u,t in cross] for v in (-d,d)]
        self.loft(rings, [finish], smooth=bool(radius))

    def objective(self, s):
        x = s * 62
        # A shallow positive lens and the violet fringe of its anti-reflection coating.
        self.lathe(x, [
            (-87.1, 4, (OPTIC, "071a24")), (-86.44, 11, (OPTIC, "0c263c")),
            (-85.35, 17, (OPTIC, "10455f")), (-84.34, 21, (OPTIC, "13676d")),
            (-83.71, 23, (OPTIC, "1b556b")), (-82.9, 25.6, (OPTIC, "413a68")),
            (-76, 25.6, (OPTIC, "151d2c")),
        ], 52, gradient=True)
        self.lathe(x, [
            (-82.5, 24, SEAL), (-84.8, 24, GUN), (-85.3, 24.6, SEAL),
            (-85.6, 25.6, GUN), (-90, 26, SEAL), (-92.8, 26.8, BOOT),
            (-94, 27.8, BOOT), (-94, 30.7, BOOT), (-93.4, 31.9, GRIP),
            (-92.1, 32.6, GRIP), (-86, 32.6, BOOT), (-85.3, 32, BOOT),
            (-84.6, 31.4, SEAL), (-82.4, 31.4, YELLOW), (-82.4, 31.9, YELLOW),
            (-80.5, 31.9, SEAL), (-80.1, 31.4, BOOT), (-78.8, 31.4, GRIP),
            (-78, 32.1, GRIP), (-72.3, 32.1, BOOT), (-71, 31.4, BOOT),
            (-70, 30.9, BOOT), (-42, 29.5, BOOT), (-39, 29.6, BOOT),
            (-20, 28.8, SEAL), (-20, 23.5, SEAL),
        ], 48, closed=True)
        # A tapered armor sleeve sits over the barrels at the prism end.
        self.lathe(x, [
            (-47, 28, SEAL), (-47, 30, DARK), (-46.3, 30.8, DARK),
            (-43, 30.9, YELLOW), (-42.1, 31.4, YELLOW),
            (-28, 32.85, DARK), (-25, 33.2, DARK), (-21, 34.2, DARK), (-13, 34, DARK),
        ])
        self.lathe(x, [(-70.8, 29, SEAL), (-68.8, 31.5, GRIP), (-51, 30.4, GRIP),
                       (-49.4, 28.5, SEAL)], 112, knurl=1.03)

    def ocular(self, s):
        x = 32 * s
        self.lathe(x, [
            (44, 24, DARK), (51, 23, DARK), (54, 21, GUN), (55, 19, BOOT),
            (57, 19, BOOT), (57.5, 20.5, BOOT), (68.2, 20.5, BOOT),
            (69, 19.8, GUN), (69, 18.8, GUN), (71.3, 18.8, SEAL),
            (72.2, 17.9, BOOT), (76, 17.9, BOOT), (81, 19.7, GRIP),
            (83.5, 21, GRIP), (85, 21.3, GRIP), (92, 21.3, GRIP),
            (93.5, 20.7, BOOT), (94, 19.7, BOOT), (94, 17.6, BOOT),
            (93.1, 16.4, BOOT), (84, 15.4, SEAL), (83.4, 12.5, GUN),
            (82.6, 11.4, SEAL), (78, 11.4, SEAL),
        ], 36)
        self.lathe(x, [(77, 12, (OPTIC,"192540")), (81, 11.7, (OPTIC,"147276")),
                       (81.9, 8, (OPTIC,"133453")), (82.5, 3, (OPTIC,"11152b"))],
                   32, gradient=True)
        self.lathe(x, [(58, 19.9, BOOT), (59, 21.6, GRIP),
                       (66.6, 21.6, GRIP), (67.6, 19.9, BOOT)], 80, knurl=1.15)
        for i in range(-5, 6):
            a = .17 * i
            u, v = sin(a), cos(a)
            d = 2 if i%3 == 0 else 1.08
            rings = [[(x+u*r+v*t, y, 36+v*r-u*t) for t,r in
                      ((.27,19.0),(-.27,19.0),(-.27,18.5),(.27,18.5))]
                     for y in (69.1, 69.1+d)]
            self.loft(rings, [YELLOW if i == 0 else IVORY])


    def grip(self, s, center_y, half_width, inset, relief, finish, begin, end):
        """Sweep a recessed saddle or one of its ribs over the rounded shoulder."""
        rings = []
        r = min(1.8, half_width * .42)
        for step in range(14):
            t = step / 13
            length = begin + (end - begin) * t
            a = min(pi/2, max(0, length / 24))
            size = half_width - r * (.92 if step in (0, 13) else 0)
            crown = relief - (.55 if step in (0, 13) else 0)
            low = -inset
            cross = [(size, low), (-size, low), (-size, crown-.5),
                     (-size+r, crown), (size-r, crown), (size, crown-.5)]
            ring = []
            for width, offset in cross:
                x = 68 + (24 + offset) * sin(a) + min(0, length)
                z = 48 + (24 + offset) * cos(a) - max(0, length - 12*pi)
                y = center_y + width + (t-.5)*6
                ring.append((s*x, y, z))
            rings.append(ring if s == 1 else ring[::-1])
        self.loft(rings, [finish] * (len(rings)-1))

    def housing(self, s):
        rings, surfaces = [], []
        # Flat bases share the table plane. The paired housings narrow towards the eyes.
        for y, center, width, height, fillet, finish in [
            (-28, 55, 36, 29, 21, DARK), (-26, 53, 39, 32, 22, DARK),
            (-23, 51.5, 41, 34.5, 23, DARK), (-22, 51, 41.5, 35, 23, YELLOW), (-18, 49, 43, 36, 24, YELLOW),
            (35, 49, 43, 36, 24, YELLOW), (37, 49, 42.7, 35.7, 24, OCHRE),
            (38, 49, 42, 35, 24, SEAL), (39.5, 49, 42, 35, 24, DARK),
            (40, 49, 42.5, 35.3, 24, DARK), (44, 48, 41.5, 34, 24, DARK),
            (49, 46, 38, 31, 23, DARK), (51, 45, 34, 28, 23, BOOT),
        ]:
            rings.append([(s*center+u, y, 36+v) for u,v in rounded(width,height,fillet,6)])
            surfaces.append(finish)
        self.loft(rings, surfaces)
        self.grip(s, 8.5, 22.6, 2, 1.7, BOOT, -11, 53)
        for i in range(-2, 3):
            self.grip(s, 8.5+i*7.2, 2, -.6, 3, GRIP, -6+abs(i), 48-abs(i))
        # A closed metal frame with a clear slot for a strap on each side.
        rings = []
        for z, w, d, r in [
            (33.5, 4.7, 11.7, 2.5), (34.2, 5.4, 12.4, 3.2),
            (37.8, 5.4, 12.4, 3.2), (38.5, 4.7, 11.7, 2.5),
            (38.5, 2.9, 9.8, 1.8), (37.8, 2.2, 9.1, 1.1),
            (34.2, 2.2, 9.1, 1.1), (33.5, 2.9, 9.8, 1.8),
        ]:
            rings.append([(s*97.2+u, 20-v, z) for u,v in rounded(w,d,r,3)])
        self.loft(rings, [GUN, GUN, STEEL, GUN, GUN, GUN, GUN, GUN], closed=True)
        self.bar((s*91, 20, 36), (3, 12.5, 4.6), DARK, radius=1.8)

    def center_assembly(self):
        self.lathe(0, [
            (-42, 6.4, GUN), (-40, 9.5, DARK), (-39, 13.8, DARK),
            (-37.5, 15.3, YELLOW), (-35.4, 15.3, BOOT), (-34, 16, BOOT),
            (-18, 16, BOOT), (-16, 14.3, GUN), (-16, 10, GUN), (-14, 10, DARK),
            (-13, 11.4, DARK), (-3, 11.4, GUN), (-2, 10.8, GUN), (0, 10.8, DARK),
            (1, 11.4, DARK), (32, 11.4, GUN), (33, 10.7, GUN), (35, 10.7, DARK),
            (36, 11.2, DARK), (42, 11.2, DARK), (44, 9.6, GUN), (51, 9, DARK),
            (53, 7.2, STEEL), (53, 4.5, STEEL), (54, 4, GUN),
        ], 28)
        self.lathe(0, [(-34.2, 15.7, GRIP), (-33, 17.6, GRIP), (-19.7, 17.6, GRIP),
                       (-18, 15.7, GRIP)], 112, knurl=1.75)
        self.lathe(0, [(-42.4, 2.4, SEAL), (-43.7, 2.7, BRASS), (-44, 3.5, BRASS),
                       (-44, 5.2, GUN), (-43.2, 6.7, GUN), (-40, 7.2, SEAL)], 24)
        for y in (-8, 17, 39):
            self.bar((0, y, 36), (19, 4, 8), DARK, radius=4)
        self.bar((0, 54, 36), (2.85, .12, .48), SEAL)
        for s in (-1,1):
            self.bar((s*14, 15, 44), (5, 12, 2.4), GUN, radius=1.7)

    def dial(self):
        """Raised bearing dial with opposed pointers and incised division marks."""
        x, y = -40, 9
        self.lathe(x, [
            (69, 16, BOOT), (72.1, 17.4, BOOT), (73.2, 17.3, DARK),
            (75.4, 16.2, DARK), (76, 15.3, GUN), (76, 14.8, GUN),
            (76.55, 14.4, STEEL), (76.55, 14, GUN), (75.6, 13.6, SEAL),
            (75.3, 13.2, (ENAMEL, "132732")), (75.32, 12.95, (ENAMEL,"142731")),
        ], 44, top=y)
        for i in range(48):
            a = tau * i / 48
            half = 1.55 if i%12 == 0 else (1 if i%3 == 0 else .46)
            radius = 12.65 - half
            self.bar((x-sin(a)*radius, y+cos(a)*radius, 75.39),
                     (.41 if i%12 == 0 else .16, half, .09), RED if i == 24 else IVORY, a)
        a = .42
        for sign, color in [(-1, RED), (1, IVORY)]:
            rings = []
            for z in (75.4, 75.74):
                # Clockwise in the XY plane for an upward sweep.
                points = [(-2.3, 0), (0, 10.3), (2.3, 0)]
                rings.append([(x+sign*(u*cos(a)-v*sin(a)), y+sign*(v*cos(a)+u*sin(a)), z)
                              for u,v in points])
            self.loft(rings, [color])
        self.lathe(x, [(75,1.65,GUN), (75.93,1.65,BRASS), (76.35,1.2,BRASS)], 20, top=y)
        # Slotted fasteners on the opposite shoulder and beside the dial.
        for px,py in [(28,-8), (46,27), (-25,28), (-51,-10)]:
            self.lathe(px, [(71.5, 3.1, SEAL), (72.4, 3.1, DARK),
                            (72.6, 2.4, GUN), (73, 2, GUN)], 16, top=py)
            self.bar((px, py, 73), (1.6, .32, .09), SEAL, (px+py)*.09)

    def make(self):
        for side in (-1, 1):
            self.objective(side)
            self.ocular(side)
            self.housing(side)
        self.center_assembly()
        self.dial()

        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata([(x*.001, y*.001, z*.001) for x,y,z in self.vertices], [], self.faces)
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        layer = mesh.color_attributes.new(name="Pigment", type="BYTE_COLOR", domain="CORNER")
        layer.data.foreach_set("color_srgb", [v for c in self.tints for v in c])
        for label, rough, metal in FINISHES:
            mat = bpy.data.materials.new("Binoculars | " + label)
            mat.use_nodes = True
            mat.use_backface_culling = True
            nodes = mat.node_tree.nodes
            shader = nodes["Principled BSDF"]
            shader.inputs["Roughness"].default_value = rough
            shader.inputs["Metallic"].default_value = metal
            tint = nodes.new("ShaderNodeVertexColor")
            tint.layer_name = layer.name
            tint.location = (-380, 280)
            mat.node_tree.links.new(tint.outputs["Color"], shader.inputs["Base Color"])
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", self.slots)
        mesh.polygons.foreach_set("use_smooth", self.smooth)
        mesh.set_sharp_from_angle(angle=radians(51))
        uv = mesh.uv_layers.new(name="Atlas")
        uv.data.foreach_set("uv", [v for pair in self.uv for v in pair])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", rotate_method="CARDINAL",
                                margin_method="FRACTION", margin=.0018)
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        obj["asset_id"] = KEY
        for keyword in TAGS:
            obj.asset_data.tags.new(keyword)
        return obj


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1056, 864
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(PREVIEW)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.use_stamp_filename = False
    scene.render.use_stamp_scene = False
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Soft daylight")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (.53,.68,.8,1)
    bg.inputs["Strength"].default_value = .38
    bpy.ops.mesh.primitive_plane_add(size=10, location=(0,0,-.00003))
    ground = bpy.data.materials.new("Slate backdrop")
    ground.use_nodes = True
    bsdf = ground.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (.126,.162,.194,1)
    bsdf.inputs["Roughness"].default_value = .86
    bpy.context.object.data.materials.append(ground)

    def aim(obj, target=(0,0,.031)):
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.255,-.537,.332))
    camera = bpy.context.object
    camera.data.lens = 75
    camera.data.clip_start = .005
    aim(camera, (0, -.008, .031))
    scene.camera = camera
    for position, energy, width, height, color in [
        ((-.24,-.2,.43), 3.3,.28,.22,(1,.875,.74)),
        ((.16,.25,.27), 4.3,.26,.085,(.69,.86,1)),
        ((.33,-.22,.19), 1.1,.26,.23,(.87,.93,1)),
        ((-.21,-.32,.11), .39,.27,.038,(.63,.9,1)),
        # A narrow strip at table level picks out the curved optical surfaces.
        ((-.052,-.215,.022), .046,.218,.016,(.61,.88,1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=position)
        lamp = bpy.context.object
        lamp.data.energy = energy
        lamp.data.shape = "RECTANGLE"
        lamp.data.size, lamp.data.size_y = width, height
        lamp.data.color = color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    obj = Binoculars().make()
    obj.data.calc_loop_triangles()
    entry = {
        "id": KEY, "kind": "mesh", "label": NAME,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{KEY}/library/{BLEND.name}", "object": NAME},
        "glb": f"packs/{KEY}/exports/{GLB.name}",
        "dimensions_m_xyz_blender": [round(value, 6) for value in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.export_scene.gltf(filepath=str(GLB), export_format="GLB", use_selection=True,
                              export_yup=True, export_extras=True, export_vertex_color="MATERIAL")
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.color_type = "VERTEX"
                    space.clip_start = .001
                    space.region_3d.view_distance = .38
                    space.region_3d.view_location = (0,0,.033)
                    space.region_3d.view_rotation = Vector((-.5,1,-.69)).to_track_quat("-Z","Y")
                elif space.type == "FILE_BROWSER" and space.params is not None:
                    space.params.directory = b" " * 256
                    space.params.directory = b"//"
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
