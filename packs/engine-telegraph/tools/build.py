"""Build a twin ferry throttle and its inlaid enamel scales. Blender 4.5 LTS."""
import json
from math import cos, sin, pi, radians, tau, dist
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import zlib

import bpy
from mathutils import Vector
from mathutils.geometry import box_pack_2d
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ID = "engine-telegraph"
NAME = "Twin Engine Telegraph"
DESCRIPTION = "Bridge engine control with two ribbed grips, color-coded collars and graduated enamel quadrants."
TAGS = ["nautical", "ferry", "bridge", "throttle", "engine control"]
BLEND = ROOT / "library" / (ID + ".blend")
GLB = ROOT / "exports" / (ID + ".glb")
STILL = ROOT / "preview.png"
AXLE = 34  # Millimeters above console surface
SIZE = 2048
PAD = 5

# sRGB, perceptual roughness, metallic
FINISHES = {
    "case": ((28, 66, 79), 81, 52),
    "lacquer": ((16, 39, 51), 70, 18),
    "nickel": ((201, 213, 219), 61, 246),
    "brushed": ((161, 176, 179), 102, 222),
    "recess": ((15, 21, 26), 152, 12),
    "rubber": ((35, 41, 47), 118, 4),
    "red": ((203, 45, 24), 94, 66),
    "green": ((5, 145, 94), 104, 65),
    "pointer": ((255, 172, 46), 66, 90),
    "dial": ((241, 231, 204), 138, 12),
}


def rounded(x, y, radius, count):
    """Rounded rectangle, starting at the rightmost point of the first corner."""
    points = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for j in range(count + 1):
            t = (i + j / count) * pi / 2
            points.append(((x - radius) * sx + radius * cos(t),
                           (y - radius) * sy + radius * sin(t)))
    return points


def radial(x, a, r):
    return x, sin(a) * r, AXLE + cos(a) * r


class Control:
    """Loft planar profiles, keeping separate UV islands for end faces and sides."""
    def __init__(self):
        self.xyz = []
        self.faces = []
        self.smooth = []
        self.charts = []
        self.groups = {}

    def chart(self, finish):
        self.charts.append((finish, []))
        return self.charts[-1][1]

    def face(self, indices, chart, points, smooth=True):
        chart.append((len(self.faces), points))
        self.faces.append(indices)
        self.smooth.append(smooth)

    def loft(self, sections, transform, finish, smooth=True):
        rings = []
        for height, shape in sections:
            start = len(self.xyz)
            self.xyz.extend(transform(x, y, height) for x, y in shape)
            rings.append(list(range(start, len(self.xyz))))
        n = len(rings[0])
        # Choose the widest section so expanding edges get enough pixels.
        longest = max(rings, key=lambda r: sum(dist(self.xyz[a], self.xyz[b])
                                               for a, b in zip(r, r[1:] + r[:1])))
        u = [0]
        for a, b in zip(longest, longest[1:] + longest[:1]):
            u.append(u[-1] + dist(self.xyz[a], self.xyz[b]))
        v = 0
        sides = self.chart(finish)
        for low, high in zip(rings, rings[1:]):
            top = v + max(dist(self.xyz[a], self.xyz[b]) for a, b in zip(low, high))
            for i in range(n):
                j = (i + 1) % n
                self.face((low[i], low[j], high[j], high[i]), sides,
                          [(u[i], v), (u[i+1], v), (u[i+1], top), (u[i], top)], smooth)
            v = top
        self.face(rings[0][::-1], self.chart(finish), [(x, -y) for x, y in sections[0][1][::-1]], False)
        self.face(rings[-1], self.chart(finish), sections[-1][1], False)

    def turn(self, profiles, transform, finish, n=24, phase=0):
        unit = [(cos(phase + i*tau/n), sin(phase + i*tau/n)) for i in range(n)]
        self.loft([(h, [(r*x, r*y) for x, y in unit]) for h, r in profiles],
                  transform, finish, n > 8)

    def plate(self, profiles, half_x, half_y, radius, finish, count=5):
        sections = [(h, rounded(half_x-d, half_y-d, radius-d, count)) for h, d in profiles]
        self.loft(sections, lambda x, y, z: (x, y, z), finish)

    def arch(self, x, width, radius, limit, finish, detail=36):
        """Rolled strips following the cylinder. Split the UVs at the long edges."""
        strips = [self.chart(finish if i == 1 else "recess") for i in range(4)]
        outline = [(-width/2, 0), (-width/2, 1), (width/2, 1), (width/2, 0)]
        uv_widths = [1, width, 1, width]
        for k in range(detail + 1):
            angle = radians(limit) * (2*k/detail - 1)
            ring = list(range(len(self.xyz), len(self.xyz) + 4))
            self.xyz.extend(radial(x+dx, angle, radius-1+dr) for dx, dr in outline)
            if k == 0:
                self.face(ring[::-1], self.chart("recess"), outline[::-1], False)
            else:
                for i, width_uv in enumerate(uv_widths):
                    j = (i+1) % 4
                    v0, v1 = radius * radians(limit) * 2 / detail * np.array([k-1, k])
                    self.face((prev[i], prev[j], ring[j], ring[i]), strips[i],
                              [(0, v0), (width_uv, v0), (width_uv, v1), (0, v1)], i in (1, 3))
            prev = ring
        self.face(ring, self.chart("recess"), [(u, -v) for u, v in outline], False)

    def enclosure(self):
        # Raised sealing foot, reveal, bright lip and powder-coated casting.
        self.plate([(0, 1), (.7, 0), (3, 0), (3.4, .5)], 112, 99, 15, "rubber")
        self.plate([(3, 1), (4, 0), (9, 0), (10, .5), (11, 2)], 114, 101, 17, "brushed")
        self.plate([(10.9, .8), (11.5, 0), (15, 0), (16, .3), (17, 2)], 112, 99, 15, "case")
        self.plate([(16.8, 0), (19, 0), (20, 1)], 98, 87, 10, "recess")
        for sx in (-1, 1):
            for sy in (-1, 1):
                mount = lambda u, v, h: (100*sx+u, 88*sy+v, 17+h)
                self.fastener(mount, sx+sy*.45)
        shell = []
        for x, inset in [(-96, 5), (-95.6, 3), (-94.4, 1.4), (-93, .4), (-91, 0),
                         (91, 0), (93, .4), (94.4, 1.4), (95.6, 3), (96, 5)]:
            r = 83-inset
            section = [(r, -15)] + [(r*cos(i*pi/48), r*sin(i*pi/48)) for i in range(49)]
            section.append((-r, -15))
            shell.append((x, section))
        self.loft(shell, lambda y, z, x: (x, y, z+AXLE), "case")
        for side, tint in [(-1, "red"), (1, "green")]:
            self.arch(side*84.5, 3, 83.65, 86, "nickel", 48)
            self.arch(side*31, 44, 83.8, 73, "nickel", 48)
            self.arch(side*31, 41.7, 84.4, 72.3, "dial", 48)
            self.arch(side*67, 24, 83.6, 71, "brushed", 48)
            self.arch(side*67, 21, 84.1, 70, "rubber", 48)
            self.arch(side*67, 14, 84.5, 67, "recess", 48)
            self.arch(side*67, 1, 84.85, 64, "lacquer", 48)
            # Removable circular end cheek and bearing cover.
            axis = lambda u, v, h: ((96+h)*side, u*side, 56+v)
            self.turn([(-.4, 29), (.8, 29), (1.4, 28)], axis, "recess", 40)
            self.turn([(1.2, 27.4), (2.6, 27.4), (3.4, 26.6), (3.6, 25.7)], axis, "brushed", 40)
            self.turn([(3.4, 18), (4.5, 18), (5, 16.8)], axis, "lacquer", 32)
            self.turn([(4.9, 12), (5.5, 12), (6.1, 11), (6.3, 9.5)], axis, "nickel", 32)
            self.turn([(6.1, 7.2), (6.6, 7.2), (7, 6.4)], axis, tint, 24)
            for angle in (0, pi, pi*.5, pi*1.5):
                self.fastener(lambda u, v, h: axis(22*cos(angle)+u*.63, 22*sin(angle)+v*.63,
                                                   3.6+.6*h), angle+.15)
        self.arch(0, 2.2, 83.6, 86, "brushed", 48)

    def fastener(self, axis, angle):
        self.turn([(-.3, 5.8), (.5, 5.8), (.7, 5.2)], axis, "recess", 16)
        self.turn([(.6, 4.8), (1.3, 4.8), (1.9, 4.2)], axis, "nickel", 16)
        self.turn([(1.8, 2.6), (2.01, 2.3)], axis, "recess", 6, angle)

    def lever(self, side, tint, angle):
        start = len(self.xyz)
        a = radians(angle)
        def arm(u, v, h):
            return 67*side+u, sin(a)*h+cos(a)*v, AXLE+cos(a)*h-sin(a)*v

        # Sliding shoe with a high-contrast pointer over the inner dial scale.
        self.loft([(h, rounded(x, y, r, 3)) for h, x, y, r in
                   [(83, 11, 15, 3), (86, 11, 15, 3), (88, 10, 14, 3), (89, 8, 12, 2)]],
                  arm, "brushed")
        needle = [(-6, -5), (6, -5), (6, 5), (-6, 5), (-22, 0)]
        point = lambda x, y, z: arm(side*(x-2), side*y, z)
        self.loft([(86.3, needle), (88.4, needle)], point, "lacquer", False)
        chevron = [(-9, -2.5), (-5, -2.5), (-5, 2.5), (-9, 2.5), (-20.5, 0)]
        self.loft([(88.2, chevron), (88.75, chevron)], point, "pointer", False)
        self.loft([(h, rounded(x, y, r, 3)) for h, x, y, r in
                   [(88, 7, 11, 2), (91, 7, 11, 2), (94, 5, 9.8, 2),
                    (145, 4.4, 7.5, 1.8), (161, 5, 8, 2), (171, 8, 10, 2)]],
                  arm, "nickel")
        self.loft([(h, rounded(2.5, y, 1, 2)) for h, y in
                   [(98, 9.67), (100, 9.9), (144, 7.98), (146, 7.66)]], arm, "lacquer")
        self.turn([(160, 10), (162, 11.2), (168, 11.2), (171, 13)], arm, "brushed", 20)
        axis = lambda u, v, h: arm(h*side, side*u, v+181)
        # Molded grip with shallow finger channels and independently turned ferrules.
        grip = [(-39, 13), (-38, 15), (-36, 16), (-33, 16)]
        for x in (-29, -25, -21, 21, 25, 29):
            grip.extend([(x-1.2, 15.9), (x, 15.05), (x+1.2, 15.9)])
        grip.extend([(33, 16), (36, 16), (38, 15), (39, 13)])
        self.turn(grip, axis, "rubber", 32)
        for end in (-1, 1):
            cap = lambda u, v, h: axis(end*u, v, end*h)
            self.turn([(36.6, 15.8), (37.5, 16.3), (42, 16.3), (43, 15.7)], cap, "nickel", 32)
            self.turn([(37.9, 16.2), (38.4, 16.55), (41, 16.55), (41.5, 16.2)], cap, tint, 32)
            self.turn([(42, 13.6), (43.5, 13.6), (44, 12.8), (44.25, 11.7)], cap, "lacquer", 32)
            self.turn([(44, 9.8), (44.6, 9.8), (45.3, 9), (45.6, 7.4)], cap, tint, 32)
        self.groups["Port" if side < 0 else "Starboard"] = (start, len(self.xyz), side, angle)

    def assemble(self):
        self.enclosure()
        self.lever(-1, "red", 24)
        self.lever(1, "green", -12)
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata([(x*.001, y*.001, z*.001) for x, y, z in self.xyz], [], self.faces)
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", np.array(self.smooth, dtype=bool))
        mesh.calc_loop_triangles()
        control = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(control)
        control["asset_id"] = ID
        control["lever_axis_blender"] = [1., 0., 0.]
        for name, (first, stop, side, angle) in self.groups.items():
            control.vertex_groups.new(name=name + " lever").add(list(range(first, stop)), 1, 'REPLACE')
            control[name.lower()+"_pivot_m_blender"] = [.067*side, 0., AXLE*.001]
            control[name.lower()+"_rotation_deg_x_blender"] = -angle
        control.select_set(True)
        bpy.context.view_layer.objects.active = control
        return control


def dial_print(image, x, y, mirror):
    """Enamel markings, in millimeters from the edge closest to the lever."""
    ink = np.array([22, 43, 55])
    x = np.broadcast_to((1-x if mirror else x)*41.7, image.shape[:2])
    y = np.broadcast_to((y-.5)*144.6, image.shape[:2])
    travel = abs(y)
    green, red = (13, 113, 98), (192, 54, 32)
    step = abs((travel + 6) % 12 - 6)
    # Major, half and quarter graduations. Angular pitch is twelve degrees per step.
    image[(x < 1.5) | (x > 40) | (travel > 71)] = ink
    image[(x < 13.2) & (step < .66)] = ink
    image[(x < 8.7) & (step > 5.6)] = ink
    image[(x < 5.8) & (abs(step-3) < .28)] = ink
    image[(x > 32) & (x < 38) & (y > 5) & (travel < 62)] = green
    image[(x > 32) & (x < 38) & (y < -5) & (travel < 62)] = red
    image[(x > 30) & (x < 40) & (travel > 62) & (travel < 68-.94*abs(x-35)) & (y>0)] = green
    image[(x > 30) & (x < 40) & (travel > 62) & (travel < 68-.94*abs(x-35)) & (y<0)] = red
    image[(x > 12) & (x < 40) & (travel < 5)] = ink
    image[(abs(x-35)+travel*1.2) < 3.3] = (255, 184, 59)
    image[(step < .45) & (x > 32) & (x < 36) & (travel > 5) & (travel < 61)] = (244, 234, 211)
    # Stroke paths keep the numerals independent of the fonts on a machine.
    digits = [
        [(0, 2.2), (1.4, 3.3), (3, 3.3), (4.5, 2.1), (4.5, -2.1),
         (3, -3.3), (1.4, -3.3), (0, -2.2), (0, 2.2)],
        [(.2, 1.7), (2.5, 3.3), (2.5, -3.3), (.35, -3.3), (4.5, -3.3)],
        [(0, 2), (1.2, 3.3), (3.3, 3.3), (4.5, 2), (4.5, 1), (0, -2.8), (0, -3.3), (4.5, -3.3)],
        [(0, 3.3), (4.5, 3.3), (2, .3), (3.4, .3), (4.5, -.6), (4.5, -2.3),
         (3.5, -3.3), (1, -3.3), (0, -2.4)],
        [(3.6, -3.3), (3.6, 3.3), (2.6, 3.3), (-.25, -1.1), (5, -1.1)],
        [(4.5, 3.3), (.4, 3.3), (.25, .35), (3.3, .35), (4.5, -.8), (4.5, -2.3),
         (3.6, -3.3), (1, -3.3), (0, -2.45)],
    ]
    u = (x-22.1) * (-1 if mirror else 1) + 2.25
    for index in range(-5, 6):
        path = digits[abs(index)]
        mark = abs(y - 12*index) < 4.8
        a, b = u[mark], (y[mark] - 12*index)*1.47
        color = ink if index else (255, 247, 220)
        region = image[mark]
        for (u0, v0), (u1, v1) in zip(path, path[1:]):
            dx, dy = u1-u0, v1-v0
            t = np.clip(((a-u0)*dx + (b-v0)*dy) / (dx*dx+dy*dy), 0, 1)
            region[np.hypot(a-u0-t*dx, b-v0-t*dy) < .72] = color
        image[mark] = region
    for end in (-1, 1):
        radius = np.hypot(x-21.5, 1.47*(y-end*68))
        image[radius < 2.4] = ink
        image[radius < 1.7] = (166, 175, 178)
        image[(radius < 1.55) & (abs(x-21.5+end*(y-end*68)) < .45)] = ink


def atlas(model, mesh):
    # One packed material, no per-part draw calls. Give the scales extra texel density.
    patches, boxes = [], []
    for i, (finish, charts) in enumerate(model.charts):
        points = np.array([point for _, pts in charts for point in pts])
        low, high = points.min(axis=0), points.max(axis=0)
        dims = high-low
        assert min(dims) > 0
        density = 3.3 if finish == "dial" else 1.0
        boxes.append([0, 0, dims[0]*density+2*PAD, dims[1]*density+2*PAD, i])
        patches.append((low, dims))
    width, height = box_pack_2d(boxes)
    scale = SIZE/max(width, height)
    rng = np.random.default_rng(915)
    maps = np.zeros((SIZE, SIZE, 6), dtype=np.uint8)
    maps[:, :, 3] = 255
    layer = mesh.uv_layers.new(name="UVMap")
    uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
    dial_count = 0
    for x, y, w, h, i in boxes:
        l, b, r, t = np.rint(np.array([x, y, x+w, y+h])*scale).astype(int)
        finish, charts = model.charts[i]
        low, dims = patches[i]
        pad = min(int(PAD*scale), (r-l-1)//2, (t-b-1)//2)
        start, span = np.array([l+pad, b+pad]), np.array([r-l-2*pad, t-b-2*pad])
        for face_index, pts in charts:
            local = (np.array(pts) - low) / dims
            uv[list(mesh.polygons[face_index].loop_indices)] = (start + span * local) / SIZE
        image = maps[b:t, l:r]
        color, roughness, metallic = FINISHES[finish]
        image[:, :, :3] = color
        image[:, :, 4:6] = [roughness, metallic]
        if finish == "dial":
            # Oversample the print before downsampling to the atlas.
            dy, dx = np.ogrid[:(t-b)*3, :(r-l)*3]
            buffer = np.full(((t-b)*3, (r-l)*3, 3), color, dtype=np.uint8)
            dial_print(buffer, ((dx+.5)/3-pad) / span[0], ((dy+.5)/3-pad) / span[1], dial_count == 1)
            image[:, :, :3] = buffer.reshape(t-b, 3, r-l, 3, 3).mean(axis=(1, 3))
            dial_count += 1
        if finish in ("brushed", "nickel"):
            # Faint parallel satin marks on machined trim.
            variation = rng.normal(0, 5 if finish == "brushed" else 3, (t-b, 1))
            image[:, :, 4] = roughness + variation
            image[:, :, :3] = np.array(color) + variation[:, :, None]*.6
        if finish in ("rubber", "case", "recess"):
            grain = rng.choice([-4, 0, 4], size=(t-b, r-l), p=[.12, .76, .12])
            image[:, :, 4] = roughness + grain
            image[:, :, :3] = np.array(color) + grain[:, :, None] / 2
    layer.data.foreach_set("uv", uv.ravel())
    assert dial_count == 2
    return maps


def png_bytes(rgb):
    """Write lossless byte maps with no view transform."""
    def record(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag+payload))
    pixels = b"".join(b"\x00" + row.tobytes() for row in rgb[::-1])
    spec = struct.pack(">2I5B", SIZE, SIZE, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + record(b"IHDR", spec) + record(b"IDAT", zlib.compress(pixels)) + record(b"IEND", b"")


def material(mesh, maps):
    mat = bpy.data.materials.new("Telegraph | Enamel, nickel and rubber")
    mat.use_nodes = True
    mat.use_backface_culling = True
    mesh.materials.append(mat)
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    with TemporaryDirectory() as folder:
        for data, suffix, space, y in [(maps[:, :, :3], "base", "sRGB", 300),
                                      (maps[:, :, 3:], "orm", "Non-Color", -10)]:
            path = Path(folder) / f"{ID}-{suffix}.png"
            path.write_bytes(png_bytes(data))
            image = bpy.data.images.load(str(path))
            image.colorspace_settings.name = space
            image.pack()
            image.filepath_raw = image.packed_files[0].filepath = "//" + path.name
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            node.location = (-720, y)
            if suffix == "base":
                tree.links.new(node.outputs[0], shader.inputs["Base Color"])
            else:
                split = tree.nodes.new("ShaderNodeSeparateColor")
                split.location = (-375, y)
                tree.links.new(node.outputs[0], split.inputs[0])
                tree.links.new(split.outputs[1], shader.inputs["Roughness"])
                tree.links.new(split.outputs[2], shader.inputs["Metallic"])


def studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 960
    scene.render.resolution_percentage = 100
    scene.render.use_stamp_filename = False
    scene.render.filepath = str(STILL)
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes.get("Background")
    sky.inputs[0].default_value = (.64, .75, .83, 1)
    sky.inputs[1].default_value = .4
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -.0001))
    floor = bpy.data.materials.new("Slate")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.084, .112, .137, 1)
    bpy.context.object.data.materials.append(floor)

    def aim(obj):
        obj.rotation_euler = (Vector((0, 0, .0935))-obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.352, -.696, .598))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 87
    aim(scene.camera)
    for position, energy, width, height, tint in [
        ((-.23, -.35, .59), 6.8, .4, .45, (1, .90, .76)),
        ((.075, .36, .40), 8.2, .6, .14, (.75, .88, 1)),
        ((.42, -.05, .24), 2.8, .16, .46, (.83, .94, 1)),
        ((-.52, .16, .25), 3.3, .08, .48, (1, .78, .55)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=position)
        light = bpy.context.object
        light.data.shape = "RECTANGLE"
        light.data.size = width
        light.data.size_y = height
        light.data.color = tint
        light.data.energy = energy
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = 'METRIC'
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    model = Control()
    obj = model.assemble()
    material(obj.data, atlas(model, obj.data))
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params is not None:
                    space.params.directory = b" " * 256
                    space.params.directory = b"//"
            if area.type == 'VIEW_3D':
                view = area.spaces.active
                view.shading.color_type = "TEXTURE"
                view.region_3d.view_distance = .48
                view.region_3d.view_location = (0, 0, .1)
                view.region_3d.view_rotation = Vector((-.34, .68, -.5)).to_track_quat('-Z', 'Y')
                view.clip_start = .0005
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(GLB), export_format='GLB', use_selection=True,
                              export_extras=True, export_yup=True)
    item = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(x, 5) for x in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(item, indent=2) + "\n", encoding="utf8")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(STILL))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
