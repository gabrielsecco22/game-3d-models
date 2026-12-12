"""Grow and paint a silver vase bromeliad with Blender 4.5 LTS."""
import json
from math import cos, sin, tau
from pathlib import Path
from random import Random
import struct
from tempfile import TemporaryDirectory
import zlib

import bpy
from mathutils import Vector
import numpy as np

PACK = Path(__file__).resolve().parents[1]
SLUG = "atlantic-bromeliad"
LABEL = "Atlantic Bromeliad"
DESCRIPTION = ("A flowering Aechmea fasciata with arching silver-banded leaves, "
               "rose bracts and blue-violet flowers from Brazil's Atlantic Forest.")
TAGS = ["brazil", "mata-atlantica", "bromeliad", "Aechmea fasciata", "epiphyte", "vegetation"]
BLEND = PACK / "library" / f"{SLUG}.blend"
GLB = PACK / "exports" / f"{SLUG}.glb"
PREVIEW = PACK / "preview.png"
UP = Vector((0, 0, 1))
SPIRAL = 2.399963
SIZE = 1024

# Pixel rectangles in a single shared atlas, with gutters for mipmapping.
LEAVES = [(128 * i, 0, 128, SIZE) for i in range(6)]
BRACTS = [(768 + i * 128, 0, 128, 400) for i in range(2)]
SCAPE = (768, 400, 128, 624)
PETAL = (896, 400, 128, 256)
TOOTH = (896, 656, 128, 96)
ANTHER = (896, 752, 128, 96)
SHEATH = (896, 848, 128, 176)
PAD = 6


def blend(a, b, t):
    return np.array(a) + np.clip(t, 0, 1)[..., None] * (np.array(b) - np.array(a))


def paint():
    """Pigment, longitudinal fibers, and patches of reflective leaf scales in sRGB."""
    canvas = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    rng = np.random.default_rng(627)

    def patch(rect, start, end):
        x, y, w, h = rect
        h, w = h - 2 * PAD, w - 2 * PAD
        v, u = np.mgrid[0:1:complex(h), -1:1:complex(w)]

        def noise(cols, rows):
            # Bilinear value noise with independently selectable fiber length.
            field = rng.uniform(-1, 1, (rows + 2, cols + 2))
            fx, fy = .5 * (u + 1) * cols, v * rows
            ix, iy = fx.astype(int), fy.astype(int)
            ax, ay = fx - ix, fy - iy
            lower = field[iy, ix] * (1 - ax) + field[iy, ix + 1] * ax
            upper = field[iy+1, ix] * (1 - ax) + field[iy+1, ix + 1] * ax
            return lower * (1 - ay) + upper * ay

        veins = 10 * noise(37, 3) + 8 * noise(90, 11) + 4 * noise(120, 1)
        grain = rng.standard_normal(v.shape)
        edge = abs(u) ** 16
        midrib = np.exp(-((u / .042) ** 2))
        rgb = blend(start, end, v)
        if rect in LEAVES:
            # Stripes break into islands of pale scales that follow the leaf veins.
            warp = v + .018 * u**2 + .017 * noise(2, 5) + .005 * noise(6, 32)
            warp += .002 * noise(31, 140) + .0007 * grain
            phase = tau * (rng.uniform(8, 14) * warp + .45 * noise(2, 7))
            band = .5 * np.cos(phase) + .14 * np.cos(2.7 * phase) + .16 * noise(6, 30)
            band += .19 * noise(23, 178) + .095 * grain
            scales = .029 + .42 * np.clip((band - .14) * 2.1, 0, 1)
            scales *= np.clip(8 * v - .65, 0, 1) * (1 - .48 * midrib)
            rgb += (veins + 9 * noise(5, 12) + 3 * grain + 15 * midrib)[..., None]
            rgb = blend(rgb, (193, 210, 186), scales)
            rgb = blend(rgb, (190, 187, 107), .65 * edge**3)
            # Older outer foliage has a few sun-cured spots and a dry spine.
            age = 1 - LEAVES.index(rect) / len(LEAVES)
            damage = noise(14, 105) + .12 * grain + .23 * edge
            rgb = blend(rgb, (115, 65, 32), age * np.clip(5 * (damage - .87), 0, 1))
            dry = 1 - (.004 + .015 * age**3) * (1 + .4 * noise(7, 5))
            rgb = blend(rgb, (103, 54, 31), (v - dry) * 180)
            rgb = blend((61, 39, 22), rgb, 8 * v)
        elif rect in BRACTS:
            rgb += (veins + grain * 4 + 9 * midrib + 11 * noise(3, 7))[..., None]
            rgb = blend(rgb, (255, 195, 194), .65 * edge + .21 * midrib)
            rgb = blend(rgb, (255, 169, 142), np.clip(v - .83, 0, 1) * 4)
        elif rect == PETAL:
            rgb = blend(rgb, (87, 56, 199), 3.4 * v)
            rgb = blend(rgb, (63, 112, 248), 3 * (v - .48))
            rgb = blend(rgb, (191, 180, 254), .65 * edge + 11 * (v - .92).clip(0))
            rgb += (veins * .65 + grain * 2)[..., None]
        else:
            rgb += (.7 * veins + 3 * grain)[..., None]
        tile = np.pad(rgb.clip(0, 255).astype(np.uint8),
                      ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")
        canvas[y:y + rect[3], x:x + rect[2]] = tile

    for rect, tones in zip(LEAVES, [
        ((61, 74, 33), (78, 117, 61)), ((44, 79, 44), (59, 112, 62)),
        ((34, 76, 43), (50, 129, 77)), ((34, 86, 57), (69, 130, 73)),
        ((49, 89, 36), (97, 148, 65)), ((52, 90, 44), (81, 158, 84)),
    ]):
        patch(rect, *tones)
    patch(BRACTS[0], (146, 12, 48), (254, 74, 111))
    patch(BRACTS[1], (183, 17, 74), (255, 108, 153))
    patch(SCAPE, (89, 71, 40), (188, 32, 64))
    patch(PETAL, (218, 175, 227), (53, 49, 173))
    patch(TOOTH, (107, 82, 45), (46, 24, 17))
    patch(ANTHER, (255, 143, 17), (255, 230, 105))
    patch(SHEATH, (56, 34, 14), (113, 75, 25))
    return canvas


def encode_png(pixels):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\0" + row.tobytes() for row in pixels[::-1])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(scanlines, 9)) + chunk(b"IEND", b""))


def add_material(obj):
    mat = bpy.data.materials.new("Silver scales and rose bracts")
    mat.use_nodes = True
    mat.use_backface_culling = False
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.location = (-550, 290)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "Bromeliad.png"
        path.write_bytes(encode_png(paint()))
        tex.image = bpy.data.images.load(str(path))
        tex.image.pack()
        tex.image.filepath_raw = tex.image.packed_files[0].filepath = f"//{path.name}"
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = .54
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)


def radial(angle):
    return Vector((cos(angle), sin(angle), 0))


def bezier(points, t):
    a, b, c, d = points
    s = 1 - t
    p = s**3 * a + 3 * s*s*t * b + 3 * s*t*t * c + t**3 * d
    tangent = s*s * (b - a) + 2 * s*t * (c - b) + t*t * (d - c)
    return p, tangent.normalized()


def uv(rect, u, v):
    x, y, w, h = rect
    return ((x + PAD + u * (w - 2 * PAD)) / SIZE,
            (y + PAD + v * (h - 2 * PAD)) / SIZE)


class Bromeliad:
    def __init__(self):
        self.verts, self.polys, self.uvs = [], [], []
        self.rng = Random(842)

    def point(self, p):
        self.verts.append(p)
        return len(self.verts) - 1

    def face(self, ids, rect, coords):
        self.polys.append(ids)
        self.uvs.extend(uv(rect, u, v) for u, v in coords)

    def loft(self, rows, rect, closed=False):
        count = len(rows[0][0])
        n = count if closed else count - 1
        for (base, v), (top, w) in zip(rows, rows[1:]):
            for j in range(n):
                k = (j + 1) % count
                u, t = j / n, (j + 1) / n
                self.face((base[j], base[k], top[k], top[j]), rect,
                          ((u, v), (t, v), (t, w), (u, w)))

    def stem(self, origin, axis, levels, n, rect):
        a = axis.orthogonal().normalized()
        b = axis.cross(a)
        rows = []
        for z, r in levels:
            row = []
            for j in range(n):
                angle = tau * j / n
                row.append(self.point(origin + axis*z + r*(a*cos(angle) + b*sin(angle))))
            rows.append((row, z / levels[-1][0]))
        self.loft(rows, rect, closed=True)
        ring = [(.5 + .42 * cos(tau*j/n), .5 + .42 * sin(tau*j/n)) for j in range(n)]
        self.face(rows[0][0][::-1], rect, ring[::-1])
        self.face(rows[-1][0], rect, ring)

    def blade(self, points, side, width, rect, roll, leaf=False, teeth=True):
        """Build a channel section that opens as it curls away from the central tank."""
        rand = self.rng.uniform
        count = 24 if leaf else 10
        slices = 8 if leaf else 6
        steps = [i / count for i in range(count)]
        if leaf:
            steps.extend((.976, .988))
        rows = []
        phase = rand(0, tau)
        for t in steps:
            center, forward = bezier(points, t)
            lateral = (side - side.dot(forward)*forward).normalized()
            normal = forward.cross(lateral)
            twist = roll * t**1.6 + .05 * sin(t*9 + phase)
            across = cos(twist) * lateral + sin(twist) * normal
            up = forward.cross(across)
            if leaf:
                # Retain a broad, rounded blade almost to the terminal spine.
                span = (1 + .14*cos(5*t)) * (1 - t**8)**.73 * (1 - .15*t)
                cup = .43 - .24 * sin(t*2.1) + .06*sin(8*t + phase)
            else:
                span = (1 - t)**.77 * (.64 + .58*sin(t*3.7))
                cup = .65 - .39*t
            half = width * .5 * span
            row = []
            for j in range(slices + 1):
                f = 2*j / slices - 1
                rim = abs(f)**4
                wave = .047 * sin(phase + t*24 + f*1.8) * rim
                arch = cup * (.70*f*f + .30*rim) + .072*abs(f) + wave
                row.append(self.point(center + half * (across*f + up*arch)))
            rows.append((row, t))
        self.loft(rows, rect)
        tip = self.point(points[-1])
        edge, v = rows[-1]
        for j in range(slices):
            self.face((edge[j], edge[j+1], tip), rect,
                      ((j/slices, v), ((j+1)/slices, v), (.5, 1)))
        if teeth:
            for (lower, t), (upper, s) in zip(rows[3:], rows[4:]):
                for i, j in ((0, 1), (-1, -2)):
                    a, b = self.verts[lower[i]], self.verts[upper[i]]
                    outer = (a - self.verts[lower[j]]).normalized()
                    scale = (.0026 if leaf else .0015) * rand(.66, 1.29)
                    mid = a.lerp(b, rand(.34, .62))
                    reach = mid + scale * (outer + .91 * (b-a).normalized())
                    base = (b-a).normalized() * (scale * .51)
                    ids = [self.point(p) for p in (mid-base, mid+base, reach)]
                    self.face(ids, TOOTH if leaf else rect, ((.33, .1), (.66, .1), (.5, .98)))

    def foliage(self):
        rand = self.rng.uniform
        # Radial and vertical Bezier handles for successive stages of growth.
        profiles = [
            (0,  (.037, .014, .066, .204, .233, .187, .181, .022, .078)),
            (4,  (.034, .018, .063, .298, .387, .269, .332, .070, .091)),
            (8,  (.029, .021, .053, .359, .373, .367, .354, .150, .089)),
            (13, (.022, .025, .046, .357, .261, .419, .274, .263, .083)),
            (17, (.016, .038, .034, .313, .163, .426, .211, .343, .071)),
            (20, (.012, .048, .028, .274, .076, .373, .105, .351, .058)),
        ]
        for i in range(21):
            angle = .2 + i * SPIRAL + rand(-.065, .065)
            out = radial(angle)
            side = UP.cross(out)
            for (j, start), (k, end) in zip(profiles, profiles[1:]):
                if j <= i <= k:
                    p = [a + (b-a) * (i-j)/(k-j) for a, b in zip(start, end)]
                    break
            size, sway = rand(.93, 1.075), rand(-.054, .054)
            points = [out*p[0] + UP*p[1],
                      out*p[2] + UP*p[3]*rand(.91, 1.11),
                      out*p[4]*size + UP*p[5]*rand(.92, 1.11) + side*sway*.32,
                      out*p[6]*size + UP*p[7]*rand(.79, 1.14) + side*sway]
            color = LEAVES[min(5, int((i + rand(0, 3)) / 4))]
            self.blade(points, side, p[8]*rand(.96, 1.04), color, rand(-.92, .92), leaf=True)

    def floret(self, origin, direction, side, length, open_flower):
        # Three curved lobes emerge from a narrow tubular corolla.
        up = direction.cross(side)
        self.stem(origin, direction, [(0, .0026), (.47*length, .0042),
                                    (.69*length, .0040)], 7, PETAL)
        for j in range(3):
            angle = tau * j / 3
            normal = side*cos(angle) + up*sin(angle)
            across = direction.cross(normal)
            rows = []
            for t, r, w in [(.45, .0035, .0042), (.72, .0043, .0048),
                            (.92, .0060, .0058), (1., .011, .0047), (.994, .014, .0018)]:
                if not open_flower:
                    r = .004 * (1 - .86*t**12)
                row = []
                for f in (-1, 0, 1):
                    row.append(self.point(origin + direction*(length*t)
                                          + normal*(r - .0014*f*f) + across*(w*f)))
                rows.append((row, (t-.45)/.565))
            self.loft(rows, PETAL)
        if open_flower:
            for j in range(3):
                a = tau * (j + .5) / 3
                offset = side*cos(a) + up*sin(a)
                start = origin + .68 * length * direction + .0017*offset
                self.stem(start, direction, [(0, .00041), (.32*length, .00055),
                          (.33*length, .00115), (.38*length, .00092)], 4, ANTHER)

    def flower(self):
        rand = self.rng.uniform
        axis = Vector((.082, -.022, 1)).normalized()
        root = UP*.042
        self.stem(root, axis, [(0, .012), (.13, .013), (.29, .009),
                  (.35, .012), (.385, .022), (.435, .018), (.482, .004)], 12, SCAPE)
        # Narrow protective scales encircle the stalk below the flower head.
        for i in range(11):
            z = .143 + .019 * i
            base = root + axis*z
            out = radial(i*SPIRAL)
            side = axis.cross(out).normalized()
            controls = [base + out*.006, base + axis*.05 + out*.026,
                        base + axis*.074 + out*.016, base + axis*.104 + out*rand(.022, .048)]
            self.blade(controls, side, .036, BRACTS[0], rand(-.2, .2), teeth=False)
        # Successively shorter, more upright bracts form the pyramidal head.
        for i in range(45):
            t = i / 44
            angle = i * SPIRAL + .32 + rand(-.055, .055)
            out = radial(angle)
            side = axis.cross(out).normalized()
            base = root + axis * (.342 + .136*t)
            spread = (.127 * (1-t)**.87 + .008) * rand(.88, 1.09)
            rise = (.039 + .052*sin(t*2.65)) * rand(.80, 1.16)
            a = base + out*.006
            b = base + axis*.041 + out*spread*.37
            c = base + axis*(rise*.87 + .016) + out*spread*.76
            d = base + axis*rise + out*spread + side*rand(-.009, .009)
            width = .061 - .035*t
            self.blade([a, b, c, d], side, width, BRACTS[(i+1) % 2], rand(-.38, .38))
            if 8 <= i <= 36 and i % 3 != 0:
                pos, _ = bezier([a, b, c, d], .35)
                direction = (axis + out * rand(.62, 1.16)).normalized()
                self.floret(pos, direction, side, rand(.043, .058), i % 5 in (1, 2, 4))

    def build(self):
        self.stem(Vector((0, 0, 0)), UP, [(0, .020), (.009, .032), (.027, .042),
                  (.064, .037), (.083, .019)], 16, SHEATH)
        self.foliage()
        self.flower()
        # Old basal sheaths overlap the heel of the rosette.
        for i in range(7):
            out = radial(i * SPIRAL)
            points = [out*.018 + UP*.002, out*.054 + UP*.008,
                      out*.047 + UP*.043, out*.068 + UP*self.rng.uniform(.049, .077)]
            self.blade(points, UP.cross(out), .056, SHEATH, -.23, teeth=False)
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata(self.verts, [], self.polys, shade_flat=False)
        mesh.update()
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", [c for pair in self.uvs for c in pair])
        mesh.calc_loop_triangles()
        assert not mesh.validate()
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.context.view_layer.update()
        return obj


def studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (.69, .83, 1, 1)
    background.inputs["Strength"].default_value = .36
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -.0001))
    ground = bpy.data.materials.new("Slate")
    ground.use_nodes = True
    shader = ground.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.055, .082, .096, 1)
    shader.inputs["Roughness"].default_value = .93
    bpy.context.object.data.materials.append(ground)

    def aim(obj, target=(0, 0, .268)):
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.62, -1.67, .97))
    camera = scene.camera = bpy.context.object
    camera.data.lens = 83
    aim(camera)
    for position, watts, size, tint in [
        ((-.88, -.72, 1.38), 41, .83, (1, .88, .72)),
        ((.48, .83, 1.18), 51, .55, (.74, .90, 1)),
        ((.64, -.83, .78), 11, .66, (.82, .91, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=position)
        light = bpy.context.object
        light.data.energy = watts
        light.data.color = tint
        light.data.shape = "DISK"
        light.data.size = size
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    obj = Bromeliad().build()
    add_material(obj)
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    obj["asset_id"] = SLUG
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                view = space.region_3d
                view.view_distance = 1.16
                view.view_location.z = .27
                view.view_rotation = Vector((-.62, 1.67, -.7)).to_track_quat("-Z", "Y")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True,
                              export_yup=True, export_image_format="AUTO")
    entry = {
        "id": SLUG, "kind": "mesh", "label": LABEL,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(PACK.parents[1]).as_posix(), "object": LABEL},
        "glb": GLB.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(axis, 4) for axis in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
