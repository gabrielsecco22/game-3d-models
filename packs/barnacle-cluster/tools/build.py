"""Generate an original acorn barnacle colony, including its two packed maps."""
import json
from math import cos, sin, tau, hypot
from pathlib import Path
from random import Random
from struct import pack
from zlib import crc32, compress

import bpy
import numpy as np
from mathutils import Vector


ROOT = Path(__file__).resolve().parents[1]
SLUG = "barnacle-cluster"
NAME = "Barnacle Cluster"
DESCRIPTION = ("Thirteen acorn barnacles with ridged shell plates, recessed valves and "
               "two empty shells for marine hulls, rocks and pilings.")
TAGS = ["barnacles", "marine", "biofouling", "hull", "shells"]
BLEND = ROOT / "library" / (SLUG + ".blend")
GLB = ROOT / "exports" / (SLUG + ".glb")
PREVIEW = ROOT / "preview.png"
SIZE = 1024

# Millimetres. The rotation aligns the long axis of the aperture.
# X, Y, radius, height, rotation in radians, segments per plate, UV island in pixels.
SHELLS = [
    (-4, 0, 12, 14.1, .68, 14, (0, 0, 1024, 256)),
    (15, 5, 10, 10.9, 2.25, 12, (0, 256, 722, 462)),
    (-19, 9, 8.7, 9, 1.47, 12, (0, 462, 659, 634)),
    (7, -11, 7.1, 9, -.43, 10, (0, 634, 555, 796)),
    (-18, -5, 6.4, 6, 2.7, 10, (555, 634, 1024, 796)),
    (-7, -15, 5.3, 4.5, -1, 8, (0, 796, 396, 936)),
    (19, -8, 4.7, 4.6, .39, 8, (659, 462, 1024, 554)),
    (4, 14, 5.1, 8, -1.31, 8, (396, 796, 802, 936)),
    (-28, 0, 4, 3.8, -.32, 6, (722, 256, 1024, 368)),
    (25, 0, 3.3, 2.8, 1, 6, (722, 368, 1024, 462)),
    (-21, -13, 3.4, 3.7, 1.72, 6, (659, 554, 1024, 634)),
    (-13, -12, 3.1, 3, -1.9, 6, (802, 796, 1024, 868)),
    (13, 15, 2.9, 2.5, .63, 6, (802, 868, 1024, 936)),
]
EMPTY = {2, 9}

# Unrolled shell wall, lip, inner wall and paired valves. Each station has a UV
# ordinate, a transverse radius, a longitudinal radius and a nominal height.
PROFILE = [
    (0, .990, .990, .00),
    (.035, 1.015, 1.015, .032),
    (.068, 1.004, 1.004, .065),
    (.103, .945, .945, .123),
    (.159, .920, .920, .196),
    (.250, .809, .830, .366),
    (.339, .715, .769, .531),
    (.425, .626, .711, .692),
    (.512, .564, .659, .856),
    (.562, .508, .619, .963),
    (.583, .476, .596, .998),
    (.611, .389, .521, .972),
    (.644, .357, .490, .912),
    (.755, .353, .489, .671),
    (.786, .325, .443, .641),
    (.823, .257, .405, .706),
    (.887, .129, .365, .777),
    (.914, .075, .335, .794),
    (.940, .039, .311, .781),
    (.975, .030, .298, .693),
    (1, .021, .267, .644),
]


def noise(x, y, nx, ny, rng):
    """Periodic along the circumference to hide the seam behind the sixth plate."""
    grid = rng.uniform(-1, 1, (ny + 1, nx))
    x = x * nx
    y = np.clip(y, 0, 1 - 1e-8) * ny
    a = np.floor(x).astype(int)
    b = np.floor(y).astype(int)
    t = x - a
    s = y - b
    t = t * t * (3 - 2 * t)
    s = s * s * (3 - 2 * s)
    low = grid[b, a % nx] * (1 - t) + grid[b, (a + 1) % nx] * t
    high = grid[b + 1, a % nx] * (1 - t) + grid[b + 1, (a + 1) % nx] * t
    return low * (1 - s) + high * s


def mix(rgb, other, amount):
    return rgb + (other - rgb) * np.clip(amount, 0, 1)[..., None]


class Atlas:
    def __init__(self):
        self.color = np.full((SIZE, SIZE, 3), (39, 31, 32), np.uint8)
        self.normal = np.full_like(self.color, (128, 128, 255))

    def paint(self, index, bounds, ribs):
        """Lay pigments and fine growth lines along the six plates, in shell space."""
        rng = np.random.default_rng(873 + index)
        x0, y0, x1, y1 = bounds
        u = (np.arange(x1 - x0)[None, :] - 3.5) / (x1 - x0 - 8)
        v = (np.arange(y1 - y0)[:, None] - 3.5) / (y1 - y0 - 8)
        patch = noise(u, v, 16, 9, rng)
        chip = noise(u, v, 51, 28, rng)
        grit = noise(u, v, 191, 73, rng)
        grain = rng.uniform(-1, 1, patch.shape)
        warp = noise(u, v, 28, 4, rng)
        plate = 6 * u + .017 * warp + .006 * grit
        cut = np.exp(-((np.abs(plate - np.rint(plate)) / .038) ** 2))
        flute = np.cos(tau * (ribs * (u + .001 * warp) + .044 * patch))
        needle = noise(u, v, 131, 3, rng)
        shell = v + .016 * patch + .006 * chip
        stratum = np.sin(tau * (30 * shell + .064 * grit))
        stain = noise(u, v, 33, 2, rng)
        salt = noise(u, v, 10, 5, rng)
        shade = rng.uniform(-1, 1)
        base = np.array([193, 171, 140]) + shade * np.array([14, 20, 27])
        shell_color = mix(base, np.array([104, 60, 65]),
                          (stain * .96 + patch * .24 + .25) * (1 - .75 * v))
        shell_color = mix(shell_color, [227, 219, 194], .24 + .72 * salt + .39 * chip)
        algae = np.clip(1.10 - v * 4.30 + patch * .53 + chip * .52, 0, 1)
        shell_color = mix(shell_color, [82, 83, 53], algae * .95)
        # A pale, abraded edge and a warm interior transition into the dark opening.
        rim = np.exp(-((shell - .585) / .073) ** 2)
        shell_color = mix(shell_color, [242, 229, 203], .86 * rim)
        shell_color = mix(shell_color, [43, 25, 30], (v - .629) * 8.95 + .075 * patch)
        shell_color *= (1 + (flute * .090 + needle * .13 - .50 * cut
                             + .069 * stratum + .075 * patch))[..., None]
        relief = (.46 * flute + .15 * needle - .73 * cut + .13 * stratum)
        if index not in EMPTY:
            valve = np.clip(1 - ((v - .898) / .091) ** 2, 0, 1)
            folds = np.sin(tau * (v * 38 + .23 * np.cos(tau * u * 2) + .12 * chip))
            lid = mix(np.array([105, 68, 55]), [210, 169, 119],
                      .46 + .37 * patch + .16 * folds)
            lid *= (1 - .37 * np.exp(-((np.sin(tau * u) - .92) / .048) ** 2))[..., None]
            shell_color = mix(shell_color, lid, valve * .86)
            relief = np.where(v > .79, .15 * folds, relief)
        shell_color = mix(shell_color, [26, 19, 23], (v - .939) * 22)
        shell_color += (grit * 17 + grain * 15 + chip * 16)[..., None] * np.clip(
            shell_color / 122, .2, 1)
        self.color[y0:y1, x0:x1] = np.clip(shell_color, 0, 255).astype(np.uint8)

        # Tangent-space normal detail follows the UV axes, including the inner wall.
        dv, du = np.gradient(relief + .15 * grit + .13 * grain + .16 * chip)
        amount = np.clip((.996 - v) * 25, 0, 1)
        n = np.stack((-du * amount, -dv * amount, np.ones_like(du)), axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        self.normal[y0:y1, x0:x1] = np.rint(127.5 * (n + 1)).astype(np.uint8)


def packed_texture(name, pixels, color_space):
    """Write the PNG straight into the blend, with no loose texture files."""
    def chunk(code, data):
        return pack(">I", len(data)) + code + data + pack(">I", crc32(code + data))

    # Encode relief with a small palette of unit normals. Quadratic spacing
    # retains subtle slopes while reserving a few entries for deep grooves.
    palette = b""
    if color_space == "Non-Color":
        slopes = (pixels[:, :, :2].astype(float) - 127.5) / (pixels[:, :, 2:] - 127.5)
        code = np.rint(7 * np.sign(slopes) * np.sqrt(np.minimum(1, np.abs(slopes))))
        x, y = (7 + code).astype(np.uint8).transpose(2, 0, 1)
        pixels = x + y * 15
        ramp = np.arange(-7, 8) / 7
        sx, sy = np.meshgrid(ramp * np.abs(ramp), ramp * np.abs(ramp))
        vectors = np.stack((sx, sy, np.ones_like(sx)), axis=-1)
        vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
        palette = chunk(b"PLTE", np.rint(127.5 * (1 + vectors)).astype(np.uint8).tobytes())
    header = pack(">IIBBBBB", SIZE, SIZE, 8, 3 if palette else 2, 0, 0, 0)
    raw = b"".join(b"\0" + line.tobytes() for line in pixels[::-1])
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + palette +
           chunk(b"IDAT", compress(raw, 9)) + chunk(b"IEND", b""))
    image = bpy.data.images.new(name, width=SIZE, height=SIZE, alpha=False)
    image.filepath_raw = "//" + name + ".png"
    image.source = "FILE"
    image.colorspace_settings.name = color_space
    image.pack(data=png, data_len=len(png))
    return image


def material(atlas):
    mat = bpy.data.materials.new("Barnacles | Weathered calcite")
    mat.use_nodes = True
    mat.use_backface_culling = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = .64
    base = nodes.new("ShaderNodeTexImage")
    base.location = (-740, 300)
    base.image = packed_texture("Barnacle Pigment", atlas.color, "sRGB")
    link(base.outputs["Color"], shader.inputs["Base Color"])
    detail = nodes.new("ShaderNodeTexImage")
    detail.location = (-740, -35)
    detail.image = packed_texture("Barnacle Relief", atlas.normal, "Non-Color")
    normal = nodes.new("ShaderNodeNormalMap")
    normal.location = (-395, -35)
    normal.inputs["Strength"].default_value = 1.04
    link(detail.outputs["Color"], normal.inputs["Color"])
    link(normal.outputs["Normal"], shader.inputs["Normal"])
    nodes.active = base
    return mat


def contact_planes(index):
    """Clip the foot against weighted bisectors of its nearest neighbours."""
    x, y, r = SHELLS[index][:3]
    for j, (a, b, radius, *_) in enumerate(SHELLS):
        if j == index:
            continue
        d = hypot(a - x, b - y)
        if d < 1.24 * (r + radius):
            yield (a - x) / d, (b - y) / d, d * r / (r + radius) - .023


class Colony:
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.uv = []
        self.atlas = Atlas()

    def face(self, indices, uv):
        self.faces.append(indices)
        self.uv.extend((u / SIZE, v / SIZE) for u, v in uv)

    def cap(self, ring, center, index, bottom):
        """A small independent circular island for each underside and aperture floor."""
        count = len(ring)
        mid = len(self.vertices)
        self.vertices.append(center)
        x = 39 + 78 * index
        y = 977 if bottom else 1012
        radius = 28 if bottom else 5
        sign = -1 if bottom else 1
        coords = [(x + radius * cos(tau * i / count), y + sign * radius * sin(tau * i / count))
                  for i in range(count)]
        for i in range(count):
            j = (i + sign) % count
            self.face((ring[i], ring[j], mid), (coords[i], coords[j], (x, y)))

    def specimen(self, index):
        x, y, r, height, rot, divisions, bounds = SHELLS[index]
        count = divisions * 6
        rng = Random(723 + index)
        ribs = count // 2
        self.atlas.paint(index, bounds, ribs)
        planes = list(contact_planes(index))
        phase = rng.uniform(0, tau)
        lean_x = rng.uniform(-.16, .16)
        lean_y = rng.uniform(-.14, .14)
        tilt = rng.uniform(-.14, .14)
        width = rng.uniform(.82, 1.12)
        profile = PROFILE
        if index in EMPTY:
            profile = PROFILE[:14] + [
                (.852, .373, .491, .351),
                (.958, .365, .445, .147),
                (1, .241, .292, .101),
            ]
        # Offsets for uneven plate widths, a broken crest and fluted edges.
        samples = []
        for i in range(count):
            a = tau * i / count
            angle = a + .085 * sin(2 * a + phase) * sin(a) + rng.uniform(-.19, .19) * tau / count
            seam = 1 if i % divisions == 0 else 0
            flute = (-1 if i % 2 == 0 else 1) * rng.uniform(.50, 1.37)
            notch = rng.uniform(-.041, .041) - seam * .074
            samples.append((angle, seam, flute, notch))

        x0, y0, x1, y1 = bounds
        u = [x0 + 4 + (x1 - x0 - 8) * i / count for i in range(count + 1)]
        for level, (v, rx, ry, h) in enumerate(profile):
            current = []
            for i, (angle, seam, flute, notch) in enumerate(samples):
                a = tau * i / count
                outer = max(0, min(1, (level - 10) / 3))
                angle += outer * (a - angle)
                # The broad, crowded foot transitions toward a smaller diamond-shaped lip.
                sn, cs = sin(angle), -cos(angle)
                diamond = 1 / (1 + .59 * (abs(cs) + abs(sn) - 1))
                narrowing = min(1, h ** 2 + outer)
                asymmetry = (.034 * sin(3 * a + phase) + .043 * cos(2 * a + .2 * phase)
                             + .025 * sin(5 * a + phase * 3))
                groove = .024 * flute - .065 * seam
                crust = .012 * sin(15 * h + 5 * a + phase)
                radius = (1 + (1 - outer) * (asymmetry + groove + crust))
                radius *= 1 + narrowing * (diamond - 1)
                dx = rx * sn * radius * (1 + (width - 1) * narrowing)
                dy = ry * cs * radius
                jagged = notch + .043 * sin(3 * angle + phase) + .069 * cos(2 * angle)
                z = h * (1 + .06 * cs + tilt * sn + jagged * (1 - outer * .91))
                if 0 < level < 9:
                    z += .011 * sin(6 * angle + .8 * level + phase)
                if level >= 14 and index not in EMPTY:
                    # Two ridged valves with a recessed slit and a transverse joint.
                    dx += .013 * sin(6 * dy + phase)
                    crest = max(0, 1 - abs(level - 17) * .25)
                    z += crest * (.096 * abs(sn) - .051 * cos(4 * angle)
                                  - .039 * abs(cs) + .015 * sin(7 * angle + phase))
                lean = min(1, h ** 1.5 + outer)
                dx += lean_x * lean
                dy += lean_y * lean
                px = r * (cos(rot) * dx - sin(rot) * dy)
                py = r * (sin(rot) * dx + cos(rot) * dy)
                for nx, ny, limit in planes:
                    distance = nx * px + ny * py
                    if distance > limit:
                        factor = (limit - (distance - limit) * .045) / distance
                        px *= factor
                        py *= factor
                current.append(len(self.vertices))
                self.vertices.append((x + px, y + py, height * z))
            v1 = y0 + 4 + v * (y1 - y0 - 8)
            if level:
                for i in range(count):
                    j = (i + 1) % count
                    self.face((previous[i], previous[j], current[j], current[i]),
                              ((u[i], v0), (u[i + 1], v0), (u[i + 1], v1), (u[i], v1)))
            else:
                self.cap(current, (x, y, 0), index, True)
            previous, v0 = current, v1
        center = np.mean([self.vertices[i] for i in previous], axis=0)
        center[2] -= height * .03
        self.cap(previous, center, index, False)

    def build(self):
        for i in range(len(SHELLS)):
            self.specimen(i)
        points = np.array(self.vertices)
        points[:, :2] -= (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) / 2
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata((points * .001).tolist(), [], self.faces, shade_flat=False)
        mesh.update()
        assert not mesh.validate()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.array(self.uv, dtype=np.float32).ravel())
        mesh.materials.append(material(self.atlas))
        mesh.calc_loop_triangles()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        obj["asset_id"] = SLUG
        bpy.context.view_layer.update()
        return obj


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 788
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.filepath = str(PREVIEW)
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (.48, .65, .77, 1)
    background.inputs[1].default_value = .39
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -.000002))
    floor = bpy.data.materials.new("Slate")
    floor.use_nodes = True
    shader = floor.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.028, .052, .066, 1)
    shader.inputs["Roughness"].default_value = .89
    bpy.context.object.data.materials.append(floor)
    target = Vector((0, 0, .0045))

    def aim(obj):
        obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.037, -.124, .114))
    camera = bpy.context.object
    camera.data.lens = 88
    camera.data.clip_start = .001
    aim(camera)
    scene.camera = camera
    for position, energy, size, color in (
        ((-.052, -.043, .065), .121, .028, (1, .84, .69)),
        ((.027, .041, .056), .114, .038, (.75, .88, 1)),
        ((.063, -.037, .017), .035, .053, (.76, .94, 1)),
    ):
        bpy.ops.object.light_add(type="AREA", location=position)
        light = bpy.context.object
        light.data.energy = energy
        light.data.size = size
        light.data.shape = "DISK"
        light.data.color = color
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    obj = Colony().build()
    for area in (a for screen in bpy.data.screens for a in screen.areas if a.type == "VIEW_3D"):
        view = area.spaces.active
        view.clip_start = .0001
        view.shading.color_type = "TEXTURE"
        view.region_3d.view_distance = .089
        view.region_3d.view_location.z = .0045
        view.region_3d.view_rotation = Vector((-.037, .124, -.110)).to_track_quat("-Z", "Y")
    for path in (BLEND, GLB):
        path.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True,
                              export_yup=True, export_tangents=True)
    entry = {
        "id": SLUG, "kind": "mesh", "label": NAME,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(d, 6) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
