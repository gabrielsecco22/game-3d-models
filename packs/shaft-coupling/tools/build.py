"""Build an original keyed marine shaft coupling using Blender 4.5 LTS."""
import json
from math import cos, dist, pi, sin, sqrt, tau
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import bpy
from mathutils import Vector
import numpy as np

PACK = Path(__file__).resolve().parents[1]
SLUG = "shaft-coupling"
NAME = "Marine Shaft Coupling"
DESCRIPTION = ("Paired enamelled flanges with eight through-bolts, eight open holes and "
               "a keyed 44.2 mm through-bore for a nominal 44 mm shaft along Blender Y.")
TAGS = ["marine", "propulsion", "shaft", "coupling", "flange"]
LIBRARY = PACK / "library" / (SLUG + ".blend")
EXPORT = PACK / "exports" / (SLUG + ".glb")
RENDER = PACK / "preview.png"
SIZE = 1024
TEAL, STEEL, RECESS, OXIDE, BRIGHT = range(5)
PITCH_RADIUS = 65.5


class Coupling:
    """Work in millimetres. Positive profile distances point along Blender -Y."""

    def __init__(self):
        self.positions = []
        self.faces = []
        self.uvs = []
        self.finishes = []
        self.side = 1

    def vertex(self, x, d, z):
        self.positions.append((x, -d * self.side, z))
        return len(self.positions) - 1

    def ring(self, d, radius, count=96, angle=-pi / 16, center=(0, 0), keyed=False,
             hexagonal=False):
        ring = []
        for i in range(count):
            theta = angle + i * tau / count
            x, z = radius * cos(theta), radius * sin(theta)
            if hexagonal:
                # Three vertices per flat form the transition into the round chamfers.
                a = angle + (i // 3) * pi / 3
                b = a + pi / 3
                t = (i % 3) / 3
                x = radius * ((1 - t) * cos(a) + t * cos(b))
                z = radius * ((1 - t) * sin(a) + t * sin(b))
            if keyed:
                # Leave room for a 12 mm parallel key in the upper wall of the bore.
                k = i - 27
                w = 6 + (radius - 22.1)
                if abs(k) <= 4:
                    x = -k * w / 4
                    z = radius + 3.5
                elif abs(k) == 5:
                    x = -w if k > 0 else w
                    z = sqrt(radius ** 2 - w ** 2)
            ring.append(self.vertex(x + center[0], d, z + center[1]))
        return ring

    def face(self, ids, finish, coords=None, reverse=False):
        if coords is None:
            coords = [(self.positions[i][0], self.positions[i][2]) for i in ids]
        if reverse != (self.side < 0):
            ids = ids[::-1]
            coords = coords[::-1]
        self.faces.append(ids)
        self.finishes.append(finish)
        self.uvs.extend(coords)

    def strip(self, rings, finishes):
        """Develop the profile into rectangular UV strips, with seams every quarter turn."""
        count = len(rings[0])
        n = count // 4 if count == 96 else count
        lengths = [0]
        reference = rings[len(rings) // 2]
        for i, first in enumerate(reference):
            lengths.append(lengths[-1] + dist(self.positions[first],
                                               self.positions[reference[(i+1) % count]]))
        v = 0
        for a, b, finish in zip(rings[:-1], rings[1:], finishes, strict=True):
            h = dist(self.positions[a[0]], self.positions[b[0]])
            for i in range(count):
                j = (i + 1) % count
                low = lengths[i] - lengths[(i // n) * n]
                high = lengths[i+1] - lengths[(i // n) * n]
                self.face([a[i], a[j], b[j], b[i]], finish,
                          [(low, v), (high, v), (high, v+h), (low, v+h)])
            v += h

    def flange(self, side):
        self.side = side
        # Recess at the split, rolled outer edge and relieved band on the rim.
        outside = [
            (.04, 83, RECESS), (.04, 85.8, STEEL), (.8, 86.8, STEEL),
            (1.8, 87.5, TEAL), (10.9, 87.5, TEAL), (11.5, 87.3, STEEL),
            (12.2, 87.3, STEEL), (13.7, 86.7, STEEL), (14.5, 85.6, STEEL),
            (14.5, 83, STEEL),
        ]
        rim = [self.ring(d, r) for d, r, _ in outside]
        self.strip(rim, [finish for _, _, finish in outside[1:]])
        # Fillet, tapered hub, machined lip with a concentric groove, and keyed bore.
        inside = [
            (14.5, 47.5, TEAL), (14.8, 45.1, TEAL), (15.9, 42.9, TEAL),
            (17.8, 41.1, TEAL), (20.4, 40.1, TEAL), (46, 36.8, TEAL),
            (49.5, 36.8, TEAL), (50.4, 36, TEAL), (50.4, 34.9, STEEL),
            (51.3, 34, RECESS), (53.8, 34, RECESS), (54.6, 34.9, STEEL),
            (55, 35.2, STEEL), (60.8, 35.2, STEEL), (62, 34, BRIGHT),
            (62, 31.6, STEEL), (61.65, 31.25, OXIDE), (62, 30.9, STEEL),
            (62, 29.2, STEEL), (62, 23.1, STEEL), (61, 22.1, BRIGHT),
            (1.1, 22.1, RECESS), (.04, 23.1, STEEL), (.04, 47.5, RECESS),
        ]
        hub = [self.ring(d, r, keyed=(r <= 23.1)) for d, r, _ in inside]
        self.strip(hub[:9], [f for _, _, f in inside[1:9]])
        self.strip(hub[8:19], [f for _, _, f in inside[9:19]])
        for i in range(96):
            j = (i + 1) % 96
            self.face([hub[18][i], hub[18][j], hub[19][j], hub[19][i]], STEEL)
            self.face([hub[-2][i], hub[-2][j], hub[-1][j], hub[-1][i]], RECESS)
        self.strip(hub[19:23], [BRIGHT, RECESS, STEEL])

        # Each annular sector has a real opening. Adjacent sectors share radial edges.
        centers = [self.ring(d, PITCH_RADIUS, 16) for d in (14.5, .04)]
        for sector in range(16):
            angle = sector * pi / 8
            center = (PITCH_RADIUS * cos(angle), PITCH_RADIUS * sin(angle))
            r = 5.3 if sector % 2 == 0 else 3.8
            wall = [self.ring(d, radius, 16, angle - 3*pi/8, center) for d, radius in
                    [(14.5, r + .95), (13.55, r), (.65, r), (.04, r + .5)]]
            self.strip(wall, [BRIGHT, RECESS, OXIDE])
            arc = [(sector * 6 + i) % 96 for i in range(7)]
            for back in (False, True):
                edge = rim[0] if back else rim[-1]
                root = hub[-1] if back else hub[0]
                mids = centers[back]
                boundary = ([edge[i] for i in arc] + [mids[(sector + 1) % 16]]
                            + [root[i] for i in arc[::-1]] + [mids[sector]])
                hole = wall[-1] if back else wall[0]
                for i in range(16):
                    j = (i + 1) % 16
                    self.face([boundary[i], boundary[j], hole[j], hole[i]],
                              RECESS if back else TEAL, reverse=back)

    def fastener(self, index):
        """Single closed profile from hex head to stud end, including washers and nut."""
        self.side = 1
        a = index * pi / 4
        center = (PITCH_RADIUS * cos(a), PITCH_RADIUS * sin(a))
        phase = .31 + 1.73 * index
        profile = [
            (-25.0, 7.8, STEEL), (-24.0, 9.75, BRIGHT, True),
            (-17.5, 9.75, STEEL, True), (-16.7, 8.1, STEEL),
            (-16.7, 10.1, OXIDE), (-16.3, 10.6, STEEL), (-14.9, 10.6, OXIDE),
            (-14.52, 10.1, STEEL), (-14.52, 4.9, OXIDE),
            (14.52, 4.9, OXIDE), (14.52, 10.1, OXIDE), (14.9, 10.6, STEEL),
            (16.3, 10.6, OXIDE), (16.7, 10.1, STEEL), (16.7, 8.1, OXIDE),
            (17.5, 9.75, BRIGHT, True), (24.3, 9.75, STEEL, True),
            (25.4, 8.1, BRIGHT), (25.4, 5.5, STEEL), (24.9, 5.0, RECESS),
        ]
        for t in (25.55, 26.8, 28.05):
            profile.extend([(t - .45, 4.55, OXIDE), (t, 5.0, STEEL),
                            (t + .28, 5.0, BRIGHT)])
        profile += [(28.95, 4.25, STEEL), (28.95, 1.6, STEEL),
                    (28.55, 1.12, RECESS)]
        rings = [self.ring(row[0], row[1], 18, phase, center, len(row) == 4) for row in profile]
        self.face(rings[0], STEEL, reverse=True)
        self.strip(rings, [row[2] for row in profile[1:]])
        self.face(rings[-1], OXIDE)

    def create(self):
        for side in (-1, 1):
            self.flange(side)
        for i in range(8):
            self.fastener(i)
        data = bpy.data.meshes.new(NAME)
        data.from_pydata((np.asarray(self.positions) * .001).tolist(), [], self.faces, shade_flat=False)
        data.update()
        data.set_sharp_from_angle(angle=.58)
        obj = bpy.data.objects.new(NAME, data)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        coords = data.uv_layers.new(name="UVMap")
        coords.data.foreach_set("uv", np.asarray(self.uvs, dtype=np.float32).ravel())
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION",
                                margin=.0034, rotate_method="CARDINAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        return obj


def sample_atlas(mesh, model):
    """Rasterize object coordinates into the UV set for continuous wear across seams."""
    mesh.calc_loop_triangles()
    coords = np.asarray([item.uv[:] for item in mesh.uv_layers.active.data]) * SIZE - .5
    samples = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    finishes = np.full((SIZE, SIZE), -1, dtype=np.int8)
    positions = np.asarray(model.positions)
    for triangle in mesh.loop_triangles:
        uv = coords[list(triangle.loops)]
        x0, y0 = np.ceil(uv.min(axis=0)).astype(int)
        x1, y1 = np.floor(uv.max(axis=0)).astype(int)
        if x1 < x0 or y1 < y0:
            continue
        first, second = uv[1:] - uv[0]
        det = first[0] * second[1] - first[1] * second[0]
        assert abs(det) > 1e-7
        y, x = np.ogrid[y0:y1+1, x0:x1+1]
        dx, dy = x - uv[0, 0], y - uv[0, 1]
        a = (dx * second[1] - dy * second[0]) / det
        b = (dy * first[0] - dx * first[1]) / det
        mask = (a >= 0) & (b >= 0) & (a + b <= 1)
        p, q, r = positions[list(triangle.vertices)]
        samples[y0:y1+1, x0:x1+1][mask] = p + a[mask, None]*(q-p) + b[mask, None]*(r-p)
        finishes[y0:y1+1, x0:x1+1][mask] = model.finishes[triangle.polygon_index]
    valid = finishes >= 0
    return samples[valid].T, finishes[valid], valid


def grain(x, y, z, size, rng):
    """Smooth trilinear random field at a specified millimetre scale."""
    pos = np.array([x, y, z]) / size
    grid = np.floor(pos).astype(int)
    t = pos - grid
    eased = t*t*(3-2*t)
    samples = rng.uniform(-1, 1, (37, 37, 37))
    field = np.zeros(len(x))
    for corner in np.ndindex(2, 2, 2):
        selector = np.asarray(corner)[:, None]
        weight = np.prod(np.where(selector, eased, 1 - eased), axis=0)
        field += weight * samples[tuple((grid + selector) % 37)]
    return field


def finishes(mesh, model):
    (x, y, z), part, valid = sample_atlas(mesh, model)
    rng = np.random.default_rng(850)
    d = np.abs(y)
    r = np.hypot(x, z)
    angle = np.arctan2(z, x)
    mottling = grain(x, y, z, 8.7, rng)
    detail = grain(x, y, z, 1.45, rng)
    scratches = grain(x, y, z, .53, rng)
    fine = rng.uniform(-1, 1, len(x))
    # Nearest stud and nearest open counterbore in flange coordinates.
    wave = (angle + pi / 8) % (pi / 4) - pi / 8
    stud = np.hypot(r*np.cos(wave) - PITCH_RADIUS, r*np.sin(wave))
    gap = pi / 8 - np.abs(wave)
    hole = np.hypot(r*np.cos(gap) - PITCH_RADIUS, r*np.sin(gap))
    enamel = part == TEAL
    # A short ochre witness stripe runs across the split on opposite rim edges.
    distance = abs(x * sin(1.07) - z * cos(1.07))
    stripe = enamel & (r > 77 + detail) & (distance < 4.8 + detail * .55)
    palette = np.array([[24, 98, 103], [174, 174, 167], [96, 105, 110],
                        [84, 90, 95], [207, 204, 194]], dtype=float)
    base = palette[part]
    rough = np.array([.39, .32, .46, .37, .235])[part]
    metal = np.where(enamel, .025, .92)
    base[stripe] = [245, 156, 40]

    # Enamel abrades around holes, shoulders and raised edges, exposing bare metal.
    edge = np.maximum.reduce([
        np.exp(-abs(r - 83)/1.1),
        np.exp(-abs(hole - 4.7)/.88),
        np.exp(-abs(stud - 10.55)/1.15),
        np.exp(-abs(d - 49.8)/1.1),
        np.exp(-abs(d - 10.7)/.85) * (r > 85),
        np.exp(-abs(d - 1.7)/.85) * (r > 85),
    ])
    damage = .57*edge + .24*mottling + .48*detail + .34*scratches + .22*fine
    chip = enamel & (damage > .68)
    primer = chip & (damage < .78)
    base[chip] = [159, 161, 161]
    base[primer] = [120, 68, 41]
    metal[chip] = .82
    metal[primer] = .23
    rough[chip] = .49
    # Lathe marks on the concentric bare steel end faces and cylindrical collars.
    turned = (r < 36) & (d >= 54)
    grain_axis = np.where(d > 61.8, r, d)
    lathe = turned * np.sin(9.15 * grain_axis + .21*detail)
    variation = 8*mottling + 5*detail + 6*scratches + 4*fine + 12*lathe
    base += variation[:, None]
    rough += .038*mottling + .041*detail + .034*scratches + .025*fine + .054*lathe
    # Contact staining is strongest under the washers, at the root and inside the bore.
    shadow = (1 - .42*np.exp(-abs(stud - 10.4)/1.4)*(d < 15.5))
    shadow *= 1 - .31*np.exp(-abs(r - 43)/4.2)*(d < 22)
    shadow *= 1 - .48*np.clip((59-d) / 28, 0, 1)*(r < 27.6)
    shadow *= 1 - .34*np.exp(-abs(d - 1)/1.25)
    base *= shadow[:, None]

    atlas = np.zeros((SIZE, SIZE, 6), dtype=np.uint8)
    atlas[valid, :3] = np.clip(base, 0, 255).astype(np.uint8)
    atlas[valid, 3] = 255
    atlas[valid, 4] = np.clip(rough * 255, 0, 255).astype(np.uint8)
    atlas[valid, 5] = np.clip(metal * 255, 0, 255).astype(np.uint8)
    # Dilate islands to protect the first few mip levels.
    for _ in range(4):
        before = valid.copy()
        for direction in (-1, 1):
            for axis in (0, 1):
                take = ~valid & np.roll(before, direction, axis=axis)
                atlas[take] = np.roll(atlas, direction, axis=axis)[take]
                valid[take] = True
    return atlas


def encode_png(pixels):
    """Store lossless RGB with horizontal differencing for the packed maps."""
    def block(tag, raw):
        return struct.pack(">I", len(raw)) + tag + raw + struct.pack(">I", zlib.crc32(tag + raw))

    rows = pixels[::-1].copy()
    rows[:, 1:] -= rows[:, :-1]
    info = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    compressed = zlib.compress(b"".join(b"\1" + row.tobytes() for row in rows), 9)
    return b"\x89PNG\r\n\x1a\n" + block(b"IHDR", info) + block(b"IDAT", compressed) + block(b"IEND", b"")


def material(obj, atlas):
    coating = bpy.data.materials.new("Coupling | Sea green enamel and turned steel")
    coating.use_nodes = True
    coating.use_backface_culling = True
    coating.diffuse_color = (.014, .122, .137, 1)
    nodes = coating.node_tree.nodes
    link = coating.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    rgb, props = nodes.new("ShaderNodeTexImage"), nodes.new("ShaderNodeTexImage")
    for i, node in enumerate((rgb, props)):
        label = ("Coupling enamel", "Coupling roughness metallic")[i]
        with TemporaryDirectory() as temp:
            file = Path(temp) / (label + ".png")
            file.write_bytes(encode_png(atlas[..., i*3:i*3+3]))
            image = bpy.data.images.load(str(file))
            image.colorspace_settings.name = "Non-Color" if i else "sRGB"
            image.pack()
            image.filepath_raw = "//" + file.name
            image.packed_files[0].filepath = image.filepath_raw
        node.image = image
        node.location = (-690, 350 - i*360)
    channels = nodes.new("ShaderNodeSeparateColor")
    channels.location = (-355, -10)
    link(rgb.outputs["Color"], shader.inputs["Base Color"])
    link(props.outputs["Color"], channels.inputs["Color"])
    link(channels.outputs["Green"], shader.inputs["Roughness"])
    link(channels.outputs["Blue"], shader.inputs["Metallic"])
    obj.data.materials.append(coating)


CAMERA = Vector((.333, -.486, .218))


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 940
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(RENDER)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs["Color"].default_value = (.48, .60, .78, 1)
    sky.inputs["Strength"].default_value = .47
    bpy.ops.mesh.primitive_plane_add(size=15, location=(0, 0, -.08751))
    slate = bpy.data.materials.new("Slate")
    slate.use_nodes = True
    slate.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.06, .082, .107, 1)
    bpy.context.object.data.materials.append(slate)
    bpy.ops.object.camera_add(location=CAMERA)
    scene.camera = bpy.context.object
    scene.camera.rotation_euler = (-CAMERA).to_track_quat("-Z", "Y").to_euler()
    scene.camera.data.lens = 96
    scene.camera.data.clip_start = .01
    for place, power, width, height, tone in (
        ((-.24, -.24, .32), 3.35, .33, .22, (1, .88, .75)),
        ((.15, .29, .19), 4.6, .34, .09, (.73, .87, 1)),
        ((.34, -.03, .1), 1.15, .10, .30, (.76, .90, 1)),
        ((-.15, -.25, -.04), .42, .12, .08, (1, .91, .78)),
    ):
        bpy.ops.object.light_add(type="AREA", location=place)
        lamp = bpy.context.object
        lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()
        lamp.data.shape = "RECTANGLE"
        lamp.data.size = width
        lamp.data.size_y = height
        lamp.data.energy = power
        lamp.data.color = tone
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    for path in (LIBRARY, EXPORT):
        path.parent.mkdir(exist_ok=True)
    model = Coupling()
    obj = model.create()
    material(obj, finishes(obj.data, model))
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    obj["asset_id"] = SLUG
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.clip_start = .001
                space.shading.color_type = "TEXTURE"
                space.region_3d.view_distance = .32
                space.region_3d.view_rotation = (-CAMERA).to_track_quat("-Z", "Y")
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(EXPORT), use_selection=True,
                              export_extras=True, export_yup=True)
    entry = {
        "id": SLUG, "kind": "mesh", "label": NAME, "description": DESCRIPTION,
        "tags": TAGS, "blender": {"path": LIBRARY.relative_to(PACK.parents[1]).as_posix(),
                                  "object": NAME},
        "glb": EXPORT.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(d, 4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "shaft-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(LIBRARY))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(RENDER))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)


if __name__ == "__main__":
    main()
