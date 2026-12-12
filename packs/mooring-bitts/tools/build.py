"""Build, texture and render one original mooring fitting with Blender 4.5 LTS."""
import json
import math
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import bpy
from mathutils import Vector
import numpy as np

PACK = Path(__file__).resolve().parents[1]
REPO = PACK.parents[1]
SLUG = "mooring-bitts"
NAME = "Double Mooring Bitts"
BLEND = PACK / "library" / f"{SLUG}.blend"
GLB = PACK / "exports" / f"{SLUG}.glb"
PREVIEW = PACK / "preview.png"
SIZE = 2048


class Fitting:
    """Append ring profiles to a single mesh. Distances in the profiles are millimeters."""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.uv = []
        self.wear = []
        self.surfaces = []
        self.smooth = []

    def face(self, indices, uv, surface, smooth=False):
        self.faces.append(indices)
        self.uv.extend(uv)
        self.surfaces.append(surface)
        self.smooth.append(smooth)

    def profile(self, xy, levels, surface, sides, straight=(0, 0), phase=0):
        """Loft rounded rectangles, circular flanges, or hex heads. Unwrap each as a strip and two caps."""
        rings = []
        lengths = [0]
        for radius, height, exposure in levels:
            ring = []
            for i in range(sides):
                if any(straight):
                    quadrant, step = divmod(i, sides // 4)
                    angle = (quadrant + step / (sides // 4 - 1)) * math.pi / 2
                    cx = straight[0] * (1 if quadrant in (0, 3) else -1)
                    cy = straight[1] * (1 if quadrant in (0, 1) else -1)
                else:
                    angle = phase + math.tau * i / sides
                    cx = cy = 0
                x = xy[0] + cx + radius * math.cos(angle)
                y = xy[1] + cy + radius * math.sin(angle)
                ring.append(len(self.vertices))
                self.vertices.append((x / 1000, y / 1000, height / 1000))
                self.wear.append(exposure)
            rings.append(ring)
        middle = rings[len(rings) // 2]
        for i, current in enumerate(middle):
            following = middle[(i + 1) % sides]
            lengths.append(lengths[-1] + math.dist(self.vertices[current], self.vertices[following]))

        # Keep UVs proportional to the profile's real circumference and arc length.
        v = 0
        for bottom, top in zip(rings, rings[1:]):
            v_next = v + math.dist(self.vertices[bottom[0]], self.vertices[top[0]])
            for i in range(sides):
                j = (i + 1) % sides
                self.face(
                    [bottom[i], bottom[j], top[j], top[i]],
                    [(lengths[i], v), (lengths[i+1], v), (lengths[i+1], v_next), (lengths[i], v_next)],
                    surface, smooth=sides > 6,
                )
            v = v_next
        for ring, sign in ((rings[0][::-1], -1), (rings[-1], 1)):
            cap_uv = [(self.vertices[i][0], self.vertices[i][1] * sign) for i in ring]
            self.face(ring, cap_uv, surface)

    def build(self):
        # The outer skirt meets the deck at z=0. A raised saddle joins both cast feet.
        self.profile((0, 0), [
            (56, 0, .25), (59, 2, .47), (60, 5, .58), (60, 9, .45),
            (58, 11, .05), (58, 14, .10), (60, 16, .30), (60, 57, .08),
            (59, 62, .38), (56, 65, .82), (51, 66, .28), (44, 66, .02),
        ], "skirt", 24, straight=(520, 190))
        self.profile((0, 0), [
            (134, 65, .02), (132, 68, .04), (128, 71, .18), (125, 80, .18),
            (122, 84, .65), (118, 86, .35), (110, 86, .08),
        ], "saddle", 32, straight=(345, 18))
        for x in (-299, 299):
            self.profile((x, 0), [
                (144, 85, .0), (143, 89, .1), (140, 91, .19), (133, 93, .08),
                (127, 98, .14), (121, 106, .14), (117, 118, .06), (115, 137, .10),
                (115, 171, .16), (115, 342, .10), (115, 399, .08), (116, 420, .08),
                (119, 433, .15), (127, 443, .25), (138, 449, .38), (154, 452, .31),
                (161, 456, .73), (164, 461, .82), (165, 468, .24), (165, 490, .28),
                (164, 497, .67), (159, 504, .95), (152, 508, .72), (140, 510, .09),
                (111, 510, .04), (108, 508, .15), (105, 507, .04), (101, 508, .1),
                (98, 510, .12), (90, 510, .08),
            ], "post", 48, phase=math.pi / 2)

        for y in (-194, 194):
            for x in (-492, -246, 0, 246, 492):
                # A small angular offset prevents a row of identically aligned bolt heads.
                angle = (x + 2 * y) * .017
                self.profile((x, y), [
                    (33, 65.8, .03), (35, 67, .38), (35, 72, .2), (33, 74, .57),
                ], "washer", 16)
                self.profile((x, y), [
                    (24, 73.7, .08), (27, 76, .36), (27, 91, .24), (23, 95, .75),
                    (19, 95, .1),
                ], "bolt", 6, phase=angle)

        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(self.vertices, [], self.faces)
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mesh.polygons.foreach_set("use_smooth", np.asarray(self.smooth, dtype=bool))
        uv = mesh.uv_layers.new(name="UV0")
        uv.data.foreach_set("uv", np.asarray(self.uv, dtype=np.float32).ravel())
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION", margin=.003,
                                rotate=True, rotate_method="CARDINAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        return obj


def surface_maps(mesh, fitting):
    """Interpolate world positions and edge exposure onto the packed UV atlas."""
    mesh.calc_loop_triangles()
    uv = np.array([loop.uv for loop in mesh.uv_layers.active.data]) * SIZE - .5
    attributes = np.column_stack((fitting.vertices, fitting.wear))
    pixels = np.zeros((SIZE, SIZE, 4), dtype=np.float32)
    parts = np.full((SIZE, SIZE), "", dtype="U6")
    for face in mesh.loop_triangles:
        a, b, c = uv[list(face.loops)]
        minimum, maximum = np.ceil(np.minimum.reduce([a, b, c])), np.floor(np.maximum.reduce([a, b, c]))
        x0, y0 = minimum.astype(int)
        x1, y1 = maximum.astype(int)
        if x0 > x1 or y0 > y1:
            continue
        dx, dy = b - a
        ex, ey = c - a
        determinant = dx * ey - dy * ex
        if abs(determinant) < 1e-8:
            continue
        yy, xx = np.ogrid[y0:y1+1, x0:x1+1]
        u = ((xx - a[0]) * ey - (yy - a[1]) * ex) / determinant
        v = (dx * (yy - a[1]) - dy * (xx - a[0])) / determinant
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        va, vb, vc = attributes[list(face.vertices)]
        pixels[y0:y1+1, x0:x1+1][inside] = va + u[inside, None] * (vb - va) + v[inside, None] * (vc - va)
        parts[y0:y1+1, x0:x1+1][inside] = fitting.surfaces[face.polygon_index]
    return pixels, parts


def noise(coords, rng):
    """Smooth value noise in object space keeps chipped paint continuous across UV seams."""
    floor = np.floor(coords).astype(np.int32)
    fraction = coords - floor
    t = fraction * fraction * (3 - 2 * fraction)
    table = rng.random((61, 61, 61), dtype=np.float32) - .5
    values = np.zeros(len(coords), dtype=np.float32)
    for index in np.ndindex(2, 2, 2):
        x, y, z = index
        weight = np.prod(np.where([x, y, z], t, 1 - t), axis=1)
        subscripts = (floor + np.array(index, dtype=np.int32)) % 61
        values += weight * table[tuple(subscripts.T)]
    return values


def paint(mesh, fitting):
    pixels, parts = surface_maps(mesh, fitting)
    valid = parts != ""
    coords = pixels[valid][:, :3]
    x, y, z = coords.T
    wear = pixels[valid][:, 3]
    part = parts[valid]
    rng = np.random.default_rng(73)
    mottling = noise(coords * 13, rng)
    streaks = noise(coords * [165, 165, 11], rng)
    chips = noise(coords * 87, rng)
    fine = noise(coords * 318, rng)
    grain = rng.random(len(z), dtype=np.float32) - .5
    radial = np.hypot(abs(x) - .299, y)
    paint_line = .463 + .002 * chips + .0005 * fine
    yellow = (part == "post") & (z >= paint_line)
    groove = (part == "post") & (z > .506) & (abs(radial - .105) < .003)
    skirt = (part == "skirt") & (z < .015)
    hardware = (part == "bolt") | (part == "washer")
    # Smoother, exposed steel shows through where lines would rub around the posts.
    rub = np.exp(-((z - .202 + .024 * np.sin(42 * z + 22 * x)) / .060)**2) * (part == "post")
    wear_field = wear * (.89 + .95 * mottling) + .24 * mottling + .35 * chips + .33 * fine + .12 * grain + .41 * rub
    worn = (wear_field > .55) & ~hardware
    rust = ((worn & (wear_field < .65)) | (chips + streaks + grain * .25 > .68)) & ~hardware
    variation = 12 * mottling + 7 * streaks + 8 * chips + 12 * fine + 7 * grain
    rgb = np.broadcast_to([26, 66, 79], (len(z), 3)).astype(float)
    rgb[yellow] = [235, 157, 40]
    rgb[skirt | groove] *= .58
    rgb[part == "bolt"] = [158, 164, 165]
    rgb[part == "washer"] = [89, 97, 101]
    rgb[worn] = [136, 140, 141]
    rgb[rust] = [117, 59, 32]
    rgb += variation[:, None] * np.where(worn | hardware, 2, 1)[:, None]
    rough = .45 + .12 * mottling + .12 * fine + .05 * grain - .07 * rub
    rough[hardware] -= .09
    rough[rust] += .29
    metal = np.where((worn | hardware) & ~rust, .92, .015)
    maps = np.zeros((SIZE, SIZE, 6), dtype=np.uint8)
    maps[valid, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    maps[valid, 3] = 255
    maps[valid, 4] = (np.clip(rough, 0, 1) * 255).astype(np.uint8)
    maps[valid, 5] = (metal * 255).astype(np.uint8)
    # Pad the UV islands for filtering and mipmaps.
    for _ in range(5):
        original = valid.copy()
        for offset in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            new_pixels = np.roll(original, offset, axis=(0, 1)) & ~valid
            maps[new_pixels] = np.roll(maps, offset, axis=(0, 1))[new_pixels]
            valid |= new_pixels
    return maps


def png(data):
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in data[::-1])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def add_material(obj, maps):
    material = bpy.data.materials.new("Harbor blue • worn enamel")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    shader = nodes["Principled BSDF"]
    with TemporaryDirectory() as tmp:
        textures = []
        for index, (name, space) in enumerate((("Bitts paint", "sRGB"), ("Bitts roughness and metal", "Non-Color"))):
            path = Path(tmp) / f"{name}.png"
            path.write_bytes(png(maps[:, :, 3*index:3*index+3]))
            tex = nodes.new("ShaderNodeTexImage")
            tex.location = (-670, 340 - 340 * index)
            tex.image = bpy.data.images.load(str(path))
            tex.image.colorspace_settings.name = space
            tex.image.pack()
            tex.image.filepath_raw = f"//{path.name}"
            tex.image.packed_files[0].filepath = f"//{path.name}"
            textures.append(tex)
        link(textures[0].outputs["Color"], shader.inputs["Base Color"])
        separate = nodes.new("ShaderNodeSeparateColor")
        separate.location = (-345, 0)
        link(textures[1].outputs["Color"], separate.inputs["Color"])
        link(separate.outputs["Green"], shader.inputs["Roughness"])
        link(separate.outputs["Blue"], shader.inputs["Metallic"])
    obj.data.materials.append(material)


def render():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 880
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(PREVIEW)
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (.43, .54, .69, 1)
    background.inputs["Strength"].default_value = .34
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -.0001))
    ground = bpy.data.materials.new("Studio backdrop")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.068, .105, .132, 1)
    bpy.context.object.data.materials.append(ground)

    def aim(obj):
        obj.rotation_euler = (Vector((0, 0, .181)) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(1.12, -2.25, 1.34))
    scene.camera = bpy.context.object
    aim(scene.camera)
    scene.camera.data.lens = 68
    for location, energy, size, color in [
        ((-1.25, -1.4, 2.0), 105, 1.4, (1, .86, .69)),
        ((1.0, 1.5, 1.75), 145, 1.1, (.66, .84, 1)),
        ((1.65, -1.2, .8), 35, .85, (.80, .94, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=location)
        lamp = bpy.context.object
        lamp.data.energy = energy
        lamp.data.size = size
        lamp.data.color = color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    fitting = Fitting()
    obj = fitting.build()
    add_material(obj, paint(obj.data, fitting))
    obj.asset_mark()
    obj["asset_id"] = SLUG
    description = "Twin deck bitts with flared safety-yellow caps, worn marine enamel and ten mounting bolts."
    obj.asset_data.description = description
    tags = ["marine", "mooring", "deck hardware", "industrial"]
    for tag in tags:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                space.region_3d.view_distance = 1.8
                space.region_3d.view_location.z = .225
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True)
    entry = {
        "id": SLUG, "kind": "mesh", "label": NAME,
        "description": description, "tags": tags,
        "blender": {"path": BLEND.relative_to(REPO).as_posix(), "object": NAME},
        "glb": GLB.relative_to(REPO).as_posix(),
        "dimensions_m_xyz_blender": [round(axis, 4) for axis in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    render()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
