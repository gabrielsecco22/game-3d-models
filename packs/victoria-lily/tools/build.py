"""Build a floating Victoria amazonica leaf with Blender 4.5 LTS."""
import json
from math import cos, exp, sin, tau
from pathlib import Path
import struct
import tempfile
import zlib

import bpy
from mathutils import Vector
import numpy as np

PACK = Path(__file__).resolve().parents[1]
SLUG = "victoria-lily"
LABEL = "Amazon Water Lily Leaf"
DESCRIPTION = ("A floating Victoria amazonica leaf with a fluted red rim, "
               "two drainage notches and branching ribs on the underside. "
               "Place the origin on the water surface.")
TAGS = ["amazon", "brazil", "freshwater", "aquatic vegetation", "vitória-régia",
        "Victoria amazonica"]
STEM_COUNT = 14
STEPS = STEM_COUNT * 16
SIZE = 1024  # pixels per side of the leaf
UV_RADIUS = .435
LIP = 1.11
VIEW = Vector((2.2, -3.6, 3.1))


def ease(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def veins(r, a):
    """Distances to three generations of forks in flat leaf coordinates.

    Share this field between the folded mesh and its unrolled UV texture.
    Each new fork sprouts from an older vein and curves into the space
    between its two neighbours. Different sectors bifurcate at different radii.
    """
    spoke = a * (STEM_COUNT / tau)
    sector = np.floor(spoke)
    phase = spoke - sector
    scale = r * (tau / STEM_COUNT)
    first = np.minimum(phase, 1 - phase)
    fork = ease((r - .17 - .061 * np.cos(8 * sector)) / .245)
    side = .5 * fork
    second = abs(phase - side)
    tip = ease((r - .46 - .072 * np.sin(7 * sector)) / .24)
    third = np.minimum(abs(phase - .25 * tip), abs(phase - side - .25 * tip))
    return first * scale, second * scale, third * scale, fork, tip


def sample_noise(x, y, cells, rng):
    """Smooth, seeded value noise on a square grid."""
    grid = rng.uniform(-1, 1, (cells + 2, cells + 2)).astype(np.float32)
    u, v = x * cells, y * cells
    i, j = u.astype(np.int32), v.astype(np.int32)
    du, dv = ease(u - i), ease(v - j)
    lo = grid[j, i] * (1 - du) + grid[j, i + 1] * du
    hi = grid[j + 1, i] * (1 - du) + grid[j + 1, i + 1] * du
    return lo * (1 - dv) + hi * dv


def reticulum(x, y, cells, rng):
    """Gap between the closest two jittered seeds for the finest vein walls."""
    grid = rng.uniform(.08, .92, (cells + 4, cells + 4, 2)).astype(np.float32)
    u, v = x * cells, y * cells
    i, j = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
    closest = np.full_like(x, 10)
    next_best = closest
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            seed = grid[j + dv + 2, i + du + 2]
            d = (u - i - du - seed[..., 0]) ** 2 + (v - j - dv - seed[..., 1]) ** 2
            next_best = np.minimum(next_best, np.maximum(d, closest))
            closest = np.minimum(d, closest)
    return (np.sqrt(next_best) - np.sqrt(closest)).astype(np.float32)


def mix(rgb, target, weight):
    return rgb + (np.array(target, dtype=np.float32) - rgb) * weight[..., None]


def textures():
    """Bake two circular islands into a single base colour and normal atlas."""
    rng = np.random.default_rng(1882)
    xy = (np.arange(SIZE, dtype=np.float32) + .5) / SIZE
    x, y = np.meshgrid(xy, xy)
    u, v = (x - .5) / UV_RADIUS, (y - .5) / UV_RADIUS
    r, a = np.hypot(u, v), np.arctan2(v, u)
    macro, mid, fine, stipple, grit = [
        sample_noise(x, y, n, rng) for n in (6, 21, 67, 183, 438)
    ]
    d1, d2, d3, fork, tip = veins(r, a + (.0014 * fine + .0025 * mid))
    w = .0043 + .006 * (1 - ease(r / LIP))
    ribs = np.maximum.reduce([
        np.exp(-(d1 / w) ** 2),
        np.exp(-(d2 / (.75 * w)) ** 2) * fork,
        np.exp(-(d3 / (.61 * w)) ** 2) * tip,
    ])
    # Cross-veins undulate and meet the heavier ribs at staggered intervals.
    distance = r * (13.8 + 3.7 * r) + mid * .65 + fine * .15
    interval = np.abs(distance - np.round(distance)) * .052
    cross = np.exp(-(interval / .00235) ** 2)
    cross *= ease((r - .05) / .11) * (.7 + .3 * mid) * (1 - .6 * ease((r - .93) / .17))
    mesh = reticulum(x + .0017 * stipple, y + .0017 * fine, 94, rng)
    net = np.exp(-(mesh / .19) ** 2)
    hub = np.exp(-(r / .041) ** 2)
    rim = ease((r - .932 + fine * .004) / .16)
    edge = ease((r - 1.084 + .006 * stipple) / .024)
    bronze = ease((r - 1.035 + .011 * mid + .008 * stipple) / .069)
    # Weathering in patches, with a lighter halo around individual flecks.
    blemish = .38 * mid + .30 * fine + .43 * stipple + .27 * grit + .09 * rim
    halos = ease((blemish - .495) / .21)
    freckles = ease((blemish - .67) / .16)
    flecks = ease((grit - .55 + .15 * mid) / .35)
    bloom = .52 + .26 * macro + .19 * mid + .105 * fine - .24 * r
    daylight = 4.5 * stipple + 3 * grit + 3 * fine
    maps = []
    for lower in (False, True):
        if lower:
            rgb = mix((102, 42, 46), (164, 93, 58), bloom)
            rgb = mix(rgb, (103, 36, 48), rim * .68)
            rgb = mix(rgb, (215, 146, 78), .32 * net + .54 * cross)
            rgb = mix(rgb, (206, 112, 59), .8 * ribs)
            rgb = mix(rgb, (127, 45, 37), hub)
            height = 1.2 * ribs + .7 * cross + .19 * net
        else:
            rgb = mix((27, 84, 44), (124, 160, 48), bloom)
            rgb = mix(rgb, (142, 164, 45), .63 * rim)
            rgb = mix(rgb, (184, 192, 86), .084 * net + .34 * cross)
            rgb = mix(rgb, (172, 191, 75), ribs * (.63 - .25 * r))
            rgb = mix(rgb, (163, 182, 60), hub * .9)
            rgb = mix(rgb, (101, 55, 33), np.exp(-(r / .009) ** 2))
            rgb = mix(rgb, (157, 58, 35), bronze * .88)
            height = -.78 * ribs - .40 * cross - .135 * net
        rgb = mix(rgb + daylight[..., None], (214, 176, 59), .55 * halos + .30 * flecks)
        rgb = mix(rgb, (98, 45, 25), freckles)
        rgb = mix(rgb, (215, 138, 56), edge * .86)
        # Tangent-space relief in texel units. Reflect the lower island so its
        # front face is counter-clockwise in UV space as on the actual mesh.
        height += .15 * fine + .08 * stipple - .09 * freckles
        if lower:
            height = height[:, ::-1]
            rgb = rgb[:, ::-1]
        dy, dx = np.gradient(height)
        n = np.stack((-dx, -dy, np.ones_like(dx)), -1)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        normal = np.clip(np.rint(127.5 + 127.5 * n), 0, 255).astype(np.uint8)
        pigment = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        # Keep the full resolution of the fine veins. Quantize slowly changing
        # colour and normal channels before losslessly compressing the maps.
        normal = (normal // 4) * 4 + 2
        pigment = (pigment // 4) * 4 + 2
        valid = r < LIP + .019
        pigment[~valid] = [128, 108, 48]
        normal[~valid] = [128, 128, 255]
        maps.append((pigment, normal))
    return [np.concatenate(halves, axis=1) for halves in zip(*maps)]


def png(rgb):
    """Encode RGB8 directly to keep the packed maps identical on export."""
    def chunk(kind, data):
        crc = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    h, w = rgb.shape[:2]
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    # PNG Sub filter reduces the space taken by gradual pigment transitions.
    rows = rgb[::-1].copy()
    rows[:, 1:] -= rows[:, :-1]
    pixels = b"".join(b"\x01" + row.tobytes() for row in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(pixels, 7)) + chunk(b"IEND", b""))


def wax():
    material = bpy.data.materials.new("Victoria • waxy blade")
    material.use_nodes = True
    material.use_backface_culling = True
    material.diffuse_color = (.069, .202, .035, 1)
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = .365
    with tempfile.TemporaryDirectory() as temp:
        maps = []
        for name, rgb, space, y in zip(("Pigment", "Relief"), textures(),
                                       ("sRGB", "Non-Color"), (350, -20)):
            path = Path(temp) / f"Victoria_{name}.png"
            path.write_bytes(png(rgb))
            node = nodes.new("ShaderNodeTexImage")
            node.location = (-690, y)
            node.image = bpy.data.images.load(str(path))
            node.image.colorspace_settings.name = space
            node.image.pack()
            node.image.filepath_raw = node.image.packed_files[0].filepath = f"//{path.name}"
            maps.append(node)
        normal = nodes.new("ShaderNodeNormalMap")
        normal.location = (-350, -20)
        link(maps[0].outputs["Color"], bsdf.inputs["Base Color"])
        link(maps[1].outputs["Color"], normal.inputs["Color"])
        link(normal.outputs["Normal"], bsdf.inputs["Normal"])
    return material


def surface(r, a, lower, rib):
    """Roll the leaf at its perimeter and taper the rim into two spillways."""
    # Keep a fixed azimuth above the bend so the steep drainage cuts
    # cannot fold back over their neighbours when their height diminishes.
    f = min(.944, r)
    angle = a + (.012 * sin(4 * a + 7 * f) + .009 * sin(7 * a - 3 * f)
                 + .003 * sin(14 * a + 9 * f)) * f
    shape = (1 + .017 * sin(3 * a + .2) + .009 * cos(7 * a)
             + .004 * sin(12 * a + 1) + .002 * cos(23 * a))
    notch = exp(-(sin(a + tau * 23 / STEPS) / .044) ** 2)
    wave = (.012 * sin(5 * a) + .006 * sin(13 * a + .5)
            + .003 * cos(34 * a) + .0018 * sin(69 * a))
    ripple = (.005 * sin(21 * a + .5) + .0042 * sin(39 * a)
              + .0019 * cos(65 * a - 1)) * min(1, r ** 7)
    # The outermost ring, shared across the two faces, rounds off the cuticle.
    s = max(0, r - .944)
    bend = min(s / .039, tau / 4)
    rise = max(0, s - .039 * tau / 4)
    wall = rise / (LIP - .944 - .039 * tau / 4)
    slope = (1 + 7 * wave) * (1 - .89 * notch)
    radius = min(.944, r) + .039 * sin(bend) + rise * (.045 + .083 * sin(9 * a)) * (1 - notch)
    radius += ripple * (1 + wall * (1 - notch)) - notch * .011 * f ** 7
    z = .039 * (1 - cos(bend)) + rise
    z *= slope
    z += .0016 * r * sin(6 * a + 6 * r) + .0019 * r * cos(3 * a - 3 * r)
    z += .0024 * sin(27 * a + 16 * r) * r ** 2 * (1 - .9 * wall)
    z -= .0047 * exp(-(r / .067) ** 2)
    thickness = .0032 * min(1, (LIP - r) / .005) ** .5
    if lower:
        thickness = -thickness - (.023 * (1 - r / LIP) + .0014) * rib * min(1, (LIP - r) / .012)
    else:
        thickness -= .0026 * rib * min(1, (LIP - r) / .02)
    z += thickness * cos(bend)
    radius = radius * shape - thickness * sin(bend)
    return (radius * cos(angle) + .033 * f, .979 * radius * sin(angle) - .021 * f, z)


def build_leaf():
    # Two concentric shells meet at a common lip, making one closed surface.
    points, faces, coords = [], [], []
    angles = np.arange(STEPS) * (tau / STEPS)
    radii = [.019, .044, .076, .118, *np.linspace(.17, .888, 15),
             .922, .944, .961, .978, .994, 1.009, 1.048, 1.084, 1.104, 1.108, LIP]
    lip = []
    for lower in (False, True):
        center = len(points)
        points.append(surface(0, 0, lower, 1))
        disk = (.75 if lower else .25, .5)
        old, old_uv = [center] * STEPS, [disk] * STEPS
        for r in radii:
            d1, d2, d3, fork, tip = veins(r, angles)
            width = .009 + .005 * r
            ribs = np.maximum.reduce([
                np.exp(-(d1 / width) ** 2),
                .77 * fork * np.exp(-(d2 / width) ** 2),
                .55 * tip * np.exp(-(d3 / width) ** 2),
            ])
            ring, uv = [], []
            for i, angle in enumerate(angles):
                if lower and r == LIP:
                    ring.append(lip[i])
                else:
                    ring.append(len(points))
                    points.append(surface(r, angle, lower, ribs[i]))
                sign = -1 if lower else 1
                uv.append((disk[0] + .5 * sign * UV_RADIUS * r * cos(angle),
                           disk[1] + UV_RADIUS * r * sin(angle)))
            for i in range(STEPS):
                j = (i + 1) % STEPS
                face = [old[i], ring[i], ring[j]]
                tex = [old_uv[i], uv[i], uv[j]]
                if old[i] != old[j]:
                    face.append(old[j])
                    tex.append(old_uv[j])
                faces.append(face[::-1] if lower else face)
                coords.extend(tex[::-1] if lower else tex)
            old, old_uv = ring, uv
        lip = ring
    points = np.asarray(points)
    pivot = (points.max(axis=0) + points.min(axis=0)) * .5
    # Keep the blade just above the water and let the deeper ribs sit below it.
    pivot[2] = -.0055
    mesh = bpy.data.meshes.new(LABEL)
    mesh.from_pydata((points - pivot).tolist(), [], faces, shade_flat=False)
    mesh.update()
    uv_layer = mesh.uv_layers.new()
    uv_layer.data.foreach_set("uv", np.asarray(coords, dtype=np.float32).ravel())
    mesh.materials.append(wax())
    obj = bpy.data.objects.new(LABEL, mesh)
    bpy.context.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()
    obj["asset_id"] = SLUG
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    return obj


def studio(scene, leaf):
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 18
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 2
    scene.render.resolution_x, scene.render.resolution_y = 1080, 850
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.filepath = str(PACK / "preview.png")
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs["Color"].default_value = (.48, .66, .78, 1)
    sky.inputs["Strength"].default_value = .38
    floor_z = min(vertex.co.z for vertex in leaf.data.vertices) - .001
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, floor_z))
    floor = bpy.data.materials.new("Lagoon")
    floor.use_nodes = True
    shader = floor.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.021, .054, .067, 1)
    shader.inputs["Roughness"].default_value = .38
    bpy.context.object.data.materials.append(floor)

    def aim(obj):
        obj.rotation_euler = (Vector((0, 0, .09 + floor_z)) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=VIEW)
    camera = bpy.context.object
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 2.34
    aim(camera)
    scene.camera = camera
    for pos, power, size, tint in (
            ((-2.5, -1.6, 3.2), 285, 1.95, (1, .87, .68)),
            ((1.8, 1.7, 2.25), 195, 1.6, (.70, .89, 1)),
            ((1.4, -2.2, 1.05), 85, 2.3, (1, .75, .61))):
        bpy.ops.object.light_add(type='AREA', location=pos)
        lamp = bpy.context.object
        lamp.data.shape = "DISK"
        lamp.data.size = size
        lamp.data.energy = power
        lamp.data.color = tint
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    obj = build_leaf()
    blend = PACK / "library" / f"{SLUG}.blend"
    glb = PACK / "exports" / f"{SLUG}.glb"
    for path in (blend, glb):
        path.parent.mkdir(exist_ok=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": SLUG, "kind": "mesh", "label": LABEL,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": blend.relative_to(PACK.parents[1]).as_posix(), "object": LABEL},
        "glb": glb.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(x, 4) for x in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "waterline-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    bpy.ops.export_scene.gltf(filepath=str(glb), use_selection=True, export_yup=True,
                              export_extras=True, export_tangents=True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                space.region_3d.view_distance = 2.8
                space.region_3d.view_rotation = (-VIEW).to_track_quat("-Z", "Y")
                space.region_3d.view_location.z = .06
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    studio(scene, obj)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PACK / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)


if __name__ == "__main__":
    main()
