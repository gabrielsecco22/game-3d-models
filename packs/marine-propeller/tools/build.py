"""Build the marine propeller asset and its studio preview with Blender 4.5.

Run from any directory with Blender in background mode and --python tools/build.py.
The asset is in metres. Its shaft and rotation pivot lie on local +Y.
"""

import json
import math
from collections import defaultdict, deque
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt


ROOT = Path(__file__).resolve().parents[1]
ASSET = "marine-propeller"
OBJECT_NAME = "Three-Blade Bronze Marine Propeller"
DESCRIPTION = (
    "Three swept bronze blades on a machined hub with a 44.2 mm bore. "
    "The 0.55 m diameter propeller spins about local +Y in Blender and -Z in glTF."
)
TAGS = ["marine", "propeller", "boat", "bronze", "three-blade", "propulsion"]
SECTOR = math.tau / 3
PHASE = math.radians(73)
TIP_RADIUS = 0.275
HUB_HALF = 0.058
SECTOR_STEPS = 36
HUB_HEIGHT_STEPS = 16
FOIL_STEPS = 24

# Radius, chord, pitch per turn, skew angle (degrees), rake, thickness and camber.
# Pitch is converted to a local helix angle on each cylindrical blade section.
SECTIONS = (
    (0.061, 0.105, 0.485, -5, -0.002, 0.0240, 0.025),
    (0.070, 0.099, 0.483, -5, -0.002, 0.0175, 0.030),
    (0.090, 0.110, 0.480, -4, -0.001, 0.0133, 0.040),
    (0.120, 0.140, 0.474, -2,  0.001, 0.0100, 0.044),
    (0.160, 0.163, 0.466,  1,  0.006, 0.0078, 0.043),
    (0.190, 0.171, 0.458,  5,  0.012, 0.0061, 0.040),
    (0.220, 0.160, 0.447, 10,  0.020, 0.0045, 0.035),
    (0.243, 0.134, 0.434, 14,  0.028, 0.0035, 0.029),
    (0.260, 0.097, 0.421, 16,  0.034, 0.0027, 0.021),
    (TIP_RADIUS, 0.000, 0.406, 17, 0.039, 0.0000, 0.000),
)


def interpolate(radius, column):
    """Cubic Hermite interpolation with shared station derivatives."""
    def slope(index):
        low = max(0, index - 1)
        high = min(len(SECTIONS) - 1, index + 1)
        return (SECTIONS[high][column] - SECTIONS[low][column]) / (
            SECTIONS[high][0] - SECTIONS[low][0]
        )

    for index, (left, right) in enumerate(zip(SECTIONS, SECTIONS[1:])):
        if radius <= right[0]:
            width = right[0] - left[0]
            t = (radius - left[0]) / width
            return (
                (2 * t**3 - 3 * t**2 + 1) * left[column]
                + (t**3 - 2 * t**2 + t) * width * slope(index)
                + (-2 * t**3 + 3 * t**2) * right[column]
                + (t**3 - t**2) * width * slope(index + 1)
            )
    return SECTIONS[-1][column]


def foil_section(radius, chord_fraction, side):
    chord, pitch, skew, rake, thickness, camber = (
        interpolate(radius, index) for index in range(1, 7)
    )
    # A circular closure in planform rounds the end of the blade.
    if radius > 0.190:
        t = (radius - 0.190) / (TIP_RADIUS - 0.190)
        chord = 0.171 * math.sqrt(max(0, 1 - t * t))
    s = chord_fraction
    beta = math.atan(pitch / (math.tau * radius))
    along = (s - 0.46) * chord
    camber_peak = 0.42
    if s <= camber_peak:
        arch = s * (2 * camber_peak - s) / camber_peak**2
    else:
        arch = (1 - 2 * camber_peak + 2 * camber_peak * s - s * s) / (1 - camber_peak)**2
    distribution = (
        0.2969 * math.sqrt(s) - 0.1260 * s - 0.3516 * s**2
        + 0.2843 * s**3 - 0.1036 * s**4
    )
    normal = chord * camber * arch + side * 5 * thickness * distribution
    tangential = along * math.cos(beta) - normal * math.sin(beta)
    y = rake + along * math.sin(beta) + normal * math.cos(beta)
    angle = math.radians(skew) + tangential / radius
    flat_chord = radius * math.radians(skew) + along * math.cos(beta)
    return angle, y, flat_chord


def hub_radius(y):
    return 0.0596 - 0.057 * y + 0.0014 * (1 - (y / HUB_HALF)**2)


def cylindrical(radius, angle, y):
    return (radius * math.cos(angle), y, radius * math.sin(angle))


def linear_srgb(byte):
    sample = byte / 255
    return sample / 12.92 if sample <= 0.04045 else ((sample + 0.055) / 1.055)**2.4


def tint(rgb, scale=1.0):
    return tuple(linear_srgb(channel) * scale for channel in rgb) + (1.0,)


def bronze(vertex, blend=1.0):
    x, y, z = vertex
    variation = 0.035 * math.sin(49 * x + 85 * y) * math.cos(68 * z - 38 * y)
    variation += 0.023 * math.cos(175 * x - 133 * z + 32 * y)
    return tint((184, 128, 75), blend + variation)


class Surface:
    """Indexed surface with per-corner texture coordinates and vertex colors."""

    def __init__(self):
        self.vertices = []
        self.colors = []
        self.faces = []
        self.texcoords = []
        self.turning_bands = []

    def vertex(self, co, color=None):
        self.vertices.append(co)
        self.colors.append(bronze(co) if color is None else color)
        return len(self.vertices) - 1

    def face(self, indices, texcoords):
        self.faces.append(tuple(indices))
        self.texcoords.append(tuple(texcoords))

    def orient_and_check(self):
        edges = defaultdict(list)
        for index, face in enumerate(self.faces):
            for a, b in zip(face, face[1:] + face[:1]):
                edges[tuple(sorted((a, b)))].append((index, a < b))
        assert all(len(neighbors) == 2 for neighbors in edges.values()), "Open or non-manifold edge"
        adjacent = defaultdict(list)
        for (first, first_direction), (second, second_direction) in edges.values():
            same = first_direction == second_direction
            adjacent[first].append((second, same))
            adjacent[second].append((first, same))

        reversed_faces = {0: False}
        pending = deque([0])
        while pending:
            current = pending.popleft()
            for neighbor, same in adjacent[current]:
                flip = reversed_faces[current] ^ same
                if neighbor in reversed_faces:
                    assert reversed_faces[neighbor] == flip, "Inconsistent face orientation"
                else:
                    reversed_faces[neighbor] = flip
                    pending.append(neighbor)
        assert len(reversed_faces) == len(self.faces), "Disconnected surface"

        vectors = [Vector(vertex) for vertex in self.vertices]
        volume = 0.0
        for face, flip in zip(self.faces, map(reversed_faces.get, range(len(self.faces)))):
            a = vectors[face[0]]
            for b, c in zip(face[1:], face[2:]):
                volume += (-1 if flip else 1) * a.dot(vectors[b].cross(vectors[c]))
        assert abs(volume) > 1e-7
        for index, flip in reversed_faces.items():
            if flip ^ (volume < 0):
                self.faces[index] = self.faces[index][::-1]
                self.texcoords[index] = self.texcoords[index][::-1]
        for corners in self.texcoords:
            assert all(0 <= u <= 1 and 0 <= v <= 1 for u, v in corners)


def foil_samples():
    front = [(0.5 - 0.5 * math.cos(math.pi * i / FOIL_STEPS), 1)
             for i in range(FOIL_STEPS + 1)]
    return front + [(front[i][0], -1) for i in range(FOIL_STEPS - 1, 0, -1)]


def blade_uv(blade, skin, radius, flat_chord):
    across = (flat_chord + 0.067) / 0.235
    u = 0.015 + 0.327 * skin + 0.302 * (1 - across if skin else across)
    v = 0.018 + 0.328 * blade + 0.299 * (radius - SECTIONS[0][0]) / (TIP_RADIUS - SECTIONS[0][0])
    return u, v


def add_blade(surface, blade):
    root_radius = SECTIONS[0][0]
    center = PHASE + blade * SECTOR
    samples = foil_samples()
    span = [root_radius, 0.064, 0.067, 0.070]
    span += [0.074 + 0.186 * i / 35 for i in range(36)]
    span += [0.263, 0.266, 0.269, 0.2715, 0.2732, 0.2742, 0.27475, 0.27494]
    loops, flat = [], []
    root_outline = []
    for radius in span:
        ring_ids, ring_flat = [], []
        for fraction, side in samples:
            angle, y, chart_x = foil_section(radius, fraction, side)
            # Roll the root shoulder outward into the body of the blade. The
            # radial controls taper to the regular cylindrical sections.
            if radius == root_radius:
                hub_r = hub_radius(y)
                root_outline.append((angle, y))
            else:
                hub_r = radius + (hub_radius(y) - root_radius) * max(0, (0.086 - radius) / 0.025)**2
            xyz = cylindrical(hub_r, center + angle, y)
            edge_wear = 0.11 * math.exp(-22 * fraction) + 0.05 * fraction**9
            shoulder = 0.055 * math.exp(-(radius - root_radius) / 0.024)
            ring_ids.append(surface.vertex(xyz, bronze(xyz, 1 + edge_wear - shoulder)))
            ring_flat.append(chart_x)
        loops.append(ring_ids)
        flat.append(ring_flat)

    tip_angle, tip_y, tip_flat = foil_section(TIP_RADIUS, 0.46, 1)
    tip = surface.vertex(cylindrical(TIP_RADIUS, center + tip_angle, tip_y))
    for i in range(len(samples)):
        j = (i + 1) % len(samples)
        skin = int(i >= FOIL_STEPS)
        for row in range(len(span) - 1):
            corners = ((row, i), (row, j), (row + 1, j), (row + 1, i))
            surface.face(
                [loops[r][c] for r, c in corners],
                [blade_uv(blade, skin, span[r], flat[r][c]) for r, c in corners],
            )
        surface.face(
            (loops[-1][i], loops[-1][j], tip),
            (blade_uv(blade, skin, span[-1], flat[-1][i]),
             blade_uv(blade, skin, span[-1], flat[-1][j]),
             blade_uv(blade, skin, TIP_RADIUS, tip_flat)),
        )
    return root_outline, loops[0]


def inside_polygon(x, y, polygon):
    crossings = 0
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
            crossings += 1
    return crossings % 2 == 1


def distance_to_outline(point, outline):
    distance = math.inf
    for a, b in zip(outline, outline[1:] + outline[:1]):
        direction = b - a
        along = max(0.0, min(1.0, (point - a).dot(direction) / direction.length_squared))
        distance = min(distance, (point - a - along * direction).length)
    return distance


def hub_uv(sector, angle, y):
    turn = (sector + (angle + SECTOR / 2) / SECTOR) / 3
    return 0.984 - 0.312 * turn, 0.019 + 0.351 * (y + HUB_HALF) / (2 * HUB_HALF)


def add_hub(surface, roots):
    full_steps = SECTOR_STEPS * 3
    rim = {}
    for height in (0, HUB_HEIGHT_STEPS):
        y = -HUB_HALF if height == 0 else HUB_HALF
        for step in range(full_steps):
            angle = PHASE - SECTOR / 2 + math.tau * step / full_steps
            rim[step, height] = surface.vertex(cylindrical(hub_radius(y), angle, y))
    for sector, (outline, root_ids) in enumerate(roots):
        center = PHASE + SECTOR * sector
        # Use approximately equal metric units for the constrained triangulation.
        reference_radius = 0.061
        points = [Vector((angle * reference_radius, y)) for angle, y in outline]
        ids = list(root_ids)
        constraints = [(i, (i + 1) % len(outline)) for i in range(len(outline))]
        boundary = {}
        for height in range(HUB_HEIGHT_STEPS + 1):
            y = HUB_HALF * (2 * height / HUB_HEIGHT_STEPS - 1)
            for step in range(SECTOR_STEPS + 1):
                angle = SECTOR * (step / SECTOR_STEPS - 0.5)
                point = Vector((angle * reference_radius, y))
                on_boundary = height in (0, HUB_HEIGHT_STEPS) or step in (0, SECTOR_STEPS)
                if not on_boundary and (
                    inside_polygon(angle, y, outline)
                    or distance_to_outline(point, points[:len(outline)]) < 0.0014
                ):
                    continue
                key = ((sector * SECTOR_STEPS + step) % full_steps, height)
                vertex_id = rim.get(key) if on_boundary else None
                if vertex_id is None:
                    vertex_id = surface.vertex(cylindrical(hub_radius(y), center + angle, y))
                    if on_boundary:
                        rim[key] = vertex_id
                boundary[step, height] = len(points)
                points.append(point)
                ids.append(vertex_id)

        for step in range(SECTOR_STEPS):
            for height in (0, HUB_HEIGHT_STEPS):
                constraints.append((boundary[step, height], boundary[step + 1, height]))
        for height in range(HUB_HEIGHT_STEPS):
            for step in (0, SECTOR_STEPS):
                constraints.append((boundary[step, height], boundary[step, height + 1]))
        coords, _, triangles, sources, _, _ = delaunay_2d_cdt(points, constraints, [], 0, 1e-7)
        assert all(len(indices) == 1 for indices in sources)
        for triangle in triangles:
            midpoint = sum((coords[i] for i in triangle), Vector((0, 0))) / 3
            if inside_polygon(midpoint.x / reference_radius, midpoint.y, outline):
                continue
            surface.face(
                [ids[sources[i][0]] for i in triangle],
                [hub_uv(sector, coords[i].x / reference_radius, coords[i].y) for i in triangle],
            )

    # Lathed end faces, small annular machining reliefs, and a continuous bore.
    # Radius, Y and material for the band that ends at this profile point.
    profile = (
        (hub_radius(-HUB_HALF), -HUB_HALF, 0),
        (0.0627, -0.063, 0), (0.0620, -0.0695, 0), (0.0607, -0.0720, 0),
        (0.0588, -0.0730, 1), (0.0526, -0.0730, 1), (0.0518, -0.0722, 1),
        (0.0502, -0.0722, 2), (0.0494, -0.0730, 1), (0.0360, -0.0730, 1),
        (0.0344, -0.0719, 1), (0.0254, -0.0719, 1), (0.0239, -0.0713, 1),
        (0.0225, -0.0699, 1), (0.0221, -0.0683, 2), (0.0221, 0.0683, 2),
        (0.0225, 0.0699, 2), (0.0239, 0.0718, 1), (0.0254, 0.0727, 1),
        (0.0351, 0.0727, 1), (0.0359, 0.0730, 1), (0.0458, 0.0730, 1),
        (0.0466, 0.0722, 1), (0.0482, 0.0722, 2), (0.0490, 0.0730, 1),
        (0.0521, 0.0730, 1), (0.0536, 0.0716, 1), (0.0544, 0.0694, 0),
        (0.0557, 0.0630, 0), (hub_radius(HUB_HALF), HUB_HALF, 0),
    )
    rings = [[rim[step, 0] for step in range(full_steps)]]
    for radius, y, finish in profile[1:-1]:
        ring = []
        for step in range(full_steps):
            angle = PHASE - SECTOR / 2 + math.tau * step / full_steps
            co = cylindrical(radius, angle, y)
            lightness = (1.0, 1.04, 0.48)[finish]
            ring.append(surface.vertex(co, bronze(co, lightness)))
        rings.append(ring)
    rings.append([rim[step, HUB_HEIGHT_STEPS] for step in range(full_steps)])
    arc = [0.0]
    for first, second in zip(profile, profile[1:]):
        arc.append(arc[-1] + math.hypot(second[0] - first[0], second[1] - first[1]))
    for row, (_, _, finish) in enumerate(profile[1:]):
        v0 = 0.400 + 0.585 * arc[row] / arc[-1]
        v1 = 0.400 + 0.585 * arc[row + 1] / arc[-1]
        surface.turning_bands.append((v0, v1, finish))
        for step in range(full_steps):
            after = (step + 1) % full_steps
            u0 = 0.672 + 0.312 * step / full_steps
            u1 = 0.672 + 0.312 * (step + 1) / full_steps
            surface.face(
                (rings[row][step], rings[row][after], rings[row + 1][after], rings[row + 1][step]),
                ((u0, v0), (u1, v0), (u1, v1), (u0, v1)),
            )


def finish_texture(bands, size=1024):
    """Pack the brush grain and the lathe tracks into one glTF-compatible PNG."""
    rng = np.random.default_rng(2522)

    def grain(columns, rows):
        # Interpolate independent samples along each axis to vary the grain size.
        values = rng.standard_normal((rows + 1, columns + 1))
        x = np.arange(size) * columns / size
        y = np.arange(size) * rows / size
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        row = values[:, ix] * (1 - x + ix) + values[:, ix + 1] * (x - ix)
        mix = (y - iy)[:, None]
        return row[iy] * (1 - mix) + row[iy + 1] * mix

    field = np.empty((size, size, 4), dtype=np.float32)
    field[:] = (1.0, 0.0, 1.0, 1.0)
    fine = grain(size, size)
    coarse = grain(43, 57)
    brushed = grain(size, 36)
    rough = 0.320 + 0.012 * fine + 0.013 * coarse + 0.015 * brushed
    # The cylindrical hub occupies the right strip of the atlas. Vertical
    # position there follows the profile, so horizontal lines turn into rings.
    split = round(0.656 * size)
    lathe = rng.standard_normal((size, 1))
    rough[:, split:] = (0.338 + 0.015 * fine + 0.019 * coarse + 0.012 * lathe)[:, split:]
    for lo, hi, finish in bands:
        if not finish:
            continue
        rows = slice(round(lo * size), round(hi * size))
        base = 0.288 if finish == 1 else 0.438
        rough[rows, split:] = (base + 0.014 * lathe[rows]
                               + 0.009 * fine[rows, split:] + 0.008 * coarse[rows, split:])
    field[:, :, 1] = np.clip(rough, 0.238, 0.51)
    texture = bpy.data.images.new("Bronze Finish", width=size, height=size, alpha=False)
    texture.colorspace_settings.name = "Non-Color"
    texture.pixels.foreach_set(field.ravel())
    texture.update()
    texture.pack()
    texture.filepath_raw = "//bronze-finish.png"
    texture.packed_files[0].filepath = texture.filepath_raw
    return texture


def metal(bands):
    material = bpy.data.materials.new("Manganese Bronze")
    material.use_nodes = True
    material.use_backface_culling = True
    material.diffuse_color = tint((184, 128, 75))
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = material.diffuse_color
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = finish_texture(bands)
    texture.location = (-610, -90)
    channels = material.node_tree.nodes.new("ShaderNodeSeparateColor")
    channels.location = (-260, -90)
    link = material.node_tree.links.new
    link(texture.outputs["Color"], channels.inputs["Color"])
    link(channels.outputs["Green"], shader.inputs["Roughness"])
    shader.inputs["Metallic"].default_value = 0.93
    vertex_color = material.node_tree.nodes.new("ShaderNodeVertexColor")
    vertex_color.layer_name = "Bronze Tint"
    vertex_color.location = (-270, 230)
    link(vertex_color.outputs["Color"], shader.inputs["Base Color"])
    return material


def build_asset():
    surface = Surface()
    roots = [add_blade(surface, blade) for blade in range(3)]
    add_hub(surface, roots)
    surface.orient_and_check()

    mesh = bpy.data.meshes.new(OBJECT_NAME)
    mesh.from_pydata(surface.vertices, [], surface.faces)
    assert not mesh.validate(), "Invalid geometry"
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for polygon, corners in zip(mesh.polygons, surface.texcoords):
        polygon.use_smooth = True
        for index, uv in zip(polygon.loop_indices, corners):
            uv_layer.data[index].uv = uv
    mesh.set_sharp_from_angle(angle=math.radians(39))
    # Flat annuli must reflect as planes even adjacent to the rolled edges.
    for polygon in mesh.polygons:
        if abs(polygon.center.y) > 0.070 and abs(polygon.normal.y) > 0.99999:
            polygon.use_smooth = False
    colors = mesh.color_attributes.new(name="Bronze Tint", type="FLOAT_COLOR", domain="POINT")
    for vertex, color in zip(colors.data, surface.colors):
        vertex.color = color
    mesh.color_attributes.active_color = colors
    mesh.calc_loop_triangles()
    assert len(mesh.loop_triangles) <= 25_000
    assert min(triangle.area for triangle in mesh.loop_triangles) > 0

    propeller = bpy.data.objects.new(OBJECT_NAME, mesh)
    bpy.context.collection.objects.link(propeller)
    mesh.materials.append(metal(surface.turning_bands))
    propeller.asset_mark()
    propeller["asset_id"] = ASSET
    propeller.asset_data.description = DESCRIPTION
    for tag in TAGS:
        propeller.asset_data.tags.new(tag)
    propeller.select_set(True)
    bpy.context.view_layer.objects.active = propeller
    bpy.context.view_layer.update()
    return propeller


def save_asset(propeller):
    library = ROOT / "library" / f"{ASSET}.blend"
    export = ROOT / "exports" / f"{ASSET}.glb"
    library.parent.mkdir(exist_ok=True)
    export.parent.mkdir(exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                window = area.spaces.active
                window.shading.color_type = "VERTEX"
                window.region_3d.view_distance = 0.9
                window.region_3d.view_location.z = 0.025
                window.region_3d.view_rotation = Vector((-0.76, 1.38, -0.46)).to_track_quat("-Z", "Y")
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)
    bpy.ops.export_scene.gltf(
        filepath=str(export),
        export_format="GLB",
        export_yup=True,
        export_extras=True,
        use_selection=True,
        export_texcoords=True,
        export_normals=True,
        export_vertex_color="MATERIAL",
    )
    mesh = propeller.data
    mesh.calc_loop_triangles()
    entry = {
        "id": ASSET,
        "kind": "mesh",
        "label": OBJECT_NAME,
        "description": DESCRIPTION,
        "tags": TAGS,
        "blender": {"path": f"packs/{ASSET}/library/{library.name}", "object": propeller.name},
        "glb": f"packs/{ASSET}/exports/{export.name}",
        "dimensions_m_xyz_blender": [round(value, 6) for value in propeller.dimensions],
        "triangles": len(mesh.loop_triangles),
        "pivot": "shaft-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")


def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def area_light(name, location, power, color, dimensions, target=(0, 0, 0)):
    data = bpy.data.lights.new(name, "AREA")
    data.shape = "RECTANGLE"
    data.energy = power
    data.color = color
    data.size, data.size_y = dimensions
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    point_at(obj, target)


def render_preview(propeller):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.cycles.adaptive_threshold = 0.018
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.37, 0.49, 0.66, 1)
    background.inputs["Strength"].default_value = 0.28

    floor_z = min(vertex.co.z for vertex in propeller.data.vertices) - 0.001
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, floor_z))
    floor = bpy.context.object
    floor.name = "Studio Sweep"
    backdrop = bpy.data.materials.new("Slate")
    backdrop.use_nodes = True
    shader = backdrop.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (0.026, 0.043, 0.067, 1)
    shader.inputs["Roughness"].default_value = 0.73
    floor.data.materials.append(backdrop)

    area_light("Main Softbox", (-0.35, -0.62, 0.67), 31, (1.0, 0.93, 0.85), (0.72, 0.32))
    area_light("Front Strip", (0.52, -0.72, 0.17), 16, (0.81, 0.89, 1.0), (0.22, 0.78))
    area_light("Upper Rim", (0.14, 0.46, 0.62), 46, (0.79, 0.89, 1.0), (0.72, 0.26))
    area_light("Low Bounce", (-0.49, -0.31, -0.11), 6, (1.0, 0.82, 0.63), (0.34, 0.24))
    area_light("High Strip", (-0.05, -0.19, 0.55), 7, (0.98, 0.99, 1.0), (0.49, 0.08))
    camera_data = bpy.data.cameras.new("Studio Camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 0.770
    camera = bpy.data.objects.new("Studio Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = (0.76, -1.38, 0.46)
    point_at(camera, (0.018, 0.0, 0.040))
    scene.camera = camera
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(ROOT / "preview.png")
    bpy.ops.render.render(write_still=True)


def main():
    assert bpy.app.version[:2] == (4, 5), "Use Blender 4.5 LTS"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    propeller = build_asset()
    save_asset(propeller)
    render_preview(propeller)

    # The saved library contains only the mesh, with its own studio thumbnail.
    library = ROOT / "library" / f"{ASSET}.blend"
    bpy.ops.wm.open_mainfile(filepath=str(library))
    with bpy.context.temp_override(id=bpy.data.objects[OBJECT_NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(ROOT / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)


if __name__ == "__main__":
    main()
