"""Grow and surface a reticulate gorgonian in Blender 4.5 LTS."""
import json
from math import cos, sin, exp, hypot, sqrt
from pathlib import Path
from random import Random

import bpy
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
import numpy as np

PACK = Path(__file__).resolve().parents[1]
ASSET = "sea-fan"
LABEL = "Purple Sea Fan"
DESCRIPTION = ("Gorgonian with a flared holdfast, bowed violet branches and a "
               "network of fused, rose-tipped branchlets.")
TAGS = ["marine", "coral", "sea fan", "gorgonian", "reef", "underwater"]
LIBRARY = PACK / "library" / f"{ASSET}.blend"
EXPORT = PACK / "exports" / f"{ASSET}.glb"
PREVIEW = PACK / "preview.png"


class Colony:
    """Grow a branching graph in millimeters before bending it into the current."""

    def __init__(self):
        self.rng = Random(19403)
        self.segments = []

    def branch(self, start, end):
        self.segments.append((start, end))

    @staticmethod
    def shoot(t, s, r):
        angle = s * 1.79
        x = 236 * t * sin(angle)
        z = 48 + 255 * t * cos(angle) + 119 * t*t
        # The growing margin is scalloped at several scales.
        edge = (.053 * sin(11*s + 1) + .045 * sin(23*s) - .021 * cos(42*s)
                + .058 * sin(4*s) - .15 * exp(-((s - .23) * 19)**2))
        x += t**2 * (edge * x + 12 + 9 * sin(z * .031))
        z += t**2 * (edge * (z - 48) + 7 * sin(x * .046))
        x += 2.5 * sin(.068*z + .026*x) + 5 * sin(.041*z - .014*x)
        z += 3.2 * sin(.047*x + .034*z) + 2 * cos(.073*x - .059*z)
        return x, z, r

    def grow(self):
        random = self.rng
        node = self.shoot(0, 0, 8)
        trunk = [(0, 1, 14), (0, 7, 11), (-1, 16, 8), (1, 29, 7),
                 (4, 39, 7.4), node]
        for a, b in zip(trunk, trunk[1:]):
            self.branch(a, b)
        for side in (-1, 1):
            self.branch((0, 6, 7), (side * random.uniform(19, 25), 1, 4))
            self.branch((0, 11, 7), (side * 14, 4, 5))
        # Each active tip keeps its bearing and thickness until it forks.
        tips = [(s, node, 5.8 - abs(s) * 1.6) for s in (-.89, -.45, .02, .49, .9)]
        steps = 24
        for k in range(1, steps + 1):
            t = k / steps
            children = []
            for i, (s, origin, radius) in enumerate(tips):
                left = (s + tips[i-1][0]) / 2 if i else -1
                right = (s + tips[i+1][0]) / 2 if i+1 < len(tips) else 1
                spread = right - left
                width = 425 * t * spread
                divide = k > 1 and width > random.uniform(15, 24)
                bearing = s + random.uniform(-.19, .19) * spread
                if divide:
                    delta = random.uniform(.20, .32) * spread
                    pair = [bearing - delta, bearing + delta]
                    main = random.randrange(2)
                else:
                    pair, main = [bearing], 0
                for n, course in enumerate(pair):
                    course = max(left + .08 * spread, min(right - .08 * spread, course))
                    if n == main:
                        girth = radius * (.914 if divide else .965)
                    else:
                        girth = radius * random.uniform(.46, .69)
                    girth = max(girth, random.uniform(1.12, 1.58))
                    offset = random.uniform(-.32, .32) / steps
                    child = self.shoot(t + offset, course, girth)
                    self.branch(origin, child)
                    children.append((course, child, girth, origin))
            for i, (_, a, _, parent) in enumerate(children[1:], 1):
                _, b, _, other = children[i-1]
                if parent == other or k < 3 or random.random() > .56:
                    continue
                # Short oblique anastomoses between neighboring stems.
                def attach(point, root):
                    f = random.uniform(.08, .89)
                    return tuple(u + f*(v-u) for u, v in zip(point, root))
                ax, az, _ = attach(a, parent)
                bx, bz, _ = attach(b, other)
                r = random.uniform(.91, 1.33)
                bend = ((ax + bx)*.5 + random.uniform(-2, 2),
                        (az + bz)*.5 + random.uniform(-2, 2), r)
                self.branch((ax, az, r * 1.18), bend)
                self.branch(bend, (bx, bz, r * 1.12))
            tips = [child[:3] for child in children]
        # Unfused, rounded growing tips break up the outer silhouette.
        for s, a, radius in tips:
            if random.random() < .8:
                self.branch(a, self.shoot(random.uniform(1.017, 1.066),
                                         s + random.uniform(-.014, .014), 1.03))

    def field(self):
        """Union tapered sweeps as a height field. Extract the rim at half thickness zero."""
        pitch = .28
        base = np.array([-350., -35.])
        height = np.full((2300, 2500), -100.0, dtype=np.float32)
        seeds = []
        for (x, z, r), (xx, zz, rr) in self.segments:
            dx, dz = xx-x, zz-z
            length = hypot(dx, dz)
            low = np.minimum([x, z], [xx, zz]) - max(r, rr) - 1
            high = np.maximum([x, z], [xx, zz]) + max(r, rr) + 1
            x0, z0 = np.floor((low-base)/pitch).astype(int)
            x1, z1 = np.ceil((high-base)/pitch).astype(int)
            assert x0 > 0 and z0 > 0 and x1 < height.shape[1] and z1 < len(height)
            v, u = np.ogrid[z0:z1, x0:x1]
            u, v = base[0] + pitch*u - x, base[1] + pitch*v - z
            f = np.clip((dx*u + dz*v) / length**2, 0, 1)
            h = (r + (rr-r)*f)**2 - (u - f*dx)**2 - (v - f*dz)**2
            tile = height[z0:z1, x0:x1]
            np.maximum(tile, h, out=tile)
            count = max(1, round(length / 8))
            for j in range(count+1):
                seeds.append((x + dx*j/count, z + dz*j/count))
        # Anchor the edge of the holdfast exactly at zero.
        height[base[1] + np.arange(len(height))*pitch < 0, :] = -1000
        for z in (1, 4, 8, 13, 19, 24, 28):
            for x in range(-24, 25, 3):
                seeds.append((x, z))
        return height, pitch, base, seeds


def simplify(path, tolerance):
    """Keep sharp turns and use longer edges on straight branch runs."""
    p, q = path[0], path[-1]
    if len(path) == 2:
        return [p]
    dx, dz = q[0] - p[0], q[1] - p[1]
    scale = max(dx*dx + dz*dz, 1e-8)
    worst, index = tolerance**2, None
    for i, (x, z) in enumerate(path[1:-1], 1):
        x, z = x-p[0], z-p[1]
        t = min(1., max(0., (x*dx + z*dz)/scale))
        error = (x - t*dx)**2 + (z - t*dz)**2
        if error > worst:
            worst, index = error, i
    if not index:
        return [p]
    return simplify(path[:index+1], tolerance) + simplify(path[index:], tolerance)


def outlines(field, pitch, base):
    """Trace closed marching squares contours, resolving saddles by their center."""
    mask = field > 0
    transitions = (mask[:, 1:] != mask[:, :-1])
    vertical = (mask[1:] != mask[:-1])
    active = transitions[:-1] | transitions[1:] | vertical[:, :-1] | vertical[:, 1:]
    links = {}
    for j, i in zip(*np.where(active)):
        a, b, c, d = field[j, i], field[j, i+1], field[j+1, i+1], field[j+1, i]
        edges = []
        if transitions[j, i]:
            edges.append((i + a/(a-b), j))
        if vertical[j, i+1]:
            edges.append((i+1, j + b/(b-c)))
        if transitions[j+1, i]:
            edges.append((i + d/(d-c), j+1))
        if vertical[j, i]:
            edges.append((i, j + a/(a-d)))
        if len(edges) == 4 and ((a+b+c+d > 0) != (a > 0)):
            edges = edges[1:] + edges[:1]
        for u, v in zip(edges[::2], edges[1::2]):
            links.setdefault(u, []).append(v)
            links.setdefault(v, []).append(u)
    while links:
        first = next(iter(links))
        path, p = [], first
        while p in links:
            path.append((base[0] + pitch*p[0], max(0., base[1] + pitch*p[1])))
            a, b = links.pop(p)
            p = a if a in links else b
        if len(path) < 28:
            continue
        contour = simplify(path + path[:1], .4)
        if len(contour) >= 3:
            yield contour


def surface(colony):
    field, pitch, base, seeds = colony.field()

    def depth(point):
        x, z = np.rint((point-base)/pitch).astype(int)
        return sqrt(max(0., field[z, x]))

    points, edges = [], []
    for ring in outlines(field, pitch, base):
        start = len(points)
        points.extend(ring)
        edges.extend((start+i, start+(i+1) % len(ring)) for i in range(len(ring)))
    # Space out the medial support points where stems meet.
    taken = set()
    for x, z in seeds:
        if z < .6 or depth((x, z)) < .82:
            continue
        cell = round(x / 1.3), round(z / 1.3)
        if cell not in taken:
            points.append((x, z))
            taken.add(cell)
    coords, _, cells, origin, _, _ = delaunay_2d_cdt(points, edges, [], 0, .0001)
    coords = [tuple(p) for p in coords]
    rim = {i for i, source in enumerate(origin) if min(source) < len(edges)}
    borders = {tuple(sorted(edge)) for edge in edges}
    # Walk the dual graph from outside. Crossing a constraint flips parity.
    adjacent = {}
    for index, cell in enumerate(cells):
        for i, a in enumerate(cell):
            key = tuple(sorted((a, cell[i-1])))
            adjacent.setdefault(key, []).append(index)
    region = {}
    pending = []
    for (a, b), neighbors in adjacent.items():
        if len(neighbors) == 1:
            pending.append((neighbors[0], tuple(sorted((origin[a][0], origin[b][0]))) in borders))
    while pending:
        index, value = pending.pop()
        if index in region:
            assert region[index] == value
            continue
        region[index] = value
        cell = cells[index]
        for i, a in enumerate(cell):
            b = cell[i-1]
            crossing = tuple(sorted((origin[a][0], origin[b][0]))) in borders
            for other in adjacent[tuple(sorted((a, b)))]:
                if other != index:
                    pending.append((other, value != crossing))
    cells = [cell for i, cell in enumerate(cells) if region[i]]
    midpoints = {}
    triangles = []
    for face in cells:
        assert len(face) == 3
        # An interior chord between rim points would pinch the front and
        # back together. Split every such chord and loft its new midpoint.
        splits = [None] * 3
        for i, a in enumerate(face):
            b = face[(i+1)%3]
            if a not in rim or b not in rim:
                continue
            key = tuple(sorted((a, b)))
            if tuple(sorted((origin[a][0], origin[b][0]))) in borders:
                continue
            if key not in midpoints:
                midpoints[key] = len(coords)
                coords.append(tuple((x+y)*.5 for x, y in zip(coords[a], coords[b])))
            splits[i] = midpoints[key]
        count = 3 - splits.count(None)
        if not count:
            triangles.append(face)
            continue
        if count == 3:
            triangles.append(splits)
            for i, a in enumerate(face):
                triangles.append((a, splits[i], splits[i-1]))
            continue
        i = next(j for j in range(3) if splits[j] is not None and splits[j-1] is None)
        a, b, c = face[i:] + face[:i]
        m, n, _ = splits[i:] + splits[:i]
        triangles.append((a, m, c))
        if count == 1:
            triangles.append((m, b, c))
        else:
            triangles.extend(((m, b, n), (m, n, c)))
    used = {v for t in triangles for v in t}
    # Compress the canopy in height without distorting narrow openings.
    projection = np.array(coords)
    projection[:, 1] *= .895
    bottom = [projection[i, 0] for i in rim if coords[i][1] == 0]
    center = (min(bottom) + max(bottom)) * .5
    width = (max(bottom) - min(bottom)) * .5
    vertices, faces, uv, colors = [], [], [], []
    halves = []
    for sign in (-1, 1):
        lookup = {}
        for i in sorted(used):
            if sign > 0 and i in rim:
                lookup[i] = halves[0][i]
                continue
            lookup[i] = len(vertices)
            x, z = coords[i]
            strength = min(1., z/75.)
            wave = (11*sin(.026*x + .018*z) + 5*sin(.047*x - .03*z)
                    + 14*sin(.012*x) + .0003*x*x + .06*z)
            r = 0 if i in rim else max(.3, depth(coords[i]))
            y = strength * wave + sign * r
            u, v = projection[i]
            if z <= 1.001:
                # An elliptical underside gives the holdfast a flat contact patch.
                v = 0.
                y = sign * 13.6 * sqrt(max(0., 1 - ((u - center)/width)**2))
            vertices.append((u*.001, y*.001, v*.001))
            uv.append(((x + 320)/1280, (z + 20)/640))
            maturity = min(1., max(0., (r - 1.4)/2.4))
            pigment = Vector((.37, .083, .30)).lerp(Vector((.09, .014, .16)), maturity)
            pigment *= .77 + .22*sin(.054*x + .024*z) + .12*cos(.094*z - .026*x)
            margin = max(0., min(1., (hypot(x*1.49, z - 88) - 230)/142))
            pigment = pigment.lerp(Vector((.58, .15, .23)), .56*margin)
            pigment *= .9 + .15 * sin(.069*z + .091*x) + .085*cos(.066*x - .21*z)
            if i in rim:
                pigment *= .82
            pigment = pigment.lerp(Vector((.075, .022, .039)), max(0., 1-z/67))
            colors.append((*pigment, 1.))
        halves.append(lookup)
        for tri in triangles:
            faces.append(tuple(lookup[i] for i in (tri if sign < 0 else tri[::-1])))
    return vertices, faces, uv, colors


def calyces(material):
    """Pack a tile of small, irregular raised cups for close viewing."""
    size = 256
    rng = np.random.default_rng(1411)
    v, u = np.mgrid[0:size, 0:size]
    bump = np.zeros((size, size))
    for row in range(16):
        for col in range(16):
            x = 16*col + (row % 2)*8 + rng.uniform(-4, 4)
            y = 16*row + rng.uniform(-4, 4)
            dx = (u - x + size/2) % size - size/2
            dy = (v - y + size/2) % size - size/2
            radius = np.hypot(dx, dy) / rng.uniform(3.3, 5.2)
            rim = np.exp(-((radius - .66) / .38)**2)
            core = np.exp(-(radius / .39)**2)
            bump += (rim - .4*core) * rng.uniform(.42, .85)
    bump += rng.normal(0, .07, bump.shape)
    dx = np.roll(bump, 1, axis=1) - np.roll(bump, -1, axis=1)
    dy = np.roll(bump, 1, axis=0) - np.roll(bump, -1, axis=0)
    normal = np.stack((dx, dy, np.full_like(dx, 1.5)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    pixels = np.ones((size, size, 4), dtype=np.float32)
    pixels[:, :, :3] = normal*.5 + .5
    image = bpy.data.images.new("Polyp cups", width=size, height=size, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.pack()
    image.filepath_raw = "//calyces.png"
    image.packed_files[0].filepath = "//calyces.png"

    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    texcoords = nodes.new("ShaderNodeTexCoord")
    texcoords.location = (-1220, -120)
    tiling = nodes.new("ShaderNodeMapping")
    tiling.location = (-1000, -120)
    tiling.inputs["Scale"].default_value = (36, 18, 1)
    texture = nodes.new("ShaderNodeTexImage")
    texture.location = (-730, -120)
    texture.image = image
    detail = nodes.new("ShaderNodeNormalMap")
    detail.location = (-360, -120)
    link(texcoords.outputs["UV"], tiling.inputs["Vector"])
    link(tiling.outputs["Vector"], texture.inputs["Vector"])
    link(texture.outputs["Color"], detail.inputs["Color"])
    link(detail.outputs["Normal"], nodes["Principled BSDF"].inputs["Normal"])


def build():
    colony = Colony()
    colony.grow()
    vertices, faces, coords, colors = surface(colony)
    mesh = bpy.data.meshes.new(LABEL)
    mesh.from_pydata(vertices, [], faces, shade_flat=False)
    mesh.update()
    assert not mesh.validate()
    uv = mesh.uv_layers.new(name="UVMap")
    # Unwrap each half onto its own half of a 2:1 atlas.
    loops = []
    mid = len(faces)//2
    for k, face in enumerate(faces):
        for i in face:
            u, v = coords[i]
            loops.extend((u if k < mid else 1-u, v))
    uv.data.foreach_set("uv", loops)
    pigment = mesh.color_attributes.new(name="Pigment", type="BYTE_COLOR", domain="POINT")
    pigment.data.foreach_set("color", [c for rgba in colors for c in rgba])
    material = bpy.data.materials.new("Gorgonian tissue")
    material.use_nodes = True
    material.diffuse_color = (.30, .05, .26, 1)
    nodes = material.node_tree.nodes
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = .58
    attribute = nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = pigment.name
    attribute.location = (-415, 250)
    material.node_tree.links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
    calyces(material)
    material.use_backface_culling = True
    mesh.materials.append(material)
    obj = bpy.data.objects.new(LABEL, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    obj["asset_id"] = ASSET
    bpy.context.view_layer.update()
    return obj


def studio(obj):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 860
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    world = scene.world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (.39, .6, .72, 1)
    background.inputs["Strength"].default_value = .40
    target = sum((Vector(corner) for corner in obj.bound_box), Vector()) / 8

    def point_at(subject):
        subject.rotation_euler = (target - subject.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.47, -2.8, .60))
    camera = scene.camera = bpy.context.object
    point_at(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(obj.dimensions.x, obj.dimensions.z * 1000/860) * 1.15
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -.0001))
    mat = bpy.data.materials.new("Ceramic blue")
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.20, .33, .36, 1)
    shader.inputs["Roughness"].default_value = .91
    bpy.context.object.data.materials.append(mat)
    for pos, power, radius, tone in (
        ((-.5, -.42, .73), 16, .44, (1, .76, .62)),
        ((.54, -.31, .39), 7, .49, (.76, .90, 1)),
        ((.1, .46, .68), 25, .39, (.74, .96, 1)),
    ):
        bpy.ops.object.light_add(type="AREA", location=pos)
        light = bpy.context.object
        light.data.energy = power
        light.data.color = tone
        light.data.shape = "DISK"
        light.data.size = radius
        point_at(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    obj = build()
    for path in (LIBRARY, EXPORT):
        path.parent.mkdir(exist_ok=True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "VERTEX"
                view.region_3d.view_distance = .86
                view.region_3d.view_location.z = obj.dimensions.z * .5
                view.region_3d.view_rotation = Vector((-.1, 1, -.12)).to_track_quat("-Z", "Y")
    bpy.ops.export_scene.gltf(filepath=str(EXPORT), use_selection=True,
                              export_extras=True, export_yup=True, export_tangents=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": ASSET, "kind": "mesh", "label": LABEL, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{ASSET}/library/{ASSET}.blend", "object": LABEL},
        "glb": f"packs/{ASSET}/exports/{ASSET}.glb",
        "dimensions_m_xyz_blender": [round(v, 5) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)
    studio(obj)
    bpy.ops.wm.open_mainfile(filepath=str(LIBRARY))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)


if __name__ == "__main__":
    main()
