"""Rebuild the lake cattail asset with Blender 4.5 LTS."""
import json
from math import cos, exp, pi, radians, sin, tau
from pathlib import Path
from random import Random

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
SLUG = "lake-cattail"
NAME = "Lake Cattail"
TAGS = ["lake", "wetland", "cattail", "Typha", "vegetation", "freshwater"]
DESCRIPTION = ("Clump of broad-leaved cattails with folded blades, pale sheaths, "
               "pollen spikes and a ripe head opening to release its seeds.")
Z = Vector((0, 0, 1))
GREEN, FLOWERS = range(2)
# Root, tip of the green stalk, spike length and radius, maturity, leaf azimuth.
SHOOTS = (
    ((-.193, .036), (-.407, .099, 1.353), .197, .0162, "opening", 157),
    ((-.050, .114), (-.127, .204, 1.636), .206, .0165, "brown", 12),
    ((-.049, -.098), (-.169, -.271, 1.216), .170, .0135, "young", 100),
    ((.074, -.017), (.181, -.055, 1.485), .185, .0161, "russet", -52),
    ((.195, .097), (.411, .167, 1.262), .155, .0148, "brown", 39),
    ((.180, -.113), None, 0, 0, None, -17),
    ((-.151, -.090), None, 0, 0, None, -123),
)

# Individual offsets in degrees keep the fans from crossing through adjacent stems.
LEAF_OFFSETS = (
    (0, 0, 6, -26, 0, 0, 0, -4),
    (-8, 0, 2, 0, 14, 4, 2, 0),
    (0, 0, -28, 2, 0, 0, 0, 0),
    (-14, -30, -6, 0, 0, 0, 0, -18),
    (0, 0, 2, 0, 0, -2, 0, -14),
    (0, 0, 0, 0, 0, 0, 0, 2),
    (0, 0, 0, 0, 0, 28, 0, 0),
)


def mix(a, b, t):
    return Vector(a).lerp(Vector(b), min(1, max(0, t)))


def radial(angle):
    return Vector((cos(angle), sin(angle), 0))


class Reeds:
    """Cross sections run counterclockwise when seen from the tip of each shoot."""

    def __init__(self):
        self.rng = Random(68155)
        self.xyz, self.rgb, self.faces = [], [], []
        self.uv, self.material, self.creases = [], [], []
        self.strips = [0, 0]

    def vertex(self, position, color):
        self.xyz.append(position)
        self.rgb.extend((*color, 1))
        return len(self.xyz) - 1

    def face(self, corners, mapping, slot):
        self.faces.append(corners)
        self.material.append(slot)
        self.uv.extend(component for pair in mapping for component in pair)

    def sweep(self, rings, slot, blade=False):
        # Each surface gets a unique UV strip. Reserve the two ends for the caps.
        # The many short seed tufts fit in a second, compact grid.
        tuft = len(rings) <= 3
        index = self.strips[tuft]
        self.strips[tuft] += 1
        if tuft:
            assert index < 240
            w, h = 1 / 40, .20 / 6
            u, v = (index % 40) * w, (index // 40) * h
        else:
            assert index < 80
            w, h = 1 / 80, .80
            u, v = index * w, .20
        n = len(rings[0])
        pad = w * .055
        extent = w - 2 * pad
        cumulative = [0]
        for a, b in zip(rings, rings[1:]):
            cumulative.append(cumulative[-1] + (self.xyz[b[0]] - self.xyz[a[0]]).length)
        ends = h * .27 if tuft else w
        rows = [v + ends + (h - 2 * ends) * d / cumulative[-1] for d in cumulative]
        for j, (a, b) in enumerate(zip(rings, rings[1:])):
            v0, v1 = rows[j:j + 2]
            for i in range(n):
                k = (i + 1) % n
                u0, u1 = u + pad + extent * i / n, u + pad + extent * (i + 1) / n
                self.face((a[i], a[k], b[k], b[i]),
                          ((u0, v0), (u1, v0), (u1, v1), (u0, v1)), slot)
            if blade:
                self.creases.extend((a[i], b[i]) for i in (0, n // 2))
        for top, ring in enumerate((rings[0], rings[-1])):
            inset = h * .15 if tuft else w * .5
            row = v + (h - inset if top else inset)
            radius = .095 * h if tuft else .38 * w
            coords = [(u + w / 2 + radius * cos(tau * k / n),
                       row + (1 if top else -1) * radius * sin(tau * k / n)) for k in range(n)]
            if not tuft:
                self.creases.extend(zip(ring, ring[1:] + ring[:1]))
            if blade:
                # Sew the faces across the fold. A triangle fan would cut through
                # the cupped surface at the base of a leaf.
                patches = ((0, 1, 7), (1, 2, 6, 7), (2, 3, 5, 6), (3, 4, 5))
            else:
                center = sum((self.xyz[i] for i in ring), Vector()) / n
                middle = self.vertex(center, self.rgb[4 * ring[0]:4 * ring[0] + 3])
                ring = ring + [middle]
                coords.append((u + w / 2, row))
                patches = [(j, (j + 1) % n, n) for j in range(n)]
            for patch in patches:
                order = patch if top else patch[::-1]
                self.face([ring[k] for k in order], [coords[k] for k in order], slot)

    def blade(self, root, azimuth, level, length, bend, dry):
        """Integrate a curved centreline and roll a shallow D-section along it."""
        uniform = self.rng.uniform
        direction = radial(azimuth)
        side = Z.cross(direction)
        center = root + direction * (.009 + .003 * level)
        width = uniform(.0095, .0136) * (1 - .29 * dry)
        twist = uniform(-1.50, 1.50)
        phase = uniform(0, tau)
        flutter = uniform(-.25, .25)
        base = .015 + .017 * level
        exponent = uniform(1.5, 2.6)
        rim = mix((.109, .205, .042), (.277, .376, .092), self.rng.random())
        green = mix((.021, .121, .086), (.095, .175, .025), self.rng.random())
        year = mix((.200, .103, .041), (.416, .265, .068), self.rng.random())
        burn = uniform(.81, 1.12)
        sections = 14 + int(bend * 2.7)
        rings = []
        # Width and thickness are normalized to the half-width of the blade.
        profile = ((-1, 0), (-.54, -.134), (0, -.169), (.54, -.134),
                   (1, 0), (.54, -.017), (0, -.032), (-.54, -.017))
        for j in range(sections + 1):
            t = j / sections
            turn = base + (bend - base) * (.17 * t + .83 * t ** exponent)
            roll = twist * t + .29 * sin(6 * t + phase) * t
            yaw = flutter * sin(4 * t + phase) * t
            tangent = (direction * sin(turn) + Z * cos(turn) + side * yaw).normalized()
            if j:
                center += (tangent + previous).normalized() * length / sections
            previous = tangent
            x = side - tangent * side.dot(tangent)
            x.normalize()
            y = tangent.cross(x)
            x, y = x * cos(roll) + y * sin(roll), y * cos(roll) - x * sin(roll)
            radius = width * (1 + .22 * exp(-t * 15) - .21 * t - .75 * t ** 6)
            cup = .34 * exp(-t * 11) + .035 * (1 + sin(5 * t + phase))
            ring = []
            for i, (a, b) in enumerate(profile):
                edge = i in (0, 4)
                tone = mix(green, rim, .72 if edge else (.19 if i == 6 else .03))
                tone = mix((.274, .251, .102), tone, (t + .01) * 5)
                tone = mix(tone, year, 1 if dry else (t - burn + a * .022) * 10)
                tone *= (.53 + .60 * min(1, t * 2.2)) * uniform(.94, 1.06)
                if i == 2:
                    tone *= .83
                offset = x * a + y * (b + cup * (a * a - .45))
                point = center + radius * offset
                if not j:
                    point.z = 0
                ring.append(self.vertex(point, tone))
            rings.append(ring)
        self.sweep(rings, GREEN, blade=True)

    def round_part(self, path, sides, slot, jitter=0):
        rings = []
        x = Vector((1, 0, 0))
        for j, (center, width, color) in enumerate(path):
            axis = (path[min(j + 1, len(path) - 1)][0] - path[max(0, j - 1)][0]).normalized()
            if abs(x.dot(axis)) > .98:
                x = Vector((0, 1, 0))
            x = (x - axis * x.dot(axis)).normalized()
            y = axis.cross(x)
            ring = []
            for i in range(sides):
                angle = tau * i / sides
                noise = self.rng.uniform(-1, 1)
                point = center + width * (1 + jitter * noise) * (x * cos(angle) + y * sin(angle))
                if not j and slot == GREEN:
                    point.z = 0
                ring.append(self.vertex(point, Vector(color) * (1 + 4 * jitter * noise)))
            rings.append(ring)
        self.sweep(rings, slot)

    def floss(self, start, axis, length, width):
        """Torn patches of seed down still anchored to the fruiting spike."""
        uniform = self.rng.uniform
        x = Vector((1, 0, 0)).cross(axis).normalized()
        y = axis.cross(x)
        for height, angle, spread, count in ((.26, 2.32, .064, 49), (.74, 1.53, .126, 96),
                                             (.89, 4.10, .035, 28)):
            for _ in range(count):
                a = angle + uniform(-1.17, 1.17)
                outward = x * cos(a) + y * sin(a)
                origin = start + length * axis * (height + uniform(-spread, spread))
                reach = width * uniform(.22, .85)
                lean = axis * uniform(-.0024, .010)
                tint = mix((.33, .199, .096), (.818, .714, .471), uniform(.12, 1))
                shaft = origin + outward * width
                radius = uniform(.0013, .0032)
                self.round_part(((shaft - .004 * outward, .84 * radius, tint * .46),
                                 (shaft + reach * .56 * outward + lean * .55, radius, tint),
                                 (shaft + reach * outward + lean, .23 * radius, tint * 1.08)),
                                4, FLOWERS, .077)

    def spike(self, root, start, length, width, state):
        bow = Vector((self.rng.uniform(-.043, .035), self.rng.uniform(-.034, .034), 0))
        axis = (start - root - pi * bow).normalized()
        stalk = []
        for j in range(10):
            t = j / 9
            point = root.lerp(start, t) + bow * sin(pi * t)
            tint = mix((.139, .202, .049), (.286, .324, .095), t)
            stalk.append((point, .0091 - .0042 * t, tint))
        self.round_part(stalk, 9, GREEN, .014)
        shade = Vector({"opening": (.140, .052, .017), "brown": (.065, .018, .006),
                        "russet": (.149, .040, .011), "young": (.261, .195, .034)}[state])
        head = []
        for i in range(23):
            t = i / 22
            # Narrow shoulders round off a velvety, nearly cylindrical head.
            r = 1 - .074 * t - .53 * exp(-t * 37) - .67 * exp((t - 1) * 38)
            tone = mix(shade, (.322, .191, .047), t ** 5 * .36)
            head.append((start + axis * (length * t - .002), width * r, tone))
        self.round_part(head, 14, FLOWERS, .064)
        if state == "opening":
            self.floss(start, axis, length, width)
        # Young heads retain a tapered pollen spike. Older ones have a bare rachis.
        pole = start + axis * (length - .006)
        shaft = []
        for i in range(10):
            t = i / 9
            if state == "young":
                radius = .0089 * (1 - .55 * t - .40 * t ** 9)
                tone = mix((.494, .249, .015), (.742, .511, .121), t)
            else:
                radius = .0024 * (1 - .84 * t)
                tone = mix((.201, .077, .021), (.467, .271, .070), t)
            shaft.append((pole + axis * length * t * .63, radius, tone))
        self.round_part(shaft, 8, FLOWERS, .091)

    def grow(self):
        for shoot, offsets in zip(SHOOTS, LEAF_OFFSETS):
            origin, end, length, width, state, azimuth = shoot
            root = Vector((*origin, 0))
            if end:
                self.spike(root, Vector(end), length, width, state)
            # Leaves emerge in two alternating ranks with the older ones outside.
            for level, tilt in enumerate((.24, .42, .69, .97, 1.39, 1.89, 2.30, 2.87)):
                angle = radians(azimuth + offsets[level]) + (level % 2) * pi + self.rng.uniform(-.79, .79)
                reach = (end[2] if end else .85) * self.rng.uniform(.92, 1.18)
                reach *= 1 - .053 * level
                dry = level == 7 or (level == 6 and self.rng.random() < .43)
                if dry:
                    reach *= .72
                self.blade(root, angle, level, reach, tilt * self.rng.uniform(.81, 1.12), dry)

    def make_object(self):
        # Place the origin at the centre of the footprint, on the mud line.
        base = [p for p in self.xyz if p.z == 0]
        pivot = Vector((*[(min(p[i] for p in base) + max(p[i] for p in base)) / 2
                          for i in range(2)], 0))
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata([p - pivot for p in self.xyz], [], self.faces, shade_flat=False)
        mesh.update()
        assert not mesh.validate()
        hard = {tuple(sorted(e)) for e in self.creases}
        for edge in mesh.edges:
            if edge.key in hard:
                edge.use_edge_sharp = True
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", self.uv)
        color = mesh.color_attributes.new(name="Tint", type="BYTE_COLOR", domain="POINT")
        color.data.foreach_set("color", self.rgb)
        for title, tone, roughness in (("Waxed blades", (.105, .218, .050), .49),
                                       ("Flower and seed", (.180, .064, .021), .90)):
            surface = bpy.data.materials.new(title)
            surface.use_nodes = True
            surface.use_backface_culling = True
            surface.diffuse_color = (*tone, 1)
            tree = surface.node_tree
            shader = tree.nodes["Principled BSDF"]
            shader.inputs["Roughness"].default_value = roughness
            color_node = tree.nodes.new("ShaderNodeVertexColor")
            color_node.layer_name = color.name
            color_node.location = (-560, 220)
            tree.links.new(color_node.outputs["Color"], shader.inputs["Base Color"])
            mesh.materials.append(surface)
        mesh.polygons.foreach_set("material_index", self.material)
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        obj["asset_id"] = SLUG
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        bpy.context.view_layer.update()
        return obj


def studio(scene, plant):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1024, 1120
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(ROOT / "preview.png")
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -.47
    scene.world = bpy.data.worlds.new("Skylight")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs[0].default_value = (.51, .69, .84, 1)
    sky.inputs[1].default_value = .39
    bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 0, -.0001))
    floor = bpy.data.materials.new("Blue grey")
    floor.use_nodes = True
    bsdf = floor.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (.307, .382, .389, 1)
    bsdf.inputs["Roughness"].default_value = .87
    bpy.context.object.data.materials.append(floor)
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    eye = Vector((.98, -8, 1.76))
    rotation = (-eye).to_track_quat("-Z", "Y")
    camera.rotation_euler = rotation.to_euler()
    local = [rotation.inverted() @ p.co for p in plant.data.vertices]
    x, y = ([p[i] for p in local] for i in range(2))
    camera.location = eye + rotation @ Vector(((max(x) + min(x)) / 2, (max(y) + min(y)) / 2, 0))
    camera.data.ortho_scale = max(max(y) - min(y), (max(x) - min(x)) * 1120/1024) * 1.15
    for point, watts, radius, tint in (
        ((-3.1, -3.4, 4), 620, 2.8, (1, .84, .67)),
        ((1.7, 1.4, 2.9), 415, 1.8, (1, .92, .69)),
        ((2.4, -2, 2.1), 154, 3.5, (.66, .83, 1)),
    ):
        bpy.ops.object.light_add(type="AREA", location=point)
        lamp = bpy.context.object
        lamp.data.shape = "DISK"
        lamp.data.energy, lamp.data.size, lamp.data.color = watts, radius, tint
        lamp.rotation_euler = (Vector((0, 0, .91)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    reeds = Reeds()
    reeds.grow()
    obj = reeds.make_object()
    library, export = ROOT / f"library/{SLUG}.blend", ROOT / f"exports/{SLUG}.glb"
    for path in (library, export):
        path.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(export), use_selection=True, export_yup=True, export_extras=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": SLUG, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{SLUG}/library/{SLUG}.blend", "object": NAME},
        "glb": f"packs/{SLUG}/exports/{SLUG}.glb",
        "dimensions_m_xyz_blender": [round(d, 4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "VERTEX"
                view.region_3d.view_distance = 3.55
                view.region_3d.view_location.z = .97
                view.region_3d.view_rotation = Vector((-.98, 8, -1.76)).to_track_quat("-Z", "Y")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)
    studio(scene, obj)
    bpy.ops.wm.open_mainfile(filepath=str(library))
    # The default Shading workspace stores the local home folder in its File
    # Browser. Clear the old directory buffer before setting a relative path.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"/" * 128
                    space.params.directory = b"//"
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(ROOT / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)


if __name__ == "__main__":
    main()
