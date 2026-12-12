"""Build and render a late-summer pampas grass clump in Blender 4.5 LTS."""
import json
from math import cos, pi, sin, sqrt, tau
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector


ROOT = Path(__file__).resolve().parents[1]
ID = "pampa-tussock"
NAME = "Pampas Grass Tussock"
DESCRIPTION = ("A tuft of Cortaderia selloana with arching blue-green blades, "
               "a straw skirt and wind-swept ivory plumes.")
TAGS = ["pampa", "brazil", "grass", "vegetation", "Cortaderia selloana"]
BLEND = ROOT / "library" / (ID + ".blend")
GLB = ROOT / "exports" / (ID + ".glb")
PREVIEW = ROOT / "preview.png"
UP = Vector((0, 0, 1))
BREEZE = Vector((.92, .39, 0))
GOLDEN = pi * (3 - sqrt(5))


def radial(angle):
    return Vector((cos(angle), sin(angle), 0))


def mix(a, b, t):
    return Vector(a).lerp(Vector(b), max(0, min(1, t)))


def feather(image, rng):
    """Paint one branched spray. Leave straw pigment under transparent pixels for mipmaps."""
    image[:] = [249, 240, 226, 0]

    def stroke(start, end, bow, width, light, phase):
        x, y = start
        dx, dy = end[0] - x, end[1] - y
        rows = np.arange(int(y), int(end[1]))
        t = (rows - y) / dy
        line = x + t * dx + 4 * t * (1 - t) * bow
        line += np.sin(t * 10 + phase) * 1.4 + np.sin(t * 27) * .55
        half = width * (.44 + .82 * np.sin(t * 2.96)) * (1 - t ** 5)
        extent = int(width * 1.4 + 1)
        columns = line.astype(int)[:, None] + np.arange(-extent, extent + 1)
        alpha = np.clip(.5 + half[:, None] - abs(columns - line[:, None]), 0, 1)
        mask = (alpha > 0) & (columns > 7) & (columns < 248)
        yy = np.broadcast_to(rows[:, None], columns.shape)[mask]
        xx = columns[mask]
        value = np.maximum(image[yy, xx, 3], alpha[mask] * 255)
        pigment = np.array([245, 228, 206]) * light
        image[yy, xx, :3] = np.clip(pigment + 18 * t[mask.nonzero()[0], None], 0, 255)
        image[yy, xx, 3] = value

    bend = rng.uniform(-20, 20)
    stroke((128, 0), (128, 930), bend, 4, .76, 0)
    # A curved rachis bears clusters of finer, asymmetrically spreading hairs.
    for i in range(24):
        t = i / 26
        root = (128 + 4 * bend * t * (1 - t), 866 * t)
        spread = (1 if i % 2 else -1) * (1 - t ** 2)
        height = min(960 - root[1], rng.uniform(150, 327))
        reach = spread * rng.uniform(22, 78)
        end = (root[0] + reach, root[1] + height)
        stroke(root, end, spread * 7, 2.6, rng.uniform(.74, .86), i)
        for _ in range(10):
            s = rng.random() * .89
            start = (root[0] + reach * s + spread * 28 * s * (1 - s), root[1] + s * height)
            y = min(1008, start[1] + rng.uniform(65, 250))
            x = start[0] + spread * rng.uniform(-21, 51) + rng.uniform(-18, 18)
            end = (max(16, min(240, x)), y)
            stroke(start, end, rng.uniform(-9, 9), rng.uniform(.55, 1.55),
                   rng.uniform(.78, 1.06), rng.uniform(0, tau))


def packed_atlas():
    """One RGBA atlas for foliage, culms and the three alternate plume sprays."""
    pixels = np.full((1024, 1024, 4), 255, dtype=np.uint8)
    rng = Random(910)
    for x in (256, 512, 768):
        feather(pixels[:, x:x + 256], rng)
    y, x = np.mgrid[0:1024, 0:256]
    veins = x + .42 * np.sin(y * .026) + .61 * np.cos(y * .011 + x * .2)
    ridge = 37 * np.exp(-((x - 128) / 7) ** 2) + 20 * (abs(x - 128) / 116) ** 6
    value = 222 + ridge + 7 * np.cos(veins * .34) + 8 * np.sin(veins * 1.52)
    value += 4 * np.cos(veins * 2.57) + 6 * np.sin(y * .034 + x * .037)
    pixels[:, :256, :3] = np.clip(value, 0, 255).astype(np.uint8)[:, :, None]

    def chunk(tag, content):
        return (struct.pack(">I", len(content)) + tag + content
                + struct.pack(">I", zlib.crc32(tag + content)))

    header = struct.pack(">IIBBBBB", 1024, 1024, 8, 6, 0, 0, 0)
    scanlines = b"".join(b"\0" + row.tobytes() for row in pixels[::-1])
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(scanlines, 9)) + chunk(b"IEND", b""))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "Pampas fibers.png"
        path.write_bytes(png)
        image = bpy.data.images.load(str(path))
        image.pack()
        image.filepath_raw = "//" + path.name
        image.packed_files[0].filepath = image.filepath_raw
    return image


def material():
    mat = bpy.data.materials.new("Pampas • blade and silk")
    mat.use_nodes = True
    mat.diffuse_color = (.26, .33, .12, 1)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = .72
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = packed_atlas()
    tex.location = (-825, 225)
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = "Tint"
    color.location = (-820, 430)
    combine = nodes.new("ShaderNodeMix")
    combine.data_type = "RGBA"
    combine.blend_type = "MULTIPLY"
    combine.inputs[0].default_value = 1
    combine.location = (-460, 360)
    link(color.outputs["Color"], combine.inputs[6])
    link(tex.outputs["Color"], combine.inputs[7])
    link(combine.outputs[2], bsdf.inputs["Base Color"])
    cut = nodes.new("ShaderNodeMath")
    cut.operation = "GREATER_THAN"
    cut.inputs[1].default_value = .36
    cut.location = (-460, 65)
    link(tex.outputs["Alpha"], cut.inputs[0])
    link(cut.outputs[0], bsdf.inputs["Alpha"])
    return mat


class Grass:
    def __init__(self):
        self.rng = Random(551936)
        self.positions = []
        self.tints = []
        self.uv = []
        self.faces = []

    def point(self, position, tint, u, v):
        index = len(self.positions)
        position.z = max(0, position.z)
        self.positions.append(position)
        self.tints.append((*tint, 1))
        self.uv.append((u, v))
        return index

    def strip(self, lower, upper):
        for i in range(len(lower) - 1):
            if len(upper) == 1:
                self.faces.append((lower[i], lower[i+1], upper[0]))
            else:
                self.faces.append((lower[i], lower[i+1], upper[i+1], upper[i]))

    def blade(self, base, angle, length, incline, arc, dry, width, folded):
        rand = self.rng.uniform
        # Integrate the tangent to keep the free end supple and avoid stretching the tip.
        along = radial(angle)
        cross = UP.cross(along)
        roll, twist = rand(-.68, .68), rand(-1.82, 1.82)
        flex = rand(.87, 1.67)
        curl = rand(-.28, .28)
        wind = rand(.013, .098)
        steps = (11 if folded else 8) + round(arc * 2.1)
        live = mix((.058, .208, .125), (.325, .394, .09), self.rng.random() ** 1.65)
        straw = mix((.26, .14, .055), (.70, .49, .185), self.rng.random())
        pigment = mix(live, straw, dry)
        previous = []
        center = base.copy()
        for i in range(steps + 1):
            t = i / steps
            a = incline + arc * t ** flex
            tangent = UP * cos(a) + along * sin(a)
            tangent += cross * curl * sin(t * pi * 1.37) + BREEZE * wind * t
            tangent.normalize()
            if i:
                center += (last + tangent).normalized() * (length / steps)
                center.z = max(.014, center.z)
            last = tangent
            shade = .33 + .74 * min(1, center.z / .44)
            color = mix(pigment, straw, max(0, (t - .76) * 3.6)) * shade
            if i == steps:
                row = [self.point(center, color, .125, .985)]
            else:
                normal = cross.cross(tangent).normalized()
                tilt = roll + twist * t ** 1.62
                side = tangent.cross(normal) * cos(tilt) + normal * sin(tilt)
                depth = tangent.cross(side)
                half = .5 * width * (1 - t ** 2.18)
                row = [self.point(center - half * side, color, .012, .015 + .97 * t)]
                if folded:
                    row.append(self.point(center + .33 * half * depth, color * 1.24,
                                          .125, .015 + .97 * t))
                row.append(self.point(center + half * side, color * .87, .238, .015 + .97 * t))
            self.strip(previous, row)
            previous = row

    def tuft(self):
        rand = self.rng.uniform
        # Young inner blades stand high. Older outer leaves fall into an uneven dry skirt.
        for index in range(88):
            angle = GOLDEN * index + rand(-.17, .17)
            radius = sqrt((index + .5) / 88)
            base = radial(angle) * radius * .246
            for blade in range(5):
                age = min(1, max(0, radius + rand(-.24, .18)))
                heading = angle + rand(-.69, .69)
                length = rand(1.12, 1.82) * (1 - .48 * age ** 4)
                arc = rand(.43, .93) + age ** 1.6 * 2.38
                dry = max(0, age - .68) * rand(.4, 3.55)
                folded = blade < 2
                width = rand(.021, .033) if folded else rand(.011, .022)
                self.blade(base + radial(heading) * blade * .006, heading, length,
                           rand(.04, .25) + .18 * age, arc, dry, width, folded)

    def culm(self, path):
        previous = []
        for index, center in enumerate(path):
            t = index / (len(path) - 1)
            row = []
            for k in range(6):
                angle = tau * k / 5
                pos = center + radial(angle) * (.0094 - t * .0068)
                tint = mix((.07, .096, .027), (.68, .455, .159), min(1, t * 1.33))
                row.append(self.point(pos, tint, .015 + k * .044, .01 + t * .98))
            self.strip(previous, row)
            previous = row

    def plume(self, x, y, z, length, bend):
        rand = self.rng.uniform
        offset = Vector((x, y, 0))
        foot = .21 * offset
        axis = (offset - foot + z * UP)
        sweep = BREEZE * bend
        stem = [foot + axis * (i / 6) - sweep * sin(pi * i / 6) * .30 for i in range(7)]

        def rachis(t):
            return stem[-1] + axis.normalized() * length * t + sweep * (.30 * t + .7 * t * t)

        self.culm(stem + [rachis(i / 4) for i in range(1, 5)])
        phase = rand(0, tau)
        wash = mix((.97, .77, .64), (.97, .97, .91), self.rng.random())
        for i in range(63):
            t = (i + self.rng.random()) / 63
            angle = phase + GOLDEN * i + rand(-.26, .26)
            branch = radial(angle)
            scale = 1 - t ** 1.38
            spread = length * rand(.085, .195) * scale
            height = (.13 + .136 * scale) * rand(.64, 1.23)
            width = rand(.11, .16) * length * (.52 + .53 * scale)
            start = rachis(t)
            end = rachis(t + height) + branch * spread
            axis_branch = (end - start).normalized()
            cross = axis_branch.cross(branch).normalized()
            tilt = rand(-1.16, 1.16)
            across = cos(tilt) * cross + sin(tilt) * axis_branch.cross(cross)
            u = .375 + .25 * self.rng.randrange(3)
            tint = wash * rand(.86, 1.01)
            previous = []
            for s in (0, .46, 1):
                center = start.lerp(end, s) + branch * (sin(s * pi) * spread * .135)
                side = (across + .19 * s * branch).normalized()
                pigment = mix((.36, .19, .069), tint, .37 + 1.10 * s + .25 * t)
                row = [self.point(center + sign * width * .5 * side, pigment,
                                  u + sign * .116, .004 + .993 * s) for sign in (-1, 1)]
                self.strip(previous, row)
                previous = row

    def create(self):
        self.tuft()
        # Each record gives the attachment of the panicle, its length and wind deflection.
        for spec in [
            (-.78, .14, 1.29, .415, .105), (-.54, -.27, 1.69, .49, .148),
            (-.34, .43, 1.56, .45, .15), (-.20, -.08, 1.94, .51, .135),
            (.01, -.50, 1.45, .44, .113), (.12, .26, 2.09, .49, .21),
            (.29, -.18, 1.76, .51, .143), (.46, .53, 1.41, .44, .079),
            (.62, -.04, 1.68, .43, .165), (.74, -.37, 1.24, .42, .113),
            (-.60, .67, 1.38, .37, .085),
        ]:
            self.plume(*spec)
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(self.positions, [], self.faces, shade_flat=False)
        mesh.update()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", [c for loop in mesh.loops for c in self.uv[loop.vertex_index]])
        tint = mesh.color_attributes.new(name="Tint", type="BYTE_COLOR", domain="POINT")
        tint.data.foreach_set("color", [c for rgba in self.tints for c in rgba])
        mesh.materials.append(material())
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        obj["asset_id"] = ID
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        bpy.context.view_layer.update()
        return obj


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 32
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.filepath = str(PREVIEW)
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (.53, .68, .88, 1)
    background.inputs[1].default_value = .43
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.0001))
    ground = bpy.data.materials.new("Slate")
    ground.use_nodes = True
    shader = ground.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.076, .128, .159, 1)
    shader.inputs["Roughness"].default_value = .96
    bpy.context.object.data.materials.append(ground)

    def aim(obj):
        obj.rotation_euler = (Vector((0, 0, 1.25)) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(-.6, -9, 3.22))
    scene.camera = bpy.context.object
    aim(scene.camera)
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 3.32
    for location, power, size, color in (
        ((-3.5, -3.3, 4.5), 615, 2.6, (1, .85, .67)),
        ((1.9, 2.2, 3.8), 835, 2.3, (1, .79, .56)),
        ((2.5, -3.5, 2.4), 245, 2.8, (.72, .86, 1)),
    ):
        bpy.ops.object.light_add(type="AREA", location=location)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.shape = "DISK"
        lamp.data.size = size
        lamp.data.color = color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    obj = Grass().create()
    for path in (BLEND, GLB):
        path.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True,
                              export_extras=True, export_yup=True, export_all_vertex_colors=False)
    obj.data.calc_loop_triangles()
    entry = {
        "id": ID, "kind": "mesh", "label": NAME,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(axis, 4) for axis in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "VERTEX"
                space.region_3d.view_distance = 5
                space.region_3d.view_location.z = 1.25
                space.region_3d.view_rotation = Vector((.6, 9, -1.97)).to_track_quat("-Z", "Y")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
