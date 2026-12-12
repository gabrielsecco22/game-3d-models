"""Generate one young, fruiting Cereus jamacaru using Blender 4.5 LTS."""
import json
from math import cos, exp, sin, sqrt, tau
from pathlib import Path
from random import Random

import bpy
from mathutils import Vector
from mathutils.geometry import interpolate_bezier

PACK = Path(__file__).resolve().parents[1]
LABEL = "Mandacaru"
DESCRIPTION = "Young Cereus jamacaru with six-ribbed stems, spine clusters and red fruit."
TAGS = ["caatinga", "brazil", "cactus", "vegetation", "Cereus jamacaru"]
RIBS = 6
RIB_STEPS = 6
SKIN, SPINES, FRUIT = range(3)
UP = Vector((0, 0, 1))


def mix(a, b, t):
    return Vector(a).lerp(Vector(b), max(0, min(1, t)))


def axes(direction):
    reference = UP if abs(direction.z) < .94 else Vector((1, 0, 0))
    side = direction.cross(reference).normalized()
    return side, direction.cross(side)


class Plant:
    def __init__(self):
        self.points = []
        self.colors = []
        self.faces = []
        self.coords = []
        self.slots = []
        self.rng = Random(1941)

    def vertex(self, point, color):
        self.points.append(point)
        self.colors.append((*color, 1))
        return len(self.points) - 1

    def face(self, indices, coords, slot):
        self.faces.append(indices)
        self.coords.extend(coords)
        self.slots.append(slot)

    def bridge(self, lower, upper, v0, v1, slot, u_range=(0, 1)):
        count = len(lower)
        step = (u_range[1] - u_range[0]) / count
        for i in range(count):
            j = (i + 1) % count
            u = u_range[0] + step * i
            self.face((lower[i], lower[j], upper[j], upper[i]),
                      [(u, v0), (u + step, v0), (u + step, v1), (u, v1)], slot)

    def cap(self, ring, center, slot, reverse=False):
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            a, b = tau * i / len(ring), tau * j / len(ring)
            indices = (ring[i], ring[j], center)
            uv = [(.5 + .48 * cos(a), .5 + .48 * sin(a)),
                  (.5 + .48 * cos(b), .5 + .48 * sin(b)), (.5, .5)]
            if reverse:
                indices = indices[::-1]
                uv.reverse()
            self.face(indices, uv, slot)

    def needle(self, base, direction, radius, tint):
        unit = direction.normalized()
        x, y = axes(unit)
        ring = []
        for i in range(3):
            angle = tau * i / 3
            rim = base + radius * (cos(angle) * x + sin(angle) * y)
            ring.append(self.vertex(rim, tint * .67))
        tip = self.vertex(base + direction, tint)
        # Reuse the ring UVs for every tiny spine to keep vertex buffers small.
        ring_uv = [(.5 + .48 * cos(tau * i / 3), .5 + .48 * sin(tau * i / 3))
                   for i in range(3)]
        self.face(ring[::-1], ring_uv[::-1], SPINES)
        self.cap(ring, tip, SPINES)

    def areole(self, origin, radial, tangent, maturity):
        # Dense, woolly cushions carry a longer central spine and short radial ones.
        side = tangent.cross(radial).normalized()
        tone = mix((.30, .22, .12), (.75, .49, .15), maturity)
        pad = []
        for i in range(5):
            angle = i * tau / 5
            place = origin + .0041 * cos(angle) * side + .005 * sin(angle) * tangent
            pad.append(self.vertex(place - .001 * radial, tone * .45))
        self.cap(pad, self.vertex(origin + .0035 * radial, tone), SPINES)
        self.cap(pad, self.vertex(origin - .004 * radial, tone), SPINES, reverse=True)
        hue = mix((.52, .45, .31), (.78, .47, .13), maturity)
        bias = self.rng.uniform(-.17, .32)
        extent = self.rng.uniform(.025, .051) * (1 - maturity * .34)
        self.needle(origin + radial * .0015, extent * (radial + bias * tangent), .0015, hue)
        phase = self.rng.uniform(0, tau)
        for i in range(5):
            angle = phase + i * tau / 5
            spoke = cos(angle) * side + sin(angle) * tangent
            direction = self.rng.uniform(.012, .024) * (spoke + .53 * radial)
            self.needle(origin + spoke * .0012 + radial * .0009, direction, .001, hue)

    def berry(self, origin, radial, size):
        axis = (radial + UP * .50).normalized()
        x, y = axes(axis)
        previous = []
        # A glossy, naked berry with a small desiccated flower remnant.
        for i, (length, radius) in enumerate((
            (-.009, .005), (.004, .014), (.022, .023), (.040, .0265),
            (.054, .023), (.066, .014), (.070, .006), (.069, .003),
        )):
            ring = []
            center = origin + axis * length * size
            tint = mix((.18, .018, .012), (.72, .022, .053), i / 3)
            if i > 5:
                tint *= .5
            for n in range(12):
                angle = n * tau / 12
                offset = size * radius * (cos(angle) * x + sin(angle) * y)
                ring.append(self.vertex(center + offset, tint))
            if previous:
                self.bridge(previous, ring, (i - 1) / 7, i / 7, FRUIT)
            else:
                self.cap(ring, self.vertex(center, tint), FRUIT, reverse=True)
            previous = ring
        self.cap(ring, self.vertex(center, tint), FRUIT)
        for n in range(6):
            offset = cos(n * tau / 6) * x + sin(n * tau / 6) * y
            self.needle(center, size * (.009 * axis + .005 * offset),
                        .0024, Vector((.15, .054, .012)))

    def stem(self, branch, path, radius, joints, berries):
        points = [Vector(p) for p in path]
        centers = []
        for start in range(0, len(points) - 1, 3):
            segment = points[start:start + 4]
            length = sum((b - a).length for a, b in zip(segment, segment[1:]))
            sample_count = max(8, round(length / .041))
            centers.extend(interpolate_bezier(*segment, sample_count + 1)[:-1])
        centers.append(points[-1])
        tip_axis = (points[-1] - points[-2]).normalized()
        distances = [0]
        for center, following in zip(centers, centers[1:]):
            distances.append(distances[-1] + (following - center).length)
        body_length = distances[-1]
        # Short, rounded growing tip with closely spaced rings.
        for fraction in (.31, .59, .80, .94, .99):
            centers.append(points[-1] + tip_axis * (radius * fraction))
            distances.append(body_length + radius * fraction)
        section_size = RIBS * RIB_STEPS
        previous = []
        fruit_rows = {(int(i * (len(centers) - 6)), rib): size for i, rib, size in berries}
        side = Vector((1, 0, 0))
        phase = .17 + .31 * branch
        uv_band = (branch / 5 + .004, (branch + 1) / 5 - .004)
        for i, center in enumerate(centers):
            start = centers[max(0, i - 1)]
            end = centers[min(i + 1, len(centers) - 1)]
            tangent = UP if not branch and not i else (end - start).normalized()
            # Parallel transport prevents abrupt twists where a branch turns upward.
            side = (side - side.dot(tangent) * tangent).normalized()
            other = tangent.cross(side)
            distance = distances[i]
            progress = distance / body_length
            crown = max(0, (distance - body_length) / radius)
            joint = sum(exp(-((progress - stop) / .025) ** 2) for stop in joints)
            swell = 1 + .025 * sin(11 * distance + phase) - .17 * joint
            cork = max(0, 1 - distance / .74) if branch == 0 else 0
            if branch == 0:
                swell += .33 * cork
            else:
                swell *= .70 + .30 * min(1, distance / .24)
            taper = (1 - progress * .07) * sqrt(max(0, 1 - crown ** 2))
            ring = []
            for n in range(section_size):
                angle = tau * n / section_size + phase + .07 * sin(3 * distance + phase)
                radial = side * cos(angle) + other * sin(angle)
                ridge = ((1 + cos(tau * n / RIB_STEPS)) * .5) ** 1.25
                depth = .33 * (1 - cork * .87) * (1 - crown * .7)
                scale = 1 - depth * (1 - ridge) + .015 * sin(3 * angle + 2 * distance)
                position = center + radial * radius * scale * taper * swell
                tint = mix((.010, .065, .038), (.076, .245, .117), ridge ** .58)
                young = max(0, (progress - .86) / .19)
                tint = mix(tint, (.30, .42, .093), .62 * young)
                tint = mix(tint, (.156, .094, .046), cork * 1.4)
                tint *= self.rng.uniform(.91, 1.09) * (1 - .26 * joint)
                ring.append(self.vertex(position, tint))
                if n % RIB_STEPS or i == 0 or crown > .32:
                    continue
                if (branch and distance < .115) or (not branch and distance < .38):
                    continue
                fruit_size = fruit_rows.get((i, n // RIB_STEPS))
                if fruit_size:
                    self.berry(position, radial, fruit_size)
                else:
                    self.areole(position, radial, tangent, min(1, young))
            if previous:
                self.bridge(previous, ring, distances[i - 1] / distances[-1],
                            distance / distances[-1], SKIN, uv_band)
            else:
                self.cap(ring, self.vertex(center, tint), SKIN, reverse=True)
            previous = ring
        top = self.vertex(points[-1] + tip_axis * radius, (.27, .36, .08))
        self.cap(ring, top, SKIN)

    def build(self):
        self.stem(0, [
            (0, 0, 0), (0, 0, .37), (.022, .04, .76), (-.023, .018, 1.25),
            (-.062, -.015, 1.72), (.052, 0, 2.28), (.066, .023, 2.88),
        ], .114, (.43, .70), [(.90, 5, 1.15), (.83, 3, 1.06)])
        self.stem(1, [
            (-.01, 0, .74), (-.36, -.063, .94), (-.57, -.12, 1.08), (-.615, -.12, 1.41),
            (-.652, -.12, 1.70), (-.66, -.18, 2.05), (-.68, -.16, 2.36),
        ], .092, (.53,), [(.84, 3, 1.07), (.75, 4, .91)])
        self.stem(2, [
            (-.02, 0, 1.23), (.28, -.075, 1.38), (.51, -.185, 1.57), (.55, -.182, 1.91),
            (.60, -.18, 2.22), (.54, -.13, 2.38), (.60, -.10, 2.61),
        ], .086, (.64,), [(.86, 4, .97)])
        self.stem(3, [
            (-.56, -.12, 1.24), (-.85, -.095, 1.38), (-.99, .056, 1.53), (-1.02, .076, 1.95),
        ], .071, (), [])
        self.stem(4, [
            (.508, -.16, 1.74), (.674, -.40, 1.77), (.888, -.45, 1.87), (.924, -.45, 2.20),
        ], .062, (), [])

    def object(self):
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata(self.points, [], self.faces, shade_flat=False)
        mesh.update()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", [channel for pair in self.coords for channel in pair])
        colors = mesh.color_attributes.new(name="Pigment", type="BYTE_COLOR", domain="POINT")
        colors.data.foreach_set("color", [channel for color in self.colors for channel in color])
        for name, tint, roughness in (
            ("Glaucous epidermis", (.065, .23, .123), .57),
            ("Areoles and spines", (.53, .34, .17), .76),
            ("Ripe berry", (.61, .02, .04), .32),
        ):
            material = bpy.data.materials.new(name)
            material.use_nodes = True
            material.diffuse_color = (*tint, 1)
            nodes = material.node_tree.nodes
            shader = nodes.get("Principled BSDF")
            shader.inputs["Roughness"].default_value = roughness
            pigment = nodes.new("ShaderNodeVertexColor")
            pigment.layer_name = colors.name
            pigment.location = (-550, 260)
            material.node_tree.links.new(pigment.outputs["Color"], shader.inputs["Base Color"])
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", self.slots)
        mesh.polygons.foreach_set("use_smooth", [True] * len(self.slots))
        mesh.update()
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        obj["asset_id"] = "mandacaru"
        bpy.context.view_layer.update()
        return obj


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 960
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.filepath = str(PACK / "preview.png")
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs[0].default_value = (.50, .65, .8, 1)
    background.inputs[1].default_value = .30
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.0001))
    ground = bpy.data.materials.new("Sand")
    ground.use_nodes = True
    shader = ground.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (.55, .37, .23, 1)
    shader.inputs["Roughness"].default_value = .94
    bpy.context.object.data.materials.append(ground)

    def aim(obj, target):
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(.65, -10, 3.68))
    camera = bpy.context.object
    aim(camera, (-.12, 0, 1.49))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 3.52
    scene.camera = camera
    for position, power, size, color in (
        ((-3.5, -2, 5), 515, 1.65, (1, .82, .58)),
        ((3.5, .9, 4.3), 595, 2.0, (1, .89, .65)),
        ((2, -4.2, 2.8), 133, 3.8, (.69, .86, 1)),
    ):
        bpy.ops.object.light_add(type="AREA", location=position)
        light = bpy.context.object
        light.data.energy = power
        light.data.color = color
        light.data.shape = "DISK"
        light.data.size = size
        aim(light, (0, 0, 1.1))
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    plant = Plant()
    plant.build()
    obj = plant.object()
    library = PACK / "library/mandacaru.blend"
    export = PACK / "exports/mandacaru.glb"
    for path in (library, export):
        path.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(export), use_selection=True,
                              export_extras=True, export_yup=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": "mandacaru", "kind": "mesh", "label": LABEL,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": "packs/mandacaru/library/mandacaru.blend", "object": LABEL},
        "glb": "packs/mandacaru/exports/mandacaru.glb",
        "dimensions_m_xyz_blender": [round(x, 4) for x in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "VERTEX"
                space.region_3d.view_distance = 5
                space.region_3d.view_location.z = 1.5
                space.region_3d.view_rotation = (Vector((0, 0, 1.5)) -
                                                 Vector((2, -10, 3.6))).to_track_quat("-Z", "Y")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)
    studio(scene)
    # Keep the studio out of the library and embed the render in the Asset Browser.
    bpy.ops.wm.open_mainfile(filepath=str(library))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PACK / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)


if __name__ == "__main__":
    main()
