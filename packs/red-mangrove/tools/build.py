"""Build an original red mangrove for Blender 4.5 LTS. Run in background mode."""
from math import cos, sin, radians, tau
from pathlib import Path
from random import Random
import json

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ID = "red-mangrove"
LABEL = "Red Mangrove"
DESCRIPTION = "Young Rhizophora mangle with branching stilt roots, paired leaves and hanging propagules."
TAGS = ["mangrove", "coast", "estuary", "brazil", "vegetation", "Rhizophora mangle"]
UP = Vector((0, 0, 1))
BARK, CANOPY = 0, 1


def bearing(angle):
    return Vector((cos(angle), sin(angle), 0))


def ramp(a, b, t):
    return Vector(a).lerp(Vector(b), max(0, min(1, t)))


def texture(name, values):
    """Pack a freshly painted sRGB image. Blender ships with NumPy."""
    height, width = values.shape[:2]
    pixels = np.ones((height, width, 4), dtype=np.float32)
    pixels[:, :, :3] = np.clip(values, 0, 1)
    image = bpy.data.images.new(name, width=width, height=height, alpha=False)
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.pack()
    return image


def bark_map():
    """Periodic value noise with finer longitudinal grooves and lenticels."""
    rng = np.random.default_rng(28291)
    y, x = np.mgrid[0:512, 0:512] / 512

    def grain(w, h, u, v):
        grid = rng.random((h, w))
        a, b = (u * w) % w, (v * h) % h
        i, j = a.astype(int) % w, b.astype(int) % h
        p, q = a % 1, b % 1
        p, q = p*p*(3-2*p), q*q*(3-2*q)
        def row(k):
            return (1-p) * grid[k, i] + p * grid[k, (i+1) % w]
        return (1-q)*row(j) + q*row((j+1) % h)

    stripe = x + .034 * grain(9, 5, x, y) + .012 * grain(39, 21, x, y)
    coarse = grain(21, 8, stripe, y)
    ridges = grain(94, 25, stripe, y)
    grooves = np.clip((.27 - ridges) * 5, 0, 1)
    rough = grain(210, 84, stripe, y)
    pores = grain(98, 202, stripe, y)
    patches = grain(33, 36, x, y) + .35 * grain(99, 103, x, y)
    lichen = np.clip(7 * (patches - .99), 0, 1)
    value = (.51 + .27*coarse + .18*ridges + .18*rough - .27*grooves
             + .11*rng.random(x.shape) + .21*np.clip(8*(pores-.82), 0, 1))
    return texture("Salt weathered grain", np.dstack((
        value + .08*lichen, value + .15*lichen, value + .18*lichen)))


def leaf_map():
    y, x = np.mgrid[0:256, 0:128]
    v = (y+.5)/256
    u = (x+.5)/64 - 1
    rng = np.random.default_rng(1900)
    vein_phase = 13*v - 3.3*abs(u)**1.35 + .3*u
    branches = np.exp(-((vein_phase - np.round(vein_phase))/.065)**2)
    midrib = np.exp(-(u/(.04-.026*v))**2)
    freckles = np.where(rng.random(x.shape) < .006, .23, 0)
    value = .84 + .07*np.cos(vein_phase*tau) * (1-abs(u))**2
    value += .08*branches - freckles + .045*rng.random(x.shape)
    return texture("Leaf veins", np.dstack((
        value + .24*midrib, value + .17*midrib, value - .10*midrib)))


def surface(name, roughness, color, image):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    graph = mat.node_tree
    bsdf = graph.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    tint = graph.nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "Tint"
    tint.location = (-830, 330)
    grain = graph.nodes.new("ShaderNodeTexImage")
    grain.image = image
    grain.location = (-830, 120)
    multiply = graph.nodes.new("ShaderNodeMix")
    multiply.data_type = "RGBA"
    multiply.blend_type = "MULTIPLY"
    multiply.location = (-460, 300)
    multiply.inputs[0].default_value = 1.0
    graph.links.new(tint.outputs["Color"], multiply.inputs[6])
    graph.links.new(grain.outputs["Color"], multiply.inputs[7])
    graph.links.new(multiply.outputs[2], bsdf.inputs["Base Color"])
    return mat


def subdivide(knots, steps):
    """Interpolate position and radius together, passing through branch junctions."""
    result = []
    for i, a in enumerate(knots[:-1]):
        b = knots[i+1]
        m = (b - knots[i-1]) / 2 if i else b-a
        n = (knots[i+2] - a) / 2 if i+2 < len(knots) else b-a
        for j in range(steps):
            t = j / steps
            blend = t*t*(3-2*t)
            result.append(a*(1-blend) + b*blend + m*t*(1-t)**2 - n*t*t*(1-t))
    return result + knots[-1:]


class Tree:
    def __init__(self):
        self.rng = Random(45471)
        self.shape = Random(5471)
        self.points, self.colors, self.faces, self.uvs, self.slots = [], [], [], [], []

    def point(self, p, tint):
        self.points.append(p)
        self.colors.append((*tint, 1))
        return len(self.points) - 1

    def face(self, indices, coords, slot=BARK):
        self.faces.append(indices)
        self.uvs.extend(coords)
        self.slots.append(slot)

    def tube(self, path, widths, sides, steps=1, colors=None, foot=False):
        centers = subdivide(path, steps)
        radii = subdivide(widths, steps)
        # Slight changes of direction and swollen joints break up straight segments.
        if not colors:
            for k in range(1, len(centers)-1):
                gap = min((centers[k]-centers[k-1]).length, (centers[k+1]-centers[k]).length)
                ripple = min(gap*.119, radii[k]*.43)
                centers[k] += bearing(self.shape.uniform(0, tau))*ripple
                radii[k] *= self.shape.uniform(.95, 1.1)
            if foot:
                radii[1] *= 1.13
                radii[-2] *= .91
        if colors:
            tints = subdivide([Vector(c) for c in colors], steps)
        rand = self.rng.uniform
        axis = bearing(rand(0, tau))
        phase = rand(0, tau)
        last = []
        y = rand(0, 1)
        scale = max(.14, min(.6, tau * sum(widths)/len(widths)))
        cap_uv = [(.5+.46*cos(tau*i/sides), .5+.46*sin(tau*i/sides)) for i in range(sides)]
        for k, (p, radius) in enumerate(zip(centers, radii)):
            before = centers[max(k-1, 0)]
            after = centers[min(k+1, len(centers)-1)]
            tangent = (after - before).normalized()
            if foot and k == len(centers)-1:
                tangent = -UP
            if abs(tangent.dot(axis)) > .985:
                axis = UP if abs(tangent.z) < .8 else bearing(0)
            axis = (axis - tangent * axis.dot(tangent)).normalized()
            side = tangent.cross(axis)
            ring = []
            distance = (p-before).length
            new_y = y + distance/scale
            for i in range(sides):
                a = tau*i / sides
                ridge = sin(3*a + phase + .76*new_y) + .45*sin(5*a - .4*new_y)
                offset = radius*(1+.059*ridge) * (axis*cos(a) + side*sin(a))
                v = p + offset
                if colors:
                    tint = tints[k]
                else:
                    # The dark waterline wraps continuously around adjacent roots.
                    tint = ramp((.324, .091, .031), (.205, .125, .084), (v.z-.35)*1.63)
                    tint = ramp((.059, .037, .023), tint, (v.z-.16)*4.3)
                    tint = ramp(tint, (.268, .164, .091), (v.z-1.4)*.8)
                ring.append(self.point(v, tint * (1 + .115*ridge)*rand(.88, 1.09)))
            if last:
                for i in range(sides):
                    j, a, b = (i+1) % sides, i/sides, (i+1)/sides
                    self.face([last[i], last[j], ring[j], ring[i]],
                              [(a, y), (b, y), (b, new_y), (a, new_y)])
            else:
                self.face(ring[::-1], cap_uv[::-1])
            last, y = ring, new_y
        self.face(last, cap_uv)

    def root(self, start, angle, length, radius, forks):
        rand = self.rng.uniform
        outward, cross = bearing(angle), bearing(angle+tau/4)
        drift = rand(-.32, .32) * length
        lean = self.shape.uniform(-.19, .14)
        bend_height = self.shape.uniform(-.22, .16)
        path = [start]
        # Arch out from the trunk, elbow, then turn down into the sediment.
        for reach, height, bend in ((.30, .915, -.31), (.61, .76, .20),
                                    (.816, .48, .55), (.927, .21, .92), (1, 0, 1)):
            p = start + length*(reach + lean*sin(reach*3.14159))*outward
            p += cross*(drift*bend + rand(-.049, .049))
            p.z = (height + bend_height*sin(3.14159*height)) * start.z
            path.append(p)
        self.tube(path, [radius*r for r in (1.18, .84, .71, .57, .46, .55)],
                  10, steps=2, foot=True)
        first = self.rng.choice([-1, 1])
        for f in range(forks):
            side = first if f == 0 else -first
            base = path[f+2]
            direction = bearing(angle + side*rand(.62, 1.59))
            span = rand(.47, .9) * min(length, base.z * 1.3)
            knot = base + direction*span*.54 - UP * base.z*.25
            knee = base + direction*span*.87 - UP * base.z*.64 + cross*rand(-.055, .065)
            end = base + direction*span - UP * base.z
            self.tube([base, knot, knee, end], [radius*r for r in (.68, .46, .32, .42)],
                      7, steps=2, foot=True)
            if self.rng.random() < .59:
                lean = bearing(angle - side*rand(-.4, 1.2)) * rand(.11, .24)
                self.tube([knee, knee + lean*.68 - UP*knee.z*.42, end + lean],
                          [radius*r for r in (.33, .205, .19)], 5, steps=2, foot=True)

    def roots(self):
        # A suspended base built into the upper root junctions.
        for deg, h, length, radius, count in (
            (13, 1.05, 1.27, .069, 2), (47, .71, .78, .075, 1),
            (78, 1.37, 1.09, .056, 2), (118, .85, 1.03, .074, 1),
            (154, 1.18, 1.49, .062, 2), (184, .68, 1.03, .079, 2),
            (215, .86, .82, .061, 1), (250, .69, .91, .071, 1),
            (282, 1.05, 1.13, .06, 2), (320, .73, 1.13, .072, 1),
            (343, 1.35, 1.32, .064, 1),
        ):
            self.root(Vector((.09*(h-.77), .014, h)), radians(deg), length, radius, count)
        self.root(Vector((-.40, -.105, 1.64)), radians(218), 1.03, .043, 1)

    def leaf(self, base, azimuth, length, slope, hue):
        rand = self.rng.uniform
        direction = bearing(azimuth)
        normal = bearing(azimuth+tau/4)
        forward = (direction + UP*slope).normalized()
        right = (UP - direction*slope).normalized()
        curl = rand(.083, .185)
        twist, tilt = rand(-.36, .36), rand(-.36, .36)
        bow = rand(-.108, .108)
        width = length * rand(.202, .266)
        start = self.point(base, ramp(hue, (.48, .33, .04), .36))
        # Three rows form the folded blade. UVs align the midrib on every leaf.
        for j, (t, scale) in enumerate(((.27, .685), (.60, 1), (.86, .72))):
            center = base + length*(forward*t + right*curl*4*t*(1-t) + normal*bow*t*t)
            roll = tilt + twist*t
            lateral = normal*cos(roll) + right*sin(roll)
            depth = right*cos(roll) - normal*sin(roll)
            row, uv = [], []
            for side in (-1, 0, 1):
                p = center + width*scale*(side*lateral - .17*abs(side)*depth)
                shade = .86 + .25*t if side else 1.1+.17*t
                row.append(self.point(p, hue*shade))
                uv.append((.5 + .46 * side*scale, t))
            for i in (0, 1):
                if j == 0:
                    self.face([start, row[i], row[i+1]], [(.5, 0), uv[i], uv[i+1]], CANOPY)
                else:
                    self.face([prev[i], row[i], row[i+1], prev[i+1]],
                              [old_uv[i], uv[i], uv[i+1], old_uv[i+1]], CANOPY)
            prev, old_uv = row, uv
        end = self.point(base + length*(forward + normal*bow), hue*1.05)
        for i in (0, 1):
            self.face([row[i], end, row[i+1]], [uv[i], (.5, 1), uv[i+1]], CANOPY)

    def propagule(self, base):
        drift = bearing(self.rng.uniform(0, tau)) * self.rng.uniform(.023, .067)
        length = self.rng.uniform(.22, .36)
        path = [base - UP*h*length + drift*d for h, d in (
            (0, 0), (.06, .25), (.16, .46), (.21, .5), (.26, .55),
            (.64, .78), (.91, 1), (1, 1.06))]
        self.tube(path, [.003, .011, .013, .009, .0065, .009, .011, .004], 6,
                  colors=[(.22, .13, .03), (.39, .18, .04), (.47, .22, .043),
                          (.69, .49, .09), (.22, .32, .053), (.14, .245, .035),
                          (.29, .17, .036), (.42, .076, .031)])

    def shoot(self, base, tip, fruit):
        rand = self.rng.uniform
        lift = UP*rand(.112, .165)
        lift += (tip-base).xy.to_3d() * self.shape.uniform(.08, .47)
        lift += bearing(self.shape.uniform(0, tau))*self.shape.uniform(.008, .056)
        kink = tip - lift - (tip-base)*.095
        self.tube([base, kink, tip], [.0086, .0052, .0038], 4,
                  colors=[(.24, .149, .076), (.27, .22, .078), (.39, .32, .062)])
        if fruit:
            self.propagule(kink)
        heading = rand(0, tau)
        size = rand(.159, .205)
        sun = rand(-.19, .42) + .46*(tip.z-2.34)
        for i in range(5):
            age = i/4
            node = kink.lerp(tip, age)
            azimuth = heading + i*1.54 + rand(-.28, .28)
            rise = -.48 + age*1.05 + rand(-.23, .23)
            for a in (azimuth, azimuth + tau/2):
                hue = ramp((.015, .091, .036), (.119, .315, .043),
                           sun + .24*age + rand(-.31, .21))
                hue = ramp(hue, (.295, .468, .055), max(0, age-.73)*rand(.1, 1.83))
                if i <= 1 and rand(0, 1) < .035:
                    hue = Vector((.63, .36, .037))
                self.leaf(node, a, size * (1-.24*age**4)*rand(.88, 1.13),
                          rise + rand(-.22, .21), hue * rand(.76, 1.13))
        # A pair of young leaves remains enclosed by a warm, narrow stipule.
        bud = tip + UP * rand(.032, .064) + bearing(heading)*.012
        self.tube([tip, bud], [.0057, .001], 3, colors=[(.57, .24, .052), (.73, .49, .10)])

    def limb(self, path, radius, spread, count):
        rand = self.rng.uniform
        self.tube(path, [radius*r for r in (1.05, .8, .55, .34, .17)], 8, steps=2)
        for i in range(count):
            start = path[2 if i < 2 else 3 if i < 4 else 4]
            azimuth = (1 if i % 2 else -1) * rand(.99, 1.53) + spread
            if i == 4:
                azimuth = spread
            offset = bearing(azimuth)*rand(.21, .37)
            end = start + offset + UP*rand(.185, .415)
            fork = start + offset*.62 + UP*(end.z - start.z)*.32
            self.tube([start, fork, end], [.019, .013, .008], 5, steps=2)
            for j in range(4):
                source = fork if j < 2 else end
                angle = azimuth + (1 if j % 2 else -1)*rand(.45, 1.48)
                tip = source + bearing(angle)*rand(.135, .306) + UP*rand(.18, .369)
                self.shoot(source, tip, j == 0 and rand(0, 1) < .32)

    def grow(self):
        self.roots()
        coords = [(0, 0, .54), (0, .01, .69), (.014, 0, .91), (.056, .02, 1.14),
                  (.035, .018, 1.36), (.109, .03, 1.58), (.164, .011, 1.75),
                  (.098, -.017, 1.98), (.12, .05, 2.17)]
        spine = [Vector(p) for p in coords]
        self.tube(spine, [.057, .144, .122, .111, .104, .091, .083, .065, .048], 16, steps=2)
        # Lateral branches leave the trunk at uneven heights; a bent leader fills the crown.
        for index, r, azimuth, groups, points in (
            (4, .068, 195, 5, [(-.18, -.06, 1.52), (-.40, -.105, 1.64),
                               (-.676, -.17, 1.69), (-.938, -.244, 1.86)]),
            (5, .057, 53, 4, [(.232, .213, 1.76), (.35, .412, 1.84),
                              (.536, .65, 2.00), (.657, .735, 2.12)]),
            (6, .063, -18, 5, [(.373, -.07, 1.86), (.592, -.14, 1.91),
                               (.856, -.23, 2.065), (1.03, -.37, 2.168)]),
            (6, .048, -87, 4, [(.12, -.158, 1.815), (.058, -.321, 1.86),
                               (-.018, -.582, 1.966), (.065, -.70, 2.052)]),
            (7, .054, 141, 5, [(-.063, .11, 2.117), (-.33, .272, 2.208),
                               (-.551, .373, 2.323), (-.71, .442, 2.438)]),
            (8, .049, 35, 5, [(.206, .102, 2.277), (.235, .176, 2.43),
                              (.213, .212, 2.573), (.366, .302, 2.656)]),
            (7, .042, -147, 4, [(-.031, -.114, 2.141), (-.204, -.232, 2.263),
                                (-.356, -.27, 2.39), (-.467, -.363, 2.508)]),
        ):
            self.limb([spine[index]] + [Vector(p) for p in points], r, radians(azimuth), groups)

    def object(self):
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata(self.points, [], self.faces, shade_flat=False)
        mesh.update()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.asarray(self.uvs, dtype=np.float32).ravel())
        colors = mesh.color_attributes.new(name="Tint", type="BYTE_COLOR", domain="POINT")
        colors.data.foreach_set("color", np.asarray(self.colors, dtype=np.float32).ravel())
        mesh.materials.append(surface("Mangrove wood", .79, (.21, .12, .06), bark_map()))
        mesh.materials.append(surface("Waxy leaf", .529, (.075, .29, .043), leaf_map()))
        mesh.polygons.foreach_set("material_index", self.slots)
        mesh.update()
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        obj["asset_id"] = ID
        bpy.context.view_layer.update()
        return obj


def studio(scene, obj):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 1050
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.filepath = str(ROOT / "preview.png")
    scene.world = bpy.data.worlds.new("Studio sky")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes.get("Background")
    sky.inputs[0].default_value = (.72, .85, 1, 1)
    sky.inputs[1].default_value = .42
    bpy.ops.mesh.primitive_plane_add(size=160, location=(0, 0, -.0003))
    floor = bpy.data.materials.new("Backdrop")
    floor.use_nodes = True
    floor.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
        .51, .585, .595, 1)
    bpy.context.object.data.materials.append(floor)
    target = Vector((0, 0, obj.dimensions.z/2))
    bpy.ops.object.camera_add(location=(2.1, -10, 3.78))
    camera = bpy.context.object
    camera.rotation_euler = (target-camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    scene.camera = camera
    bpy.context.view_layer.update()
    view = camera.matrix_world.inverted()
    box = [view @ v.co for v in obj.data.vertices]
    x0, x1 = min(p.x for p in box), max(p.x for p in box)
    y0, y1 = min(p.y for p in box), max(p.y for p in box)
    camera.data.ortho_scale = max(x1-x0, y1-y0)*1.145
    camera.location += camera.matrix_world.to_3x3() @ Vector(((x1+x0)*.5, (y1+y0)*.5, 0))

    for position, power, size, tint in (
        ((-3.7, -3.8, 6.05), 815, 2.5, (1, .851, .71)),
        ((2.9, 2.45, 5.87), 725, 2.1, (1, .942, .77)),
        ((3.7, -3.4, 3.3), 204, 4.4, (.72, .87, 1)),
    ):
        bpy.ops.object.light_add(type="AREA", location=position)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.size = size
        lamp.data.shape = "DISK"
        lamp.data.color = tint
        lamp.rotation_euler = (target-lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    tree = Tree()
    tree.grow()
    obj = tree.object()
    library = ROOT / "library" / f"{ID}.blend"
    export = ROOT / "exports" / f"{ID}.glb"
    for path in (library, export):
        path.parent.mkdir(exist_ok=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": ID, "kind": "mesh", "label": LABEL, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{ID}/library/{library.name}", "object": LABEL},
        "glb": f"packs/{ID}/exports/{export.name}",
        "dimensions_m_xyz_blender": [round(q, 4) for q in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.export_scene.gltf(filepath=str(export), use_selection=True, export_extras=True, export_yup=True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                viewport = area.spaces.active
                viewport.shading.color_type = "VERTEX"
                viewport.region_3d.view_distance = 5.7
                viewport.region_3d.view_location.z = obj.dimensions.z/2
                viewport.region_3d.view_rotation = Vector((-2.1, 10, -2)).to_track_quat("-Z", "Y")
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)
    studio(scene, obj)
    # Only the finished mesh and materials belong in the library.
    bpy.ops.wm.open_mainfile(filepath=str(library))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(ROOT / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)


if __name__ == "__main__":
    main()
