"""Build the river driftwood in Blender 4.5. Run with blender -b -t 2 -P build.py."""

import json
from math import cos, sin, tau, exp
from pathlib import Path
from random import Random

import bpy
import numpy as np
from mathutils import Vector

PACK = Path(__file__).resolve().parents[1]
ASSET = "river-driftwood"
LABEL = "River Driftwood"
DESCRIPTION = ("A twisted fallen trunk with a hollow root flare, water-worn bark, "
               "exposed grain and splintered limbs.")
TAGS = ["river", "driftwood", "tree", "riverbank", "roots", "wood"]
SIZE = 1024
PAD = 5


def clamp(x):
    return np.clip(x, 0, 1)


class Atlas:
    """Paint in each limb's own grain space, periodically around its girth."""

    def __init__(self):
        self.random = np.random.default_rng(764)
        self.rgb = np.full((SIZE, SIZE, 3), (104, 80, 55), dtype=np.float32)
        self.height = np.zeros((SIZE, SIZE), dtype=np.float32)
        self.filled = np.zeros((SIZE, SIZE), dtype=bool)

    def noise(self, x, y, nx, ny):
        # Smooth periodic value noise. Wrapping y also paints the seam gutters.
        lattice = self.random.uniform(-1, 1, size=(ny, nx))
        x, y = x * nx, y * ny
        u = np.floor(x).astype(int)
        v = np.floor(y).astype(int)
        a, b = x - u, y - v
        a, b = a*a*(3-2*a), b*b*(3-2*b)

        def row(j):
            return ((1-a)*lattice[j % ny, u % nx] + a*lattice[j % ny, (u+1) % nx])

        return (1-b)*row(v) + b*row(v+1)

    def write(self, rect, rgb, height):
        x, y, w, h = rect
        region = np.s_[y:y+h, x:x+w]
        assert not self.filled[region].any()
        self.filled[region] = True
        self.rgb[region] = rgb
        self.height[region] = height

    def wood(self, rect, bark):
        _, _, w, h = rect
        v, u = np.mgrid[:h, :w]
        u = (u + .5 - PAD) / (w-2*PAD)
        v = (v + .5 - PAD) / (h-2*PAD)

        def field(y, length, width):
            return self.noise(u*.86+.07, y, max(3, round(w/length)),
                              max(3, round(h/width)))

        warp = field(v, 123, 80)*7 + field(v, 57, 39)*3.1 + field(v, 14, 13)*.48
        # Fibers bend away from knots and close again beyond the interruption.
        rings = np.zeros_like(v)
        knot = np.zeros_like(v)
        for _ in range(round(w*h / 24500)):
            dx = (u-self.random.uniform(.07, .93))*w
            dy = ((v-self.random.random()+.5) % 1-.5)*(h-2*PAD)
            scale = self.random.uniform(5.5, 14.5)
            r = np.hypot(dx*.42, dy) / scale
            warp -= dy * np.exp(-r*r*.36)*1.4
            rings += np.cos(15*r + warp*.6)*np.exp(-r*r*.6)
            knot += np.exp(-r*r*3.8)

        grain = v + warp / (h-2*PAD)
        cloud = field(grain, 95, 40)
        stripe = field(grain, 58, 6)
        fibers = field(grain, 18, 1.7)
        pits = field(grain, 3, 2)
        dust = self.random.normal(0, 1, u.shape)
        # A scoured patch has a dark torn rim, then pale exposed fibers.
        wear = (.60*field(grain, 155, 62) + .22*field(grain, 87, 18)
                + .19*stripe + .09*fibers + .05*pits + bark)
        wear -= clamp((u-.86)*7)*.63
        rind = clamp(wear*22+.5)
        lip = np.exp(-np.square((wear+.025)*23))
        cracks = clamp((-field(grain, 61, 2.8)-.54)*5)
        cracks *= clamp(.9+field(grain, 48, 18))
        checks = clamp((np.abs(field(grain, 100, 10))-.72)*5)
        grooves = np.maximum(cracks, checks*.62)
        light = (cloud*20 + stripe*14 + fibers*21 + pits*10 + dust*6
                 + rings*21 - knot*85 - lip*35 - grooves*71)
        light += rind*(stripe*7 + pits*10 + dust*2.5 - grooves*10)
        # Long discontinuous drying cracks follow individual fibers.
        splits = np.zeros_like(v)
        for _ in range(round(w*h/15700)):
            center = self.random.uniform(.02, .98)
            dd = ((grain-self.random.random()+.5) % 1-.5)*(h-2*PAD)
            radius = self.random.uniform(.84, 2.45)
            length = self.random.uniform(48, 168)
            depth = 1-np.abs((u-center)*w/length)
            splits = np.maximum(splits, clamp(depth*1.45-np.abs(dd/radius)+pits*.22))
        light -= clamp((.16-u)*8)*31 + splits*111
        silver = clamp(.34+field(grain, 90, 25)*.54+fibers*.13)
        color = ((1-rind[..., None])*[161, 126, 91] + rind[..., None]*[90, 67, 50]
                 + silver[..., None]*[4, 18, 38] + light[..., None])
        height = (rind*2.2 + .75*stripe + fibers*.38 + dust*.12 + rings*.4
                  - knot*1.65 - grooves*1.35 - splits*2.8 + rind*(pits*.58 + stripe*.64))
        self.write(rect, color, height)

    def end(self, rect, hollow=False):
        _, _, w, h = rect
        y, x = (np.mgrid[:h, :w]+.5 - w*.5) / (w*.5-PAD)
        flecks = self.noise(x, y, 12, 12)
        radius = np.hypot(x+.058, y-.09) + .025*flecks + .06*self.noise(x, y, 3, 3)
        angle = np.arctan2(y-.09, x+.058)
        rings = np.sin(radius * (w*.56))*.5+.5
        splits = np.zeros_like(x)
        for _ in range(6):
            a = self.random.uniform(-3.14, 3.14)
            splits += (clamp(1-np.abs(angle-a+flecks*.032)*34)
                       *clamp((radius-self.random.uniform(.1, .8))*6))
        light = (flecks*14 + self.random.normal(0, 9, x.shape)
                 - rings**5*35 + radius*22 - splits*95)
        tint = np.array([168, 125, 83]) + light[..., None]
        if hollow:
            tint *= (.22+.76*clamp((radius-.46)*2))[..., None]
        self.write(rect, tint, .38*rings-splits+flecks*.6)

    @staticmethod
    def image(name, data, space):
        h, w = data.shape[:2]
        image = bpy.data.images.new(name, width=w, height=h, alpha=False)
        image.colorspace_settings.name = space
        pixels = np.ones((h, w, 4), dtype=np.float32)
        pixels[:, :, :3] = clamp(data)
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        image.filepath_raw = "//" + name + ".png"
        image.pack()
        return image

    def material(self):
        base = self.image("Driftwood-Color", self.rgb/255, "sRGB")
        relief = self.height.reshape(SIZE//2, 2, SIZE//2, 2).mean((1, 3))
        dy, dx = np.gradient(relief)
        normals = np.dstack((-dx*.86, -dy*.86, np.ones_like(dx)))
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        detail = self.image("Driftwood-Normal", normals*.5+.5, "Non-Color")
        mat = bpy.data.materials.new("Eroded bark and exposed wood")
        mat.use_nodes = True
        mat.use_backface_culling = True
        tree = mat.node_tree
        bsdf = tree.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = .79
        color = tree.nodes.new("ShaderNodeTexImage")
        color.image = base
        color.location = (-680, 310)
        tree.nodes.active = color
        bump = tree.nodes.new("ShaderNodeTexImage")
        bump.image = detail
        bump.location = (-680, -40)
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.location = (-350, -40)
        tree.links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
        tree.links.new(bump.outputs["Color"], normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
        return mat


def curve(keys, steps):
    """Catmull-Rom interpolation of position and local trunk radius."""
    keys = [Vector(p) for p in keys]
    path = [keys[0]*2-keys[1], *keys, keys[-1]*2-keys[-2]]
    samples = []
    for a, b, c, d in zip(path, path[1:], path[2:], path[3:]):
        for i in range(steps):
            t = i/steps
            samples.append(b + .5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*b-a-3*c+d))))
    samples.append(keys[-1])
    return samples


def uv(rect, u, v):
    x, y, w, h = rect
    return ((x+PAD+u*(w-2*PAD))/SIZE, (y+PAD+v*(h-2*PAD))/SIZE)


class Snag:
    def __init__(self):
        self.atlas = Atlas()
        self.random = Random(8563)
        self.verts, self.faces, self.uvs = [], [], []
        self.count = 0

    def vertex(self, point):
        self.verts.append(point)
        return len(self.verts)-1

    def face(self, ids, coordinates):
        self.faces.append(ids)
        self.uvs.extend(coordinates)

    def finish(self, rim, center, axis, radius, rect, reverse, hollow):
        """Turn the broken edge inward. The root socket has a recessed floor."""
        self.atlas.end(rect, hollow)
        n = len(rim)
        ring = rim
        profile = [(.9, -.03), (.69, -.10), (.38, -.16)]
        if hollow:
            profile = [(.94, .016), (.74, .04), (.65, -.11), (.60, -.5),
                       (.50, -.9), (.31, -1.4), (.18, -1.55)]

        def circle(j, r):
            return uv(rect, .5+.5*r*cos(tau*j/n), .5+.5*r*sin(tau*j/n))

        def add(ids, coords):
            if reverse:
                self.face(ids[::-1], coords[::-1])
            else:
                self.face(ids, coords)

        prev = 1
        for r, z in profile:
            inner = []
            for j, index in enumerate(rim):
                offset = self.verts[index]-center
                twist = .02*sin(tau*7*j/n+2*z)
                inner.append(self.vertex(center + r*offset + axis*radius*(z+twist)))
            for j in range(n):
                k = (j+1) % n
                add([ring[j], ring[k], inner[k], inner[j]],
                    [circle(j, prev), circle(k, prev), circle(k, r), circle(j, r)])
            ring, prev = inner, r

        middle = self.vertex(center+axis*radius*(profile[-1][1]-.05))
        for j in range(n):
            k = (j+1) % n
            add([ring[j], ring[k], middle],
                [circle(j, prev), circle(k, prev), circle(k, 0)])

    def limb(self, rect, sides, steps, bark, keys):
        trunk = self.count == 0
        self.atlas.wood(rect, bark)
        path = curve(keys, steps)
        spine = [Vector(p[:3]) for p in path]
        distance = [0.]
        for p, q in zip(spine, spine[1:]):
            distance.append(distance[-1]+(q-p).length)

        phase = self.random.uniform(0, tau)
        fine = [self.random.uniform(-.045, .045) for _ in range(sides)]
        tear = [self.random.uniform(-.18, .18)+self.random.random()**7*.72
                for _ in range(sides)]
        root = [self.random.uniform(-.18, .18) for _ in range(sides)]
        reference = Vector((0, 0, -1))
        previous = None
        for i, p in enumerate(spine):
            t = distance[i]/distance[-1]
            radius = path[i].w
            if not trunk:
                radius *= 1 - .39*max(0, 1-distance[i]/(path[0].w*1.16))**2
            tangent = (spine[min(i+1, len(path)-1)]-spine[max(i-1, 0)]).normalized()
            if i == 0 and abs(tangent.dot(reference)) > .9:
                reference = Vector((0, 1, 0))
            side = tangent.cross(reference).normalized()
            reference = side.cross(tangent)
            ring = []
            for j in range(sides):
                a = tau*j/sides
                roll = a + t*1.38 + .18*sin(6*t+phase) + .06*sin(a*3+7*t)
                ridge = (.11*cos(3*a+phase+t*5) + .071*sin(a*6-4*t)
                         + .038*sin(11*a+phase+4*t) + fine[j] + .018*sin(18*t+5*a))
                if trunk:
                    ridge += .17*cos(a*5+.8)*exp(-t*9)
                    ridge -= .085*max(0, sin(18*a+1.1*sin(t*8)))**6
                radial = reference*cos(roll) + side*sin(roll)
                # Offset whole fibers over the last several rings to split the tip.
                end = (tear[j]+.35*sin(2*a+phase)+.17*cos(a*5))
                split = end*max(0, 1-(1-t)*distance[-1]/(path[-1].w*1.5))
                if trunk:
                    split += (root[j]+.17*sin(4*a))*max(0, 1-6*t)
                ring.append(self.vertex(p + radius*((1+ridge)*radial + split*tangent)))

            if previous is None:
                base = (874, 874, 150, 150) if trunk else ((self.count-1)*40, 1000, 22, 22)
                self.finish(ring, p, -tangent, radius, base, True, trunk)
            else:
                for j in range(sides):
                    k = (j+1) % sides
                    v0, v1 = j/sides, (j+1)/sides
                    self.face([previous[j], previous[k], ring[k], ring[j]],
                              [uv(rect, last, v0), uv(rect, last, v1),
                               uv(rect, t, v1), uv(rect, t, v0)])
            previous, last = ring, t

        cap = (800, 950, 74, 74) if trunk else ((self.count-1)*40, 950, 40, 40)
        self.finish(ring, p, tangent, radius, cap, False, False)
        self.count += 1

    def shape(self):
        # Fallen bole. The butt and the low section beyond the fork touch ground.
        self.limb((0, 0, 1024, 444), 68, 6, .065, [
            (-1.56, .16, .44, .375), (-1.30, .10, .415, .357),
            (-.98, -.02, .37, .298), (-.60, -.165, .315, .255),
            (-.21, -.20, .352, .227), (.16, -.125, .441, .244),
            (.47, .04, .47, .271), (.78, .186, .385, .211),
            (1.13, .235, .243, .174), (1.54, .182, .175, .167),
            (1.96, -.027, .232, .151), (2.18, -.108, .304, .148),
            (2.52, -.135, .343, .125)])
        # Torn fork and a root wrapping round the front of the hollow.
        self.limb((0, 444, 512, 184), 30, 5, -.045, [
            (.042, -.16, .413, .132), (.275, -.079, .48, .194), (.48, -.106, .573, .17),
            (.70, -.204, .77, .137), (.815, -.285, .984, .096),
            (1.04, -.39, 1.14, .087), (1.35, -.43, 1.18, .055),
            (1.58, -.543, 1.296, .042)])
        self.limb((512, 444, 512, 184), 26, 5, -.10, [
            (-.842, -.103, .343, .076), (-1.23, -.183, .352, .157),
            (-1.53, -.218, .341, .149), (-1.76, -.358, .225, .114),
            (-1.82, -.58, .106, .082), (-2.02, -.798, .078, .063),
            (-2.31, -.93, .096, .029)])
        self.limb((0, 628, 384, 136), 24, 5, -.2, [
            (-1.01, -.003, .49, .105), (-1.437, .027, .706, .168),
            (-1.64, -.058, .88, .094), (-1.882, -.04, 1.05, .077),
            (-1.99, .027, 1.23, .054), (-2.033, .076, 1.405, .033)])
        self.limb((384, 628, 320, 136), 22, 4, -.13, [
            (-1.36, .21, .26, .185), (-1.575, .19, .158, .155),
            (-1.828, .135, .106, .095), (-2.126, .17, .129, .072),
            (-2.37, .12, .211, .049), (-2.51, -.007, .242, .027)])
        self.limb((704, 628, 320, 136), 22, 4, .04, [
            (-1.215, .296, .39, .147), (-1.52, .48, .452, .147),
            (-1.624, .692, .49, .105), (-1.755, .821, .64, .077),
            (-2.02, .898, .71, .046), (-2.122, .994, .784, .019)])
        self.limb((0, 764, 320, 110), 18, 5, -.025, [
            (1.57, .18, .171, .106), (1.825, .26, .226, .081),
            (1.99, .411, .268, .061), (2.21, .5, .295, .039),
            (2.417, .612, .423, .029)])
        self.limb((320, 764, 256, 110), 18, 4, -.22, [
            (-1.34, .18, .543, .117), (-1.683, .403, .752, .114),
            (-1.904, .43, .808, .093), (-2.19, .38, .739, .048)])
        self.limb((576, 764, 220, 110), 16, 4, .12, [
            (-.565, -.247, .38, .132), (-.41, -.388, .428, .105),
            (-.294, -.5, .582, .079), (-.251, -.539, .686, .068)])
        self.limb((796, 764, 228, 110), 16, 4, .025, [
            (-1.369, .271, .283, .115), (-1.521, .491, .225, .107),
            (-1.651, .633, .101, .079), (-1.752, .836, .069, .046),
            (-1.934, .961, .049, .026)])
        # Secondary root and branch stubs.
        small = [
            [(-1.721, -.026, .93, .062), (-1.892, -.18, .953, .045),
             (-2.12, -.227, 1.06, .028), (-2.31, -.218, 1.071, .017)],
            [(-1.801, -.535, .126, .064), (-1.701, -.743, .121, .042),
             (-1.71, -.824, .173, .026), (-1.764, -.925, .227, .015)],
            [(1.003, -.374, 1.109, .057), (1.103, -.382, 1.274, .051),
             (1.155, -.30, 1.377, .028), (1.268, -.265, 1.529, .016)],
            [(.724, -.217, .824, .07), (.874, -.344, .805, .055),
             (1.013, -.44, .848, .035)],
            [(-1.975, .171, .123, .052), (-2.082, -.003, .084, .04),
             (-2.3, -.135, .056, .028), (-2.375, -.26, .044, .018)],
            [(2.13, -.077, .339, .083), (2.269, -.083, .479, .059),
             (2.309, -.108, .614, .04)],
            [(-.871, .083, .549, .092), (-.787, .167, .688, .068),
             (-.62, .26, .81, .044)],
            [(-1.696, .782, .595, .067), (-1.634, .923, .673, .05),
             (-1.55, 1.005, .855, .026)]]
        for i, keys in enumerate(small):
            self.limb((i*109, 874, 109, 76), 12, 4, -.10, keys)

    def object(self):
        # Roll worn contact ridges onto the ground without a flat cut.
        for p in self.verts:
            if p.z < .035:
                p.z = .035*exp((p.z-.035)/.035)
        low, high = np.min(self.verts, axis=0), np.max(self.verts, axis=0)
        center = Vector((low+high)*.5)
        center.z = low[2]
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata([v-center for v in self.verts], [], self.faces, shade_flat=False)
        mesh.update()
        assert not mesh.validate()
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", np.asarray(self.uvs, dtype=np.float32).ravel())
        mesh.materials.append(self.atlas.material())
        mesh.set_sharp_from_angle(angle=1.18)
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        obj.asset_mark()
        obj.asset_data.license = "MIT"
        obj.asset_data.description = DESCRIPTION
        obj["asset_id"] = ASSET
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        bpy.context.view_layer.update()
        return obj


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.max_bounces = 4
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 660
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PACK / "preview.png")
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes.get("Background")
    sky.inputs[0].default_value = (.60, .74, .91, 1)
    sky.inputs[1].default_value = .42
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -.001))
    floor = bpy.data.materials.new("Ground")
    floor.use_nodes = True
    floor.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
        .20, .256, .269, 1)
    bpy.context.object.data.materials.append(floor)
    target = Vector((-.09, -.045, .56))
    bpy.ops.object.camera_add(location=(-5.76, -8.8, 5.15))
    scene.camera = cam = bpy.context.object
    cam.rotation_euler = (target-cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 5.56
    for position, power, size, color in [
            ((-3.3, -3.7, 5.9), 590, 3.65, (1, .84, .71)),
            ((2.2, 3, 5.4), 895, 2.4, (1, .93, .8)),
            ((4.1, -3.8, 2.8), 285, 3.2, (.73, .87, 1))]:
        bpy.ops.object.light_add(type="AREA", location=position)
        lamp = bpy.context.object
        lamp.data.shape = "DISK"
        lamp.data.size = size
        lamp.data.energy = power
        lamp.data.color = color
        lamp.rotation_euler = (target-lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    snag = Snag()
    snag.shape()
    obj = snag.object()
    library = PACK / "library" / f"{ASSET}.blend"
    export = PACK / "exports" / f"{ASSET}.glb"
    for path in (library, export):
        path.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(export), use_selection=True, export_yup=True,
                              export_extras=True, export_tangents=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": ASSET, "kind": "mesh", "label": LABEL,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{ASSET}/library/{library.name}", "object": LABEL},
        "glb": f"packs/{ASSET}/exports/{export.name}",
        "dimensions_m_xyz_blender": [round(d, 4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2)+"\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "TEXTURE"
                view.region_3d.view_rotation = Vector((5, 9, -4)).to_track_quat("-Z", "Y")
                view.region_3d.view_distance = 6.4
                view.region_3d.view_location.z = .55
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(library))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PACK / "preview.png"))
    bpy.ops.wm.save_as_mainfile(filepath=str(library), compress=True)


if __name__ == "__main__":
    main()
