"""Build the red floating channel marker in Blender 4.5 LTS. All dimensions in metres."""
from pathlib import Path
from math import pi, tau, cos, sin, dist
from tempfile import TemporaryDirectory
import json

import bpy
import numpy as np
from mathutils import Vector

PACK = Path(__file__).resolve().parents[1]
SLUG = "channel-buoy"
NAME = "Red Channel Buoy"
DESCRIPTION = ("Red channel marker with a conical topmark, a ribbed lantern, four solar "
               "panels and a service ladder on a tapered steel tower.")
TAGS = ["buoy", "channel", "maritime", "navigation", "lantern", "harbor"]
BLEND = PACK / "library" / (SLUG + ".blend")
GLB = PACK / "exports" / (SLUG + ".glb")
PREVIEW = PACK / "preview.png"
SIZE = 2048
X, Y, Z = (Vector(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
ORIGIN = Vector((0, 0, 0))

# Base color in sRGB bytes, then the surface finish.
PALETTE = {
    "hull": ((188, 27, 19), 0), "tower": ((174, 23, 16), 0),
    "rim": ((198, 29, 21), 0), "dark": ((130, 23, 18), 0),
    "keel": ((39, 57, 63), 0), "gasket": ((24, 34, 38), 0),
    "steel": ((182, 189, 192), 1), "iron": ((90, 107, 108), 1),
    "cell": ((29, 48, 78), 2), "light": ((235, 43, 15), 3),
}


def polar(angle):
    return X * cos(angle) + Y * sin(angle)


class Buoy:
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.uv = []
        self.coatings = []
        self.shading = []
        self.exposure = []

    def face(self, indices, coords, paint, smooth=False):
        self.faces.append(indices)
        self.uv.extend(coords)
        self.coatings.append(paint)
        self.shading.append(smooth)

    def sweep(self, sections, profile, paint, smooth=True):
        """Loft a closed cross-section along oriented frames, with planar end caps."""
        previous = None
        length = 0.
        width = [0.]
        n = len(profile)
        for i in range(n):
            width.append(width[-1] + dist(profile[i], profile[(i + 1) % n]))
        mean = sum(frame[3] for frame in sections) / len(sections)
        width = [u * mean for u in width]
        for j, (center, a, b, scale, wear) in enumerate(sections):
            row = list(range(len(self.vertices), len(self.vertices) + n))
            for u, v in profile:
                self.vertices.append(center + (u * a + v * b) * scale)
                self.exposure.append(wear)
            if previous is not None:
                delta = ((center - last_center).length**2 + (last_scale - scale)**2)**.5
                for i in range(n):
                    k = (i + 1) % n
                    self.face((previous[i], previous[k], row[k], row[i]),
                              [(width[i], length), (width[i+1], length),
                               (width[i+1], length+delta), (width[i], length+delta)],
                              paint, smooth)
                length += delta
            if j in (0, len(sections)-1):
                sign = -1 if j == 0 else 1
                uv = [(u*scale, sign*v*scale) for u, v in profile]
                self.face(row[::sign], uv[::sign], paint)
            previous, last_center, last_scale = row, center, scale

    def turned(self, levels, paint="tower", n=32, center=ORIGIN, axis=Z, angle=0.):
        """Each lathe station gives height, radius, and optional paint wear."""
        axis = axis.normalized()
        a = (X if abs(axis.z) > .9 else Z).cross(axis).normalized()
        b = axis.cross(a)
        circle = [(cos(tau*i/n + angle), sin(tau*i/n + angle)) for i in range(n)]
        self.sweep([(center + axis*h, a, b, r, e[0] if e else .12)
                    for h, r, *e in levels], circle, paint, n > 6)

    def pipe(self, points, radius, paint="tower", n=10):
        sections = []
        for i, point in enumerate(points):
            direction = (points[min(i+1, len(points)-1)] - points[max(0, i-1)]).normalized()
            if not i:
                side = (Z if abs(direction.z) < .9 else X).cross(direction).normalized()
            side = (side - direction * side.dot(direction)).normalized()
            sections.append((point, side, direction.cross(side), radius, .27))
        self.sweep(sections, [(cos(tau*i/n), sin(tau*i/n)) for i in range(n)], paint)

    def beam(self, start, end, width, depth, paint="tower", side=X, bevel=.004):
        axis = (end - start).normalized()
        across = axis.cross(side).normalized()
        a = across.cross(axis)
        w, h = width/2, depth/2
        chamfer = min(bevel, .35*min(w, h))
        profile = [(w-chamfer, -h), (w, -h+chamfer), (w, h-chamfer), (w-chamfer, h),
                   (-w+chamfer, h), (-w, h-chamfer), (-w, -h+chamfer), (-w+chamfer, -h)]
        self.sweep([(p, a, across, 1, .24) for p in (start, end)], profile, paint, False)

    def fastener(self, center, axis=Z, scale=1.):
        self.turned([(-.004*scale, .026*scale), (.005*scale, .026*scale)],
                    "iron", 10, center, axis)
        self.turned([(.004*scale, .019*scale), (.019*scale, .019*scale),
                     (.022*scale, .016*scale)], "steel", 6, center, axis, .29)

    def float(self):
        # The origin is at the design waterline. The lower shell narrows to a ballasted tail.
        self.turned([(-.521, .56), (-.506, .68), (-.405, .95), (-.339, 1.078),
                     (-.301, 1.116), (-.264, 1.119), (-.090, 1.131), (.019, 1.137),
                     (.103, 1.14), (.121, 1.158, .64), (.129, 1.189, .85),
                     (.153, 1.205, .93), (.222, 1.205, .31), (.246, 1.19, .91),
                     (.255, 1.149, .5), (.265, 1.14), (.413, 1.129), (.457, 1.11, .6),
                     (.494, 1.073, .51), (.531, .962), (.543, .936), (.549, .912)], "hull", 80)
        self.turned([(-.568, .30), (-.562, .34), (-.545, .419), (-.514, .42)], "iron", 40)
        self.turned([(-.931, .206), (-.91, .257), (-.887, .271), (-.777, .271),
                     (-.753, .25), (-.75, .167), (-.71, .144), (-.597, .144),
                     (-.548, .211)], "keel", 40)
        # Forged eye beneath the ballast.
        self.pipe([.129*cos(i*pi/16)*X - (.904+.129*sin(i*pi/16))*Z
                   for i in range(17)], .036, "iron", 12)
        for i in range(8):
            self.fastener(.36*polar(tau*i/8) - .552*Z, -Z, 1.45)

        # Deck access hatch with an elastomer seal and a raised inspection cover.
        self.turned([(.545, .376), (.572, .376), (.581, .363)], "dark", 44)
        self.turned([(.577, .35), (.593, .35)], "gasket", 44)
        self.turned([(.59, .363), (.61, .363), (.62, .35, .58),
                     (.621, .279), (.646, .244), (.65, .223)], "rim", 44)
        for i in range(10):
            self.fastener(.316*polar(tau*i/10) + Z*.621, scale=.82)
        self.turned([(.648, .097), (.678, .097), (.684, .089)], "dark", 20)
        self.turned([(.682, .065), (.703, .064), (.71, .058)], "iron", 6)
        # Four welded lifting handles around the working deck.
        for out in (X, -X, Y, -Y):
            tangent = Z.cross(out)
            center = .82*out + .547*Z
            self.beam(center - Z*.006, center + Z*.025, .341, .111, "dark", tangent)
            shape = [(-.123, .015), (-.123, .114), (-.113, .14), (-.085, .157),
                     (.085, .157), (.113, .14), (.123, .114), (.123, .015)]
            self.pipe([center + tangent*t + Z*h + .21*h*out for t, h in shape], .024, "rim")

    @staticmethod
    def offset(height):
        return .493 - (height-.588) * .103

    def framework(self):
        for sx in (-1, 1):
            for sy in (-1, 1):
                corner = sx*X + sy*Y
                seat = self.offset(.588)*corner
                self.beam(seat+Z*.543, seat+Z*.593, .258, .233, "dark", bevel=.021)
                for s in (-1, 1):
                    self.fastener(seat + Z*.593 + s*.078*X + sy*.069*Y)
                self.beam(seat+Z*.59, self.offset(2.31)*corner + Z*2.31, .082, .082,
                          "tower", bevel=.009)
                self.beam(seat+Z*.59, .48*corner + Z*.704, .107, .107, "rim")
        for out in (X, Y, -X, -Y):
            tangent = Z.cross(out)

            def point(z, side, depth=0.):
                return (out + side*tangent)*self.offset(z) + z*Z + out*depth

            for z in (.763, 1.48, 2.224):
                self.beam(point(z,-1.08,.033), point(z,1.08,.033), .074, .031, "rim", Z)
                for side in (-1, 1):
                    self.fastener(point(z, side, .048), out, .73)
            if out != X:
                for low, high in ((.763, 1.48), (1.48, 2.224)):
                    for s in (-1, 1):
                        self.beam(point(low, s, .013*s), point(high, -s, .013*s),
                                  .021, .048, "tower", out)
        # Cable routed inside the rear leg.
        self.pipe([-.161*X+.11*Y+.646*Z, -.161*X+.11*Y+.719*Z,
                   -.194*X+.15*Y+.78*Z, -.38*X+.38*Y+.897*Z,
                   -.24*X+.24*Y+2.27*Z], .018, "gasket")
        for sign in (-1, 1):
            def rung(z):
                return (self.offset(z)+.184)*X + .178*sign*Y + Z*z
            self.pipe([rung(.72) - .19*X, rung(.72)-.05*X, rung(.74)-.016*X,
                       rung(.78), rung(2.174), rung(2.211)-.018*X,
                       rung(2.224)-.05*X, rung(2.224)-.17*X], .019, "steel")
            self.pipe([rung(1.48), rung(1.48)-.167*X], .015, "iron")
        for i in range(6):
            level = .831 + .249*i
            center = X*(self.offset(level)+.184) + Z*level
            self.pipe([center-.184*Y, center+.184*Y], .016, "steel")

    def solar(self):
        self.beam(2.26*Z, 2.327*Z, .855, .855, "dark", bevel=.049)
        self.beam(2.316*Z, 2.69*Z, .75, .75, "tower", bevel=.039)
        self.beam(2.665*Z, 2.716*Z, .826, .826, "rim", bevel=.05)
        for direction in (X, -X, Y, -Y):
            tangent = Z.cross(direction)
            center = Z*2.495
            for outer, inner, width, height, paint in (
                (.39, .367, .657, .312, "steel"), (.396, .389, .631, .29, "gasket"),
                (.398, .395, .608, .268, "cell"),
            ):
                self.beam(center + inner*direction, center + outer*direction, width, height,
                          paint, tangent, .014)
            for sign in (-1, 1):
                self.fastener(center + .375*direction + sign*.347*tangent, direction, .58)

    def signal(self):
        self.turned([(2.71,.247), (2.746,.248), (2.755,.23), (2.757,.213),
                     (2.783,.195), (2.835,.195), (2.85,.183)], "tower", 36)
        self.turned([(2.833,.17), (2.86,.17), (2.866,.155)], "iron", 32)
        lens = [(2.856,.127)]
        for i in range(7):
            z = 2.86 + .032*i
            lens.extend([(z,.14), (z+.007,.151), (z+.014,.151), (z+.029,.137)])
        lens.append((3.09,.128))
        self.turned(lens, "light", 36)
        self.turned([(3.082,.148), (3.09,.174), (3.11,.174), (3.115,.16)], "iron", 32)
        self.turned([(3.106,.168), (3.119,.202), (3.137,.202,.55), (3.17,.145),
                     (3.179,.094)], "rim", 36)
        for i in range(4):
            out = polar(pi/4+i*pi/2)
            self.pipe([out*.185+2.798*Z, out*.202+2.839*Z, out*.202+3.107*Z,
                       out*.185+3.13*Z], .011, "steel", 8)
        self.turned([(3.17,.083), (3.222,.083), (3.228,.047),
                     (3.33,.047), (3.351,.13), (3.381,.13)], "dark", 24)
        self.turned([(3.375,.323), (3.39,.358), (3.403,.361,.52), (3.415,.354),
                     (3.419,.344), (4.044,.014), (4.055,.006)], "rim", 48)

    def finish(self):
        self.float()
        self.framework()
        self.solar()
        self.signal()
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(self.vertices, [], self.faces)
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", self.shading)
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.asarray(self.uv, dtype=np.float32).ravel())
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", rotate_method="CARDINAL",
                                margin_method="FRACTION", margin=.0016)
        bpy.ops.object.mode_set(mode="OBJECT")
        return obj


def atlas_samples(model, mesh):
    """Rasterize object-space coordinates and edge exposure into the packed UV layout."""
    mesh.calc_loop_triangles()
    coords = np.empty(len(mesh.loops)*2, dtype="f")
    mesh.uv_layers.active.data.foreach_get("uv", coords)
    coords = coords.reshape((-1, 2))*SIZE - .5
    info = np.column_stack([model.vertices, model.exposure]).astype("f")
    samples = np.zeros((SIZE, SIZE, 4), dtype="f")
    codes = np.full((SIZE, SIZE), -1, dtype="i1")
    keys = list(PALETTE)
    for triangle in mesh.loop_triangles:
        uv = coords[list(triangle.loops)]
        x0, y0 = np.ceil(uv.min(axis=0)).astype(int)
        x1, y1 = np.floor(uv.max(axis=0)).astype(int) + 1
        if x1 <= x0 or y1 <= y0:
            continue
        d, e = uv[1:] - uv[0]
        det = d[0]*e[1] - d[1]*e[0]
        if abs(det) < 1e-9:
            continue
        u = np.arange(x0, x1, dtype="f") - uv[0, 0]
        v = np.arange(y0, y1, dtype="f")[:, None] - uv[0, 1]
        b = (u * e[1] - v * e[0]) / det
        c = (v * d[0] - u * d[1]) / det
        inside = (b >= 0) & (c >= 0) & (b + c <= 1)
        q, r, s = info[list(triangle.vertices)]
        samples[y0:y1, x0:x1][inside] = q + b[inside, None]*(r-q) + c[inside, None]*(s-q)
        codes[y0:y1, x0:x1][inside] = keys.index(model.coatings[triangle.polygon_index])
    return samples, codes


def field(x, y, z, rng):
    """Interpolate hashed lattice samples for spatially continuous paint wear."""
    coords = (x, y, z)
    cells = [np.floor(p).astype("i") for p in coords]
    fractions = [p - np.floor(p) for p in coords]
    fades = [f*f*(3-2*f) for f in fractions]
    index = cells[0]*541 + cells[1]*1583 + cells[2]*23761
    noise = rng.uniform(-1, 1, 65536).astype("f")
    values = np.zeros_like(x)
    for i, j, k in np.ndindex(2, 2, 2):
        s = noise[(index + 541*i + 1583*j + 23761*k) & 65535]
        for bit, a in zip((i, j, k), fades):
            s *= a if bit else (1-a)
        values += s
    return values


def enamel(model, mesh):
    data, codes = atlas_samples(model, mesh)
    rng = np.random.default_rng(6123)
    used = codes >= 0
    x, y, z, wear = data[used].T
    parts = codes[used]
    lookup = list(PALETTE)
    rgb = np.array([item[0] for item in PALETTE.values()], dtype="f")[parts]
    hull = parts == lookup.index("hull")
    red = parts <= lookup.index("dark")
    clouds = field(x*6, y*6, z*5, rng)
    streaks = field(x*93, y*93, z*7, rng)
    scale = field(x*40, y*40, z*47, rng)
    grit = field(x*164, y*164, z*170, rng)
    gray = rng.uniform(-1, 1, len(x)).astype("f")
    # Boat contact breaks through the curved rubbing strake first.
    stress = wear * (.82 + .67*clouds) + .22*scale + .23*grit + .14*gray
    exposed = red & (stress > .79)
    oxidized = exposed & (stress < .925)
    faded = np.clip(1.4*clouds + scale*.4 + streaks*.4, 0, 1)
    aged = np.clip(.46 - z, .02, .35) * hull + .06*red
    rgb += (aged*faded)[:, None]*[33, 53, 39]
    rgb[exposed] = (116, 111, 97)
    rgb[oxidized] = (123, 56, 32)
    # Dark antifouling, mineral deposits and a narrow, uneven growth line.
    line = .009 + .015*clouds + .005*scale + .003*gray
    wet = hull & (z < line)
    rgb[wet] = [34, 52, 56]
    dirt = np.exp(-((z-line+.021)/.053)**2)*hull
    growth = np.clip((.91 + .56*streaks + .76*grit + .5*gray)*dirt, 0, 1)
    rgb *= 1 - growth[:, None]
    rgb += growth[:, None] * [81, 82, 51]
    deposits = (dirt > .28) & (scale + grit + gray*.84 > 1.19)
    rgb[deposits] = [149, 144, 116]
    # The panel surface is painted in its local tangent plane to avoid extra draw calls.
    cells = parts == lookup.index("cell")
    u = np.where(abs(x[cells]) > abs(y[cells]), y[cells], x[cells])
    v = z[cells]-2.495
    a = ((u+.304)*8/.608) % 1
    b = ((v+.134)*4/.268) % 1
    edge = np.minimum(abs(a-.5), abs(b-.5))
    pad = np.maximum(abs(a-.5), abs(b-.5))
    tracks = np.clip((pad-.452)*20, 0, 1)
    tracks = np.maximum(tracks, np.clip((pad + edge - .819)*10, 0, 1))
    bus = np.clip((.046 - abs(a-.5))*16, 0, 1)
    rgb[cells] += tracks[:, None]*[125, 118, 108] + bus[:, None]*[69, 85, 78]
    variation = 8*clouds + 6*scale + 5*streaks + 5*grit + 4*gray
    # Quantize only the high-frequency mottling to preserve a small embedded atlas.
    rgb += (np.rint(variation/3)*3)[:, None]
    rgb[parts == lookup.index("light")] = [235, 43, 15]
    result = np.zeros((SIZE, SIZE, 3), dtype="uint8")
    result[used] = rgb.clip(0, 255).astype("uint8")
    # Fill the padding around every island with adjacent samples.
    for _ in range(5):
        base = used.copy()
        for axis in (0, 1):
            for sign in (-1, 1):
                near = np.roll(base, sign, axis) & ~used
                result[near] = np.roll(result, sign, axis)[near]
                used |= near
    return result


def paint(model, mesh):
    pixels = enamel(model, mesh)
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "Channel buoy enamel.png"
        # Let Blender perform sRGB PNG encoding, then retain only the packed image.
        blank = bpy.data.images.new("Bake", SIZE, SIZE, alpha=False)
        blank.colorspace_settings.name = "Non-Color"
        image_data = np.ones((SIZE, SIZE, 4), dtype="f")
        image_data[:, :, :3] = pixels / 255.
        blank.pixels.foreach_set(image_data.ravel())
        blank.file_format = "PNG"
        blank.filepath_raw = str(path)
        blank.save()
        bpy.data.images.remove(blank)
        texture = bpy.data.images.load(str(path))
        texture.colorspace_settings.name = "sRGB"
        texture.pack()
        texture.filepath_raw = "//" + path.name
        texture.packed_files[0].filepath = texture.filepath_raw

    for name, base, roughness, metal in (
        ("Marine enamel", "hull", .42, .06), ("Galvanized steel", "steel", .32, .82),
        ("Photovoltaic glass", "cell", .23, .42), ("Red Fresnel lantern", "light", .18, .0),
    ):
        material = bpy.data.materials.new(name)
        material.use_nodes = True
        material.use_backface_culling = True
        material.diffuse_color = (*((c/255)**2.2 for c in PALETTE[base][0]), 1)
        tree = material.node_tree
        pbr = tree.nodes["Principled BSDF"]
        pbr.inputs["Roughness"].default_value = roughness
        pbr.inputs["Metallic"].default_value = metal
        color_map = tree.nodes.new("ShaderNodeTexImage")
        color_map.location = (-430, 265)
        color_map.image = texture
        tree.links.new(color_map.outputs["Color"], pbr.inputs["Base Color"])
        if base == "light":
            pbr.inputs["Emission Color"].default_value = (1, .028, .005, 1)
            pbr.inputs["Emission Strength"].default_value = 1.7
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", [PALETTE[p][1] for p in model.coatings])


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.max_bounces = 5
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 960
    scene.render.resolution_y = 1180
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -.22
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (.54, .73, .93, 1)
    bg.inputs["Strength"].default_value = .43
    bpy.ops.mesh.primitive_plane_add(size=250, location=(0, 0, -1.070))
    floor = bpy.data.materials.new("Backdrop")
    floor.use_nodes = True
    pbr = floor.node_tree.nodes["Principled BSDF"]
    pbr.inputs["Base Color"].default_value = (.122, .174, .202, 1)
    pbr.inputs["Roughness"].default_value = .84
    bpy.context.object.data.materials.append(floor)

    def aim(obj):
        obj.rotation_euler = (1.48*Z - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(4.9, -10.7, 4.15))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 5.84
    aim(scene.camera)
    for xyz, power, size, color in (
        ((-3.7, -4.2, 6.6), 1020, 3.6, (1, .84, .68)),
        ((2.7, 3.6, 4.3), 1320, 2.5, (.69, .84, 1)),
        ((3.6, -3.5, 2.8), 350, 3.5, (.74, .88, 1)),
        ((-2.1, .5, 1.0), 77, 2.2, (1, .51, .36)),
    ):
        bpy.ops.object.light_add(type="AREA", location=xyz)
        light = bpy.context.object
        light.data.shape = "RECTANGLE"
        light.data.size = size
        light.data.size_y = size*1.4
        light.data.energy = power
        light.data.color = color
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    model = Buoy()
    obj = model.finish()
    paint(model, obj.data)
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    obj["asset_id"] = SLUG
    obj["pivot"] = "waterline-center"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                view = space.region_3d
                view.view_distance = 7.2
                view.view_location = Z*1.48
                view.view_rotation = Vector((-4.9, 10.7, -2.67)).to_track_quat("-Z", "Y")

    GLB.parent.mkdir(exist_ok=True)
    BLEND.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True, export_yup=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": SLUG, "kind": "mesh", "label": NAME, "description": DESCRIPTION,
        "tags": TAGS, "blender": {"path": f"packs/{SLUG}/library/{SLUG}.blend", "object": NAME},
        "glb": f"packs/{SLUG}/exports/{SLUG}.glb",
        "dimensions_m_xyz_blender": [round(d, 4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "waterline-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
