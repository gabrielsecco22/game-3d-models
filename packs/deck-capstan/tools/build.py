"""Rebuild the vertical capstan, including its baked finish, in Blender 4.5 LTS."""
from math import cos, sin, tau, dist
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ID = "deck-capstan"
NAME = "Deck Capstan"
DESCRIPTION = ("Vertical mooring capstan with a rope-polished steel drum, amber rims, "
               "an oil sight glass and a ribbed gearbox housing.")
TAGS = ["marine", "mooring", "capstan", "deck hardware", "machinery"]
LIB = ROOT / "library" / (ID + ".blend")
EXPORT = ROOT / "exports" / (ID + ".glb")
IMAGE = ROOT / "preview.png"
RESOLUTION = 2048

# Surface identifiers are only used when baking the two texture maps.
PAINT, RIM, BARREL, NUT, WASHER, RUBBER, BRASS, OIL, HOLE, COVER, SEAM = range(11)


def circle(radius, count, offset=0):
    return [(radius * cos(offset + a*tau/count), radius * sin(offset + a*tau/count))
            for a in range(count)]


class Machining:
    """Construct solids in millimeters with straight and radial UV islands."""

    def __init__(self):
        self.points = []
        self.exposure = []
        self.faces = []
        self.finish = []
        self.smooth = []
        self.uv = []

    def polygon(self, ids, uvs, surface, soft):
        self.faces.append(ids)
        self.finish.append(surface)
        self.uv.extend(uvs)
        self.smooth.append(soft)

    def loft(self, sections, pos=(0, 0, 0), side=False, soft=True, scale=1):
        # A side fitting points toward the bow of the preview (-Y).
        count = len(sections[0][0])
        rings = []
        for outline, z, edge, _ in sections:
            row = []
            for x, y in outline:
                point = (x, -z, y) if side else (x, y, z)
                row.append(len(self.points))
                self.points.append(tuple(a + b for a, b in zip(pos, point)))
                self.exposure.append(edge)
            rings.append(row)

        lengths = np.array([[dist(line[i], line[(i+1) % count])
                             for i in range(count)] for line, *_ in sections])
        u = np.cumsum([0, *np.mean(lengths, axis=0)]) * scale
        v = 0
        for j, (low, high) in enumerate(zip(rings, rings[1:])):
            # Use the actual arc of the lathed profile, including recessed returns.
            delta = np.mean([dist(self.points[a], self.points[b]) for a, b in zip(low, high)])
            end = v + scale * delta
            for i in range(count):
                nxt = (i + 1) % count
                self.polygon([low[i], low[nxt], high[nxt], high[i]],
                             [(u[i], v), (u[i+1], v), (u[i+1], end), (u[i], end)],
                             sections[j][-1], soft)
            v = end
        for k, sign in ((0, -1), (-1, 1)):
            flat, _, _, mat = sections[k]
            # A reduced texel budget on the hidden base of the large castings.
            density = scale * (.32 if count > 40 and k == 0 else 1)
            uv = [(density*x, density*sign*y) for x, y in flat]
            self.polygon(rings[k][::sign], uv[::sign], mat, False)

    def turn(self, mat, path, count=96, pos=(0, 0, 0), phase=0, side=False, scale=1):
        """Each profile station has radius, height, wear and an optional finish change."""
        sections = []
        for radius, height, wear, *change in path:
            if change:
                mat = change[0]
            sections.append((circle(radius, count, phase), height, wear, mat))
        self.loft(sections, pos, side, count > 8, scale)

    def rib(self, angle):
        def outline(inner, outer, width):
            coords = [(inner, -width), (outer-7, -width), (outer-2, -width+2),
                      (outer, -width+7), (outer, width-7), (outer-2, width-2),
                      (outer-7, width), (inner, width)]
            return [(cos(angle)*x - sin(angle)*y, cos(angle)*y + sin(angle)*x)
                    for x, y in coords]
        self.loft([(outline(a, b, w), z, wear, PAINT) for a, b, w, z, wear in [
            (327, 416, 30, 50, .01), (326, 412, 26, 62, .12),
            (320, 407, 23, 68, .48), (308, 361, 19, 163, .34),
            (307, 354, 17, 174, .51), (307, 338, 16, 186, .01),
        ]], soft=False)

    def foundation(self):
        self.turn(PAINT, [
            (484, 0, .04), (492, 2, .54), (495, 6, .67), (495, 12, .12),
            (491, 14, .01, SEAM), (491, 17, .03), (495, 19, .35, PAINT),
            (495, 46, .17), (493, 52, .76), (489, 55, .52), (478, 56, .08),
            (375, 56, .04), (366, 58, .05), (359, 64, .14), (355, 72, .24),
            (323, 175, .05), (323, 184, .02), (326, 189, .13), (344, 190, .22),
            (348, 194, .74), (348, 207, .27), (344, 210, .34, SEAM), (344, 214, .01),
            (348, 216, .41, PAINT), (348, 228, .28), (345, 233, .64), (338, 235, .22),
            (318, 235, .07), (308, 240, .16), (301, 250, .11), (299, 261, .16),
        ])
        self.turn(RUBBER, [(293, 256, .1), (296, 264, .2), (296, 271, .16),
                           (289, 275, .1), (283, 276, .1)], 72)
        for i, point in enumerate(circle(438, 12)):
            p = (*point, 55)
            a = i * .92
            self.turn(WASHER, [(32, 0, .05), (35, 2, .12), (35, 7, .26),
                               (32, 9, .43)], 20, p)
            self.turn(NUT, [(24, 8, .04), (28, 12, .32), (28, 32, .16),
                            (24, 36, .65)], 6, p, a)
            self.turn(WASHER, [(15, 35, .04), (15, 40, .17), (13, 42, .44)], 12, p)
            self.rib((i+.5)*tau/12)
        self.sight_glass()

    def sight_glass(self):
        p = (0, -334, 125)
        self.turn(PAINT, [(54, -19, .07), (53, 12, .14), (51, 20, .55),
                          (45, 23, .25)], 32, p, side=True)
        self.turn(RUBBER, [(42, 22, .02), (42, 27, .08)], 24, p, side=True)
        self.turn(BRASS, [(37, 26, .12), (40, 29, .31), (40, 40, .3),
                          (36, 44, .68)], 6, p, side=True, scale=1.5)
        self.turn(BRASS, [(30, 43, .08), (30, 46, .44), (28, 49, .46),
                          (25, 49, .26), (23, 47, .1, HOLE), (22, 46, .1, OIL)],
                  32, p, side=True, scale=2)

    def warping_head(self):
        # Both lips turn back toward the rope surface. The upper lip has a
        # machined seat for the removable inspection cover.
        self.turn(RIM, [
            (300, 269, .05), (324, 271, .19), (358, 278, .13), (366, 282, .75),
            (370, 288, .83), (371, 298, .24), (371, 311, .34), (369, 318, .74),
            (363, 323, .82), (346, 329, .29, BARREL), (317, 336, .18),
            (287, 348, .16), (264, 365, .12), (246, 385, .11), (231, 412, .14),
            (220, 448, .15), (213, 493, .2), (210, 538, .08), (210, 581, .09),
            (214, 631, .1), (223, 675, .13), (236, 709, .2), (251, 733, .25),
            (269, 752, .3), (295, 769, .12), (328, 781, .26), (353, 787, .41),
            (364, 791, .78, RIM), (369, 796, .62), (371, 803, .14), (371, 830, .27),
            (368, 837, .81), (362, 841, .63), (352, 843, .15), (301, 843, .17),
            (295, 842, .57), (290, 838, .25, SEAM), (289, 834, .01), (282, 833, .01),
        ], 112)
        self.turn(COVER, [
            (278, 831, .05), (281, 835, .22), (281, 841, .29), (278, 845, .72),
            (269, 847, .12), (205, 847, .09), (199, 846, .62), (195, 843, .15),
            (192, 839, .02), (183, 838, .02),
        ], 80)
        for i, point in enumerate(circle(238, 10, .13)):
            p = (*point, 846)
            self.turn(WASHER, [(24, 0, .04), (25, 3, .21), (23, 6, .38)], 16, p)
            self.turn(NUT, [(17, 5, .08), (20, 8, .25), (20, 19, .18), (16, 22, .67),
                            (10, 22, .44, HOLE), (9, 20, .04), (9, 14, .01)],
                      6, p, i*.76)
        self.turn(PAINT, [(106, 837, .01), (99, 841, .08), (88, 851, .39),
                          (79, 855, .12), (64, 855, .1)], 56)
        self.turn(WASHER, [(59, 854, .01), (61, 856, .21), (60, 861, .41)], 40)
        self.turn(BRASS, [(50, 860, .04), (55, 866, .38), (55, 883, .11),
                          (48, 889, .72), (27, 889, .14, HOLE),
                          (24, 886, .06), (24, 872, .02)], 6)

    def assemble(self):
        self.foundation()
        self.warping_head()
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(np.array(self.points) * .001, [], self.faces)
        mesh.polygons.foreach_set("use_smooth", np.array(self.smooth, dtype=bool))
        mesh.update()
        assert not mesh.validate()
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv", np.array(self.uv, dtype=np.float32).ravel())
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", rotate_method="CARDINAL",
                                margin=.0027, margin_method="FRACTION")
        bpy.ops.object.mode_set(mode="OBJECT")
        mesh.calc_loop_triangles()
        return obj


def rasterize(model, mesh):
    """Interpolate object coordinates over UV space using barycentric weights."""
    size = RESOLUTION
    uv = np.array([loop.uv[:] for loop in mesh.uv_layers.active.data]) * size - .5
    values = np.column_stack((model.points, model.exposure))
    world = np.zeros((size, size, 4), dtype=np.float32)
    parts = np.full((size, size), -1, dtype=np.int8)
    for tri in mesh.loop_triangles:
        corners = uv[list(tri.loops)]
        x0, y0 = np.ceil(corners.min(axis=0)).astype(int)
        x1, y1 = np.floor(corners.max(axis=0)).astype(int)
        if x1 < x0 or y1 < y0:
            continue
        xy, b, c = corners
        (du, dv), (ds, dt) = b-xy, c-xy
        area = du*dt - dv*ds
        if abs(area) < 1e-9:
            continue
        j, i = np.ogrid[y0:y1+1, x0:x1+1]
        u = ((i-xy[0])*dt-(j-xy[1])*ds) / area
        v = ((j-xy[1])*du-(i-xy[0])*dv) / area
        inside = (u >= 0) & (v >= 0) & (u+v <= 1)
        pa, pb, pc = values[list(tri.vertices)]
        world[y0:y1+1, x0:x1+1][inside] = pa + u[inside, None]*(pb-pa) + v[inside, None]*(pc-pa)
        parts[y0:y1+1, x0:x1+1][inside] = model.finish[tri.polygon_index]
    return world, parts


def palette(positions, surface, table, rng):
    x, y, z, wear = positions.T
    theta = np.arctan2(y, x)
    radius = np.hypot(x, y)

    def field(s, t):
        # Filtered value noise. Different projections give vertical runs,
        # fine pits and broader cloudy stains across disconnected parts.
        i = np.floor(s).astype(int)
        j = np.floor(t).astype(int)
        u, v = s-i, t-j
        u, v = u*u*(3-2*u), v*v*(3-2*v)
        a = (1-u)*table[i % 128, j % 128] + u*table[(i+1) % 128, j % 128]
        b = (1-u)*table[i % 128, (j+1) % 128] + u*table[(i+1) % 128, (j+1) % 128]
        return a*(1-v) + b*v

    cloud = field((x+z*.5)/93, (y-z*.33)/91)
    pits = field((x+z*.85)/9, (y-z*.62)/9)
    runs = field((x+z*.06)/11, (y-z*.17)/11)
    grain = rng.uniform(-1, 1, len(z))
    rgb = np.zeros((len(z), 3))
    metal = np.zeros_like(z)
    rough = .45 + .04*cloud + .02*grain
    rgb[:] = [29, 79, 88]
    rgb[surface == COVER] = [28, 67, 77]
    rgb[surface == RIM] = [239, 157, 39]
    rgb[surface == SEAM] = [13, 33, 38]
    rgb[surface == RUBBER] = [26, 31, 34]
    rgb[surface == HOLE] = [20, 25, 27]
    rgb[surface == NUT] = [182, 188, 185]
    rgb[surface == WASHER] = [114, 129, 131]
    rgb[surface == BRASS] = [204, 142, 74]
    hardware = np.isin(surface, (BRASS, NUT, WASHER))
    metal[hardware] = .88
    rough[hardware] -= .09
    variation = 7*cloud + 5*pits + 4*grain + 4*runs

    # A pair of worn painted arrows around the central drive socket.
    angle = (theta+.16) % (tau/2)
    arc = (angle < 1.74) & (abs(radius-145) < 9)
    arrow = (angle >= 1.74) & (abs(radius-145) < 114*(2.03-angle))
    mark = (surface == COVER) & (arc | arrow) & (grain + pits > -1.32)
    rgb[mark] = [225, 212, 170]

    # Contact darkening at stud feet and condensation along the lower lip.
    for count, r, height, offset, width in ((12, 438, 56, 0, 46), (10, 238, 847, .13, 33)):
        local = (theta-offset+tau/(2*count)) % (tau/count) - tau/(2*count)
        d = np.hypot(radius-r, local*r)
        contact = np.exp(-((d/width)**4)) * np.exp(-abs(z-height)/5)
        rgb *= 1-.52*contact[:, None]
    rgb *= (1 - .25*np.exp(-abs(z-68)/23) * (radius < 391))[:, None]

    enamel = np.isin(surface, (PAINT, COVER, RIM))
    distress = wear*(.9 + .38*cloud) + .18*pits + .14*grain + .14*runs
    chips = enamel & (distress > .59)
    rust = (chips & (distress < .70)) | (enamel & (runs+.7*pits+.4*grain > 1.7))
    rgb[chips] = [148, 153, 150]
    metal[chips] = .89
    rgb[rust] = [127, 63, 29]
    rough[rust] = .72
    metal[rust] = .05
    # Machining lines on flared sections follow radius as well as elevation.
    barrel = surface == BARREL
    track = z + np.tanh((z-555)/80)*(radius-210) + .8*cloud
    scuff = field(track/2.3, x/230 + y/330)
    contact = np.exp(-((track - 495 + 12*np.cos(theta*2))/135)**2)
    bands = 12*np.sin(track*.23 + 4*np.cos(theta)) * contact
    variation[barrel] = (21*scuff + 9*grain + 7*cloud + bands + 36*contact)[barrel]
    rgb[barrel] = [135, 136, 131]
    metal[barrel] = .94
    rough[barrel] = (.42 - .14*contact + .09*scuff + .03*pits)[barrel]

    glass = surface == OIL
    rgb[glass] = [194, 178, 125]
    rgb[glass & (z < 129)] = [163, 65, 15]
    rgb[glass & (abs(z-129) < 1.6)] = [74, 32, 9]
    rough[glass] = .14
    rgb += 4 * np.rint(variation[:, None] / 4)
    return np.column_stack((rgb, np.full(len(z), 255), 255*rough, 255*metal)).clip(0, 255)


def bake(model, mesh):
    world, parts = rasterize(model, mesh)
    valid = parts >= 0
    maps = np.zeros((*valid.shape, 6), dtype=np.uint8)
    rng = np.random.default_rng(117)
    table = rng.uniform(-1, 1, (128, 128)).astype(np.float32)
    for start in range(0, RESOLUTION, 64):
        rows = slice(start, start + 64)
        pixels = valid[rows]
        maps[rows][pixels] = palette(world[rows][pixels], parts[rows][pixels], table, rng)
    # Extend paint across seams for bilinear filtering.
    for _ in range(4):
        mask = valid.copy()
        for axis in (0, 1):
            for delta in (-1, 1):
                border = np.roll(mask, delta, axis) & ~valid
                maps[border] = np.roll(maps, delta, axis)[border]
                valid |= border
    return maps


def write_png(path, pixels):
    """Save 8-bit RGB rows without color conversion."""
    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key+data))

    height, width = pixels.shape[:2]
    hdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\x00" + row.tobytes() for row in pixels[::-1])
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", hdr) +
                     chunk(b"IDAT", zlib.compress(rows, 7)) + chunk(b"IEND", b""))


def shade(obj, maps):
    mat = bpy.data.materials.new("Capstan | Painted iron and bright steel")
    mat.use_nodes = True
    mat.use_backface_culling = True
    nodes = mat.node_tree.nodes
    connect = mat.node_tree.links.new
    bsdf = nodes.get("Principled BSDF")
    textures = []
    with TemporaryDirectory() as scratch:
        for i, (suffix, space) in enumerate((("color", "sRGB"), ("metal-rough", "Non-Color"))):
            path = Path(scratch) / f"{ID}-{suffix}.png"
            pixels = maps[:, :, 3*i:3*i+3]
            if i == 1:
                # The steel and paint finish change more slowly than the paint color.
                half = RESOLUTION // 2
                reduced = pixels.reshape(half, 2, half, 2, 3).mean(axis=(1, 3))
                reduced[:, :, 1] = 4 * np.rint(reduced[:, :, 1] / 4)
                pixels = np.rint(reduced).astype(np.uint8)
            write_png(path, pixels)
            node = nodes.new("ShaderNodeTexImage")
            node.location = (-725, 335-340*i)
            node.image = bpy.data.images.load(str(path))
            node.image.colorspace_settings.name = space
            node.image.pack()
            node.image.filepath_raw = node.image.packed_files[0].filepath = "//" + path.name
            textures.append(node)
    channels = nodes.new("ShaderNodeSeparateColor")
    channels.location = (-365, -5)
    connect(textures[0].outputs["Color"], bsdf.inputs["Base Color"])
    connect(textures[1].outputs["Color"], channels.inputs["Color"])
    connect(channels.outputs["Green"], bsdf.inputs["Roughness"])
    connect(channels.outputs["Blue"], bsdf.inputs["Metallic"])
    obj.data.materials.append(mat)


def studio(scene):
    def aim(item):
        item.rotation_euler = (Vector((0, 0, .366))-item.location).to_track_quat("-Z", "Y").to_euler()

    scene.render.engine = "CYCLES"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 20
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(IMAGE)
    scene.world = bpy.data.worlds.new("Softbox")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (.32, .40, .52, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .45
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -.0003))
    background = bpy.data.materials.new("Slate")
    background.use_nodes = True
    background.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.052,.073,.088,1)
    bpy.context.object.data.materials.append(background)
    bpy.ops.object.camera_add(location=(1.22, -2.75, 1.89))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 84
    aim(scene.camera)
    for pos, energy, w, h, color in [
        ((-1.75, -1.5, 2.55), 175, 1.3, 2.25, (1, .84, .67)),
        ((.5, 1.65, 2.35), 195, 2, 1.6, (.61, .80, 1)),
        ((1.6, -.75, 1.16), 65, .63, 2.0, (.75, .90, 1)),
        ((-.45, -1.75, .68), 16, .34, 1.5, (.98, .92, .85)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        light = bpy.context.object
        light.data.shape = "RECTANGLE"
        light.data.size, light.data.size_y = w, h
        light.data.energy, light.data.color = energy, color
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    LIB.parent.mkdir(exist_ok=True)
    EXPORT.parent.mkdir(exist_ok=True)
    model = Machining()
    obj = model.assemble()
    shade(obj, bake(model, obj.data))
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    obj["asset_id"] = ID
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                space.region_3d.view_distance = 1.84
                space.region_3d.view_location.z = .44
    entry = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": LIB.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": EXPORT.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(d, 4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.export_scene.gltf(filepath=str(EXPORT), use_selection=True, export_extras=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(LIB))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(IMAGE))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)


if __name__ == "__main__":
    main()
