"""Generate a modular midship cutaway with formed steel plates, in Blender 4.5."""
from math import cos, sin, pi, tau, dist
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct
import zlib

import bmesh
import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SLUG = "hull-frame"
NAME = "Midship Hull Section"
DETAIL = ("A curved steel shell with three slotted transverse frames, T-section "
          "stringers, a bar keel and a reinforced center girder. Repeat every 2.76 m along the keel.")
TAGS = ["ship", "hull", "marine", "cutaway", "keel", "steel", "modular"]
LIBRARY = ROOT / "library" / (SLUG + ".blend")
EXPORT = ROOT / "exports" / (SLUG + ".glb")
PREVIEW = ROOT / "preview.png"
SIZE = 2048

# All lengths in meters. S is developed distance from the keel along the plating.
BOTTOM = .94
RADIUS = 1.26
TURN = 1.495
SPAN = .60
SHEER = SPAN * 6
PITCH = .92
END = PITCH * 1.5
ORIGIN_Z = .165
THICK = .021
WEB = .265
SHELL, LINING, PLATE, CAP, EDGE, RECESS, SPINE, GUNWALE, SOLE, WELD = range(10)


def section(s, depth=0.):
    """Close to flat amidships, a circular bilge, then a slightly flared side."""
    arc = max(0., abs(s) - BOTTOM)
    angle = min(arc / RADIUS, TURN)
    rise = max(0., arc - TURN * RADIUS)
    x = min(abs(s), BOTTOM) + (RADIUS - depth) * sin(angle) + rise * cos(angle)
    z = ORIGIN_Z + RADIUS - (RADIUS - depth) * cos(angle) + rise * sin(angle)
    return (-x if s < 0 else x), z


def shell_point(s, y, depth):
    x, z = section(s, depth)
    return x, y, z


def straight(s):
    """Local coordinates at a stringer, one axis tangential to the shell."""
    a = min(TURN, max(0., (abs(s) - BOTTOM) / RADIUS)) * (-1 if s < 0 else 1)
    x, z = section(s)
    return lambda y, u, v: (x + u*cos(a) - v*sin(a), y, z + v*cos(a) + u*sin(a))


def flat(height, width, thickness, bevel):
    """Section of a flat bar with knocked-off edges."""
    w, h, b = width / 2, height + thickness, bevel
    return [(-w+b, height), (w-b, height), (w, height+b), (w, h-b),
            (w-b, h), (-w+b, h), (-w, h-b), (-w, height+b)]


class Steelwork:
    def __init__(self):
        self.pts = []
        self.faces = []
        self.coating = []
        self.uv = []
        self.lookup = {}

    def point(self, xyz):
        key = tuple(round(c, 7) for c in xyz)
        if key not in self.lookup:
            self.lookup[key] = len(self.pts)
            self.pts.append(key)
        return self.lookup[key]

    def face(self, ids, coating, coords):
        self.faces.append(tuple(ids))
        self.coating.append(coating)
        self.uv.extend(coords)

    def sweep(self, shape, stations, profile, paints, tip=EDGE):
        """Loft one closed cross section along a straight or curved path."""
        self.lookup.clear()
        rings = [[self.point(shape(t, u, v)) for u, v in profile] for t in stations]
        self.face(rings[0][::-1], tip, profile[::-1])
        self.face(rings[-1], tip, profile)
        for k, (left, right) in enumerate(zip(rings, rings[1:])):
            a, b = stations[k:k+2]
            offset = 0.
            for i in range(len(profile)):
                j = (i + 1) % len(left)
                stop = offset + dist(profile[i], profile[j])
                self.face((left[i], left[j], right[j], right[i]), paints[i],
                          [(a, offset), (a, stop), (b, stop), (b, offset)])
                offset = stop

    def web(self, shape, divisions, height, half_gauge, paint, open_ends=False):
        """Web with radiused lightening holes, continuous across all bays.

        Rectangular outer loops share each bay boundary. The inner loops form
        rolled hole margins on both sides and the short returns through the web.
        """
        self.lookup.clear()
        steps = 24
        for bay, (start, stop) in enumerate(zip(divisions, divisions[1:])):
            low = THICK - .003
            center = (low + height)/2
            radius = (height - low)/2
            half = (stop - start)/2
            mid = (start + stop)/2
            outside, rolled, inside = [], [], []
            border_uv, lip_uv, bore_uv = [], [], []
            for sign in (-1, 1):
                border, lip, throat = [], [], []
                for k in range(steps):
                    a = k * tau / steps
                    u, v = cos(a), sin(a)
                    r = max(abs(u), abs(v))
                    outer = (mid + u*half/r, center + v*radius/r)
                    # Flatten the crown of the opening to form an obround.
                    m = abs(u)**.76 * (1 if u >= 0 else -1)
                    n = abs(v)**.76 * (1 if v >= 0 else -1)
                    size = (.50 if bay in (0, len(divisions)-2) and open_ends else .575)
                    inner = (mid + m*half*size, center + n*radius*.524)
                    margin = (inner[0]+.005*u, inner[1]+.005*v)
                    if sign == -1:
                        border_uv.append(outer)
                        lip_uv.append(margin)
                        bore_uv.append(inner)
                    border.append(self.point(shape(*outer, sign*half_gauge)))
                    lip.append(self.point(shape(*margin, sign*half_gauge)))
                    throat.append(self.point(shape(*inner, sign*(half_gauge-.004))))
                outside.append(border)
                rolled.append(lip)
                inside.append(throat)
            arc = 0.
            for i in range(steps):
                j = (i + 1) % steps
                for k in (0, 1):
                    a, b, c = outside[k], rolled[k], inside[k]
                    self.face((a[i], a[j], b[j], b[i]), paint,
                              (border_uv[i], border_uv[j], lip_uv[j], lip_uv[i]))
                    self.face((b[i], b[j], c[j], c[i]), CAP,
                              (lip_uv[i], lip_uv[j], bore_uv[j], bore_uv[i]))
                a, b = inside
                stop_arc = arc + dist(bore_uv[i], bore_uv[j])
                width = 2*(half_gauge-.004)
                self.face((a[i], a[j], b[j], b[i]), RECESS,
                          ((arc, 0), (stop_arc, 0), (stop_arc, width), (arc, width)))
                arc = stop_arc
                # Leave shared borders open, closing only the ends of the entire web.
                angle = tau * (i + .5) / steps
                if abs(sin(angle)) > abs(cos(angle)) or (
                    (cos(angle) > 0 and bay == len(divisions)-2) or (cos(angle) < 0 and bay == 0)
                ):
                    a, b = outside
                    axis = 0 if abs(sin(angle)) > abs(cos(angle)) else 1
                    u, v = border_uv[i][axis], border_uv[j][axis]
                    width = 2*half_gauge
                    self.face((a[i], a[j], b[j], b[i]), EDGE,
                              ((u, 0), (v, 0), (v, width), (u, width)))

    def hull(self):
        # Sample the section every 60 mm. The fore and aft cuts expose bare steel.
        stations = np.linspace(-SHEER, SHEER, 121)
        self.sweep(shell_point, stations, [(-END, 0.), (END, 0.), (END, THICK),
                                          (-END, THICK)], [SHELL, EDGE, LINING, EDGE])
        for sign in (-1, 1):
            # Deck-edge stringer with a returned lip.
            self.sweep(straight(sign*(SHEER-.014)), [-END, END],
                       flat(-.009, .040, .282, .006), [GUNWALE]*8)
            self.sweep(straight(sign*(SHEER-.047)), [-END, END],
                       flat(.259, .10, .024, .005), [CAP]*8)

        # The bar keel and its wear strip run the full length of the module.
        self.sweep(straight(0.), [-END, END],
                   [(-.046, .008-ORIGIN_Z), (.046, .008-ORIGIN_Z),
                    (.061, .025-ORIGIN_Z), (.069, -.016),
                    (.103, -.002), (.103, .006), (-.103, .006),
                    (-.103, -.002), (-.069, -.016), (-.061, .025-ORIGIN_Z)], [SHELL]*10)
        self.sweep(straight(0.), [-END, END], flat(-ORIGIN_Z, .136, .026, .006), [SOLE]*8)

        for i in range(-5, 6):
            if not i:
                continue
            # T sections run through the transverse web, clear of the openings.
            origin = straight(i*SPAN)
            outline = [(-.022, .017), (.022, .017), (.009, .031), (.009, .119),
                       (.016, .125), (.045, .125), (.048, .128), (.048, .139),
                       (.045, .142), (-.045, .142), (-.048, .139), (-.048, .128),
                       (-.045, .125), (-.016, .125), (-.009, .119), (-.009, .031)]
            self.sweep(origin, [-END, END], outline,
                       [RECESS, WELD, PLATE, WELD, PLATE, CAP, CAP, CAP, CAP,
                        CAP, CAP, CAP, PLATE, WELD, PLATE, WELD])
            # Shallow welds where the exterior plating meets.
            if abs(i) in (2, 4, 5):
                self.sweep(origin, [-END, END],
                           [(-.012, .003), (-.006, -.003), (.006, -.003), (.012, .003)],
                           [SHELL]*4, SHELL)

        # A deeper central girder rises through the transverse frames.
        self.web(lambda u, v, t: (t, u, ORIGIN_Z + v),
                 [-END, -PITCH, 0, PITCH, END], .36, .016, SPINE, True)
        self.sweep(straight(0.), [-END, END], flat(.356, .158, .026, .005), [SPINE]*8)
        for y in (-PITCH, 0, PITCH):
            self.web(lambda u, v, t: shell_point(u, t + y, v),
                     np.linspace(-SHEER+.023, SHEER-.023, 13), WEB, .012, PLATE)
            # Break at the center girder so the face bars do not obstruct its openings.
            for sign in (-1, 1):
                self.sweep(lambda t, u, v: shell_point(t, u+y, v),
                           np.linspace(.014*sign, (SHEER-.092)*sign, 61),
                           flat(WEB-.003, .104, .021, .004), [CAP]*8, CAP)

    def editable_mesh(self):
        data = bpy.data.meshes.new(NAME)
        data.from_pydata(self.pts, [], self.faces)
        data.update()
        assert not data.validate(verbose=True)
        layer = data.uv_layers.new(name="Hull UV")
        layer.data.foreach_set("uv", np.asarray(self.uv, np.float32).ravel())
        classes = data.attributes.new("Coating", "INT", "FACE")
        classes.data.foreach_set("value", self.coating)
        bm = bmesh.new()
        bm.from_mesh(data)
        assert all(e.is_manifold for e in bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        for face in bm.faces:
            face.smooth = True
        for edge in bm.edges:
            edge.smooth = edge.calc_face_angle() < .47
        bm.to_mesh(data)
        bm.free()
        obj = bpy.data.objects.new(NAME, data)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION",
                                margin=.0017, rotate=True, rotate_method="CARDINAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        data.calc_loop_triangles()
        print("Mesh triangles", len(data.loop_triangles), flush=True)
        return obj


def unwrap(data):
    """Evaluate 3D positions and coating IDs at texel centers in the atlas."""
    data.calc_loop_triangles()
    uv = np.array([p.uv for p in data.uv_layers.active.data])*SIZE - .5
    verts = np.array([v.co for v in data.vertices])
    paint = np.array([p.value for p in data.attributes["Coating"].data])
    position = np.zeros((SIZE, SIZE, 3), np.float32)
    groups = np.full((SIZE, SIZE), -1, np.int8)
    for tri in data.loop_triangles:
        corners = uv[list(tri.loops)]
        lo, bottom = np.ceil(corners.min(axis=0)).astype(int)
        hi, top = np.floor(corners.max(axis=0)).astype(int)
        if hi < lo or top < bottom:
            continue
        a, b, c = corners
        dx, dy = b-a
        ex, ey = c-a
        cross = dx*ey - ex*dy
        ys, xs = np.ogrid[bottom:top+1, lo:hi+1]
        u = ((xs-a[0])*ey - (ys-a[1])*ex) / cross
        v = ((ys-a[1])*dx - (xs-a[0])*dy) / cross
        covered = (u >= 0) & (v >= 0) & (u+v <= 1)
        area = np.s_[bottom:top+1, lo:hi+1]
        q, r, t = verts[list(tri.vertices)]
        position[area][covered] = q + u[covered, None]*(r-q) + v[covered, None]*(t-q)
        groups[area][covered] = paint[tri.polygon_index]
    return position, groups


def field(p, q, rng):
    """Aperiodic at hull scale, smoothly interpolated between noise lattice points."""
    grid = rng.standard_normal((509, 509), dtype=np.float32)
    i, j = np.floor(p).astype(np.int32), np.floor(q).astype(np.int32)
    u, v = (p - i).astype(np.float32), (q - j).astype(np.float32)
    u *= u*(3-2*u)
    v *= v*(3-2*v)
    a = grid[i % 509, j % 509]*(1-u) + grid[(i+1) % 509, j % 509]*u
    b = grid[i % 509, (j+1) % 509]*(1-u) + grid[(i+1) % 509, (j+1) % 509]*u
    return a*(1-v) + b*v


def finish(x, y, z, part):
    """Layers of marine paint over steel with burnished cuts and runoff."""
    rng = np.random.default_rng(4584)
    # Inverse of the shell section for detailing around the curved welds.
    u = np.maximum(0, abs(x)-BOTTOM)
    v = RADIUS - (z-ORIGIN_Z)
    a = np.clip(np.arctan2(u, v), 0, TURN)
    s = np.minimum(abs(x), BOTTOM) + RADIUS*a + np.maximum(0, u*cos(TURN)-v*sin(TURN))
    d = RADIUS - np.where(a < TURN, np.hypot(u, v), u*sin(TURN)+v*cos(TURN))
    dist_web = abs(y - np.round(y/PITCH)*PITCH)
    dist_beam = abs(s - np.round(s/SPAN)*SPAN)
    grain = rng.standard_normal(len(x), dtype=np.float32)
    streak = field((y+.13*x)*52, z*3, rng)
    clouds = field(3.2*x + 1.6*z, 3.8*y - 2.5*z, rng)
    scale = field(35*x+18*z, 41*y-21*z, rng)
    t = 2*clouds + 2.6*scale + 1.7*grain + 2*streak
    # RGB values are encoded directly in sRGB for the portable albedo map.
    colors = np.array([
        (166, 60, 43), (62, 100, 104), (109, 154, 151), (157, 190, 178),
        (180, 176, 159), (59, 88, 87), (206, 140, 55), (225, 216, 178),
        (66, 72, 74), (71, 101, 98)
    ], dtype=np.float32)
    color = colors[part]
    shell, lining = part == SHELL, part == LINING
    cut = (part == EDGE) | (part == SOLE)
    # Boot stripe across the topsides, with small differences between plates.
    level = z + .002 * scale
    color[shell & (level > 1.24)] = (26, 60, 76)
    color[shell & (level > 1.33) & (level < 1.405)] = (234, 221, 181)
    color[shell & (level > 1.42) & (level < 1.444)] = (201, 145, 46)
    color[shell & (level < .10)] = (94, 46, 37)
    # Dirt collects at the roots of the framing and along the welded seams.
    toe = np.exp(-np.maximum(0., np.minimum(dist_web-.012, dist_beam-.013)) * 20)
    dirt = np.where(lining, toe, 0.)
    dirt += np.where(part == PLATE, np.exp(-abs(d-.019)*22), 0.)
    dirt += np.where((part == PLATE) & (d < .132), np.exp(-dist_web*14)*.35, 0.)
    dirt += np.where((part == SPINE) & (d < .30), np.exp(-dist_web*9)*.5, 0.)
    dirt += np.where(shell & (s > 1.1), np.exp(-dist_beam*55)*.55, 0.)
    salt = shell * np.exp(-abs(z-1.24+.037*clouds)*17)
    color += (t + 6*salt + np.where(cut, 7*grain, 0.))[:, None]
    color *= 1 - .33*np.minimum(1, dirt[:, None])
    # A few oxidized chips on the enamel and exposed steel margins.
    weather = .68*scale + .35*grain + .48*clouds + .45*streak + dirt + .52*salt
    rust = (weather > 2.06) & ~cut
    color[rust] = np.array([123, 68, 42]) + 1.7*t[rust, None]
    bright = (weather > 2.46) & ~cut
    color[bright] = np.array([157, 149, 125]) + t[bright, None]
    metallic = np.where(cut | bright, 208, 10)
    rough = np.where(cut | bright, 86, 123) + 9*clouds + 5*scale + 23*dirt + 35*rust
    result = np.empty((len(x), 6), np.uint8)
    result[:, :3] = np.clip(np.rint(color / 2)*2, 0, 255)
    result[:, 3] = 255
    result[:, 4] = np.clip(np.rint(rough / 8)*8, 0, 255)
    result[:, 5] = metallic
    return result


def atlas(data):
    positions, groups = unwrap(data)
    mask = groups >= 0
    tex = np.zeros((SIZE, SIZE, 6), np.uint8)
    tex[mask] = finish(*positions[mask].T, groups[mask])
    # Extend islands into the gutter to avoid dark filtering seams.
    for _ in range(5):
        prev = mask.copy()
        for shift in (-1, 1):
            for axis in (0, 1):
                extra = np.roll(prev, shift, axis) & ~mask
                tex[extra] = np.roll(tex, shift, axis)[extra]
                mask |= extra
    return tex


def embedded_image(layer, rgb, space):
    """Write a lossless 8-bit RGB image directly into the Blender datablock."""
    def chunk(name, payload):
        return (struct.pack(">I", len(payload)) + name + payload +
                struct.pack(">I", zlib.crc32(name+payload)))
    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\x00" + row.tobytes() for row in rgb[::-1])
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(pixels, 7)) + chunk(b"IEND", b""))
    name = SLUG + "-" + layer + ".png"
    with TemporaryDirectory() as temp:
        path = Path(temp) / name
        path.write_bytes(png)
        image = bpy.data.images.load(str(path))
        image.colorspace_settings.name = space
        image.pack()
        image.filepath_raw = image.packed_files[0].filepath = "//" + name
        return image


def material(data):
    tex = atlas(data)
    mat = bpy.data.materials.new("Hull | Shipyard enamel")
    mat.use_backface_culling = True
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    base = nodes.new("ShaderNodeTexImage")
    base.location = (-635, 310)
    base.image = embedded_image("paint", tex[:, :, :3], "sRGB")
    link(base.outputs["Color"], shader.inputs["Base Color"])
    packed = nodes.new("ShaderNodeTexImage")
    packed.location = (-635, -35)
    packed.image = embedded_image("orm", tex[:, :, 3:], "Non-Color")
    separate = nodes.new("ShaderNodeSeparateColor")
    separate.location = (-330, -20)
    link(packed.outputs["Color"], separate.inputs["Color"])
    link(separate.outputs["Green"], shader.inputs["Roughness"])
    link(separate.outputs["Blue"], shader.inputs["Metallic"])
    data.materials.append(mat)
    data.attributes.remove(data.attributes["Coating"])


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 14
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1040
    scene.render.resolution_y = 820
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Overcast")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs["Color"].default_value = (.50, .68, .87, 1.)
    sky.inputs["Strength"].default_value = .48
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.0001))
    mat = bpy.data.materials.new("Slate")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.075, .106, .139, 1)
    mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .82
    bpy.context.object.data.materials.append(mat)

    def aim(obj, target):
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(5.2, -10.6, 6.8))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 6.10
    aim(camera, (0, 0, 1.27))
    scene.camera = camera
    for location, power, diameter, tint in [
            ((-3.8, -3.5, 7.8), 1020, 5, (1, .87, .74)),
            ((3.5, -4.5, 3.6), 520, 4, (.80, .91, 1)),
            ((1.7, 3.2, 5.8), 1000, 3.5, (.74, .86, 1))]:
        bpy.ops.object.light_add(type="AREA", location=location)
        lamp = bpy.context.object
        lamp.data.shape = "DISK"
        lamp.data.size = diameter
        lamp.data.energy = power
        lamp.data.color = tint
        aim(lamp, (0, 0, .65))
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    LIBRARY.parent.mkdir(exist_ok=True)
    EXPORT.parent.mkdir(exist_ok=True)
    builder = Steelwork()
    builder.hull()
    obj = builder.editable_mesh()
    material(obj.data)
    obj.asset_mark()
    obj["asset_id"] = SLUG
    obj.asset_data.description = DETAIL
    for term in TAGS:
        obj.asset_data.tags.new(term)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "TEXTURE"
                view.region_3d.view_distance = 7.1
                view.region_3d.view_location = (0, 0, 1.15)
                view.region_3d.view_rotation = Vector((-5.2, 10.6, -5.58)).to_track_quat("-Z", "Y")
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(EXPORT), use_selection=True, export_yup=True,
                              export_extras=True, export_format="GLB")
    obj.data.calc_loop_triangles()
    record = dict(id=SLUG, kind="mesh", label=NAME, description=DETAIL, tags=TAGS,
                  blender=dict(path=LIBRARY.relative_to(ROOT.parents[1]).as_posix(), object=NAME),
                  glb=EXPORT.relative_to(ROOT.parents[1]).as_posix(),
                  dimensions_m_xyz_blender=[round(n, 4) for n in obj.dimensions],
                  triangles=len(obj.data.loop_triangles), pivot="base-center")
    (ROOT / "entry.json").write_text(json.dumps(record, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(LIBRARY))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)


if __name__ == "__main__":
    main()
