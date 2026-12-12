"""Build a six-panel pilot's cap with a curved peak and sliding rear clasp."""
import json
from math import sin, cos, pi, sqrt, exp, tau
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import bmesh
from mathutils import Vector
import numpy as np

PACK = Path(__file__).resolve().parents[1]
ID = "pilot-cap"
LABEL = "Harbor Pilot Cap"
DESC = "Six-panel navy twill cap with a curved piped visor, stitched seams and a sliding brass clasp."
TAGS = ["maritime", "pilot", "headwear", "cap", "uniform"]
LIB = PACK / "library" / (ID + ".blend")
GLB = PACK / "exports" / (ID + ".glb")
PREVIEW = PACK / "preview.png"
CLOTH, BAND, CORD, THREAD, METAL, DARK, PEAK = range(7)
Z = Vector((0, 0, 1))


class Tailor:
    """Sample the sewn surfaces in millimeters and lay out their UV islands."""
    def __init__(self):
        self.points = []
        self.faces = []
        self.slots = []
        self.uv = []

    def point(self, p):
        self.points.append(Vector(p))
        return len(self.points) - 1

    def face(self, indices, slot, uv):
        self.faces.append(tuple(indices))
        self.slots.append(slot)
        self.uv.extend(uv)

    def cap(self, ring, slot, reverse=False):
        if reverse:
            ring = ring[::-1]
        origin, q = (self.points[i] for i in ring[:2])
        x = (q - origin).normalized()
        y = sum(((self.points[i]-origin).cross(self.points[j]-origin)
                 for i, j in zip(ring, ring[1:] + ring[:1])), Vector()).cross(x)
        y.normalize()
        self.face(ring, slot, [((self.points[i]-origin).dot(x),
                                (self.points[i]-origin).dot(y)) for i in ring])

    def grid(self, rows, slot, loop_u=False, loop_v=False, ends=False, panels=1):
        """Wrap across or along a profile. Divide the crown UVs along the seams."""
        grid = [[self.point(p) for p in row] for row in rows]
        if ends:
            if loop_u:
                self.cap(grid[0], slot, True)
                self.cap(grid[-1], slot)
            if loop_v:
                self.cap([row[0] for row in grid], slot)
                self.cap([row[-1] for row in grid], slot, True)
        if loop_u:
            for row in grid:
                row.append(row[0])
        if loop_v:
            grid.append(grid[0])
        width = (len(grid[0]) - 1) // panels
        height = 0
        for j, (low, high) in enumerate(zip(grid, grid[1:])):
            surface = slot(j) if callable(slot) else slot
            # Open a UV seam between the shell, the lining and the bound edge.
            if callable(slot) and j and surface != slot(j-1):
                height = 0
            next_height = height + sum((self.points[a] - self.points[b]).length
                                       for a, b in zip(low, high))/len(low)
            for k in range(panels):
                start = k * width
                def lay_out(row, h):
                    coords = [0]
                    for l in range(start, start+width):
                        coords.append(coords[-1] + (self.points[row[l+1]] - self.points[row[l]]).length)
                    return [(x - coords[-1]*.5, h) for x in coords]
                a, b = lay_out(low, height), lay_out(high, next_height)
                for i in range(width):
                    m = start+i
                    self.face((low[m], low[m+1], high[m+1], high[m]), surface,
                              (a[i], a[i+1], b[i+1], b[i]))
            height = next_height

    def rope(self, path, radius, slot, up=Z, closed=False, sides=8):
        rows = []
        for i, p in enumerate(path):
            start = path[i-1] if i or closed else p
            end = path[(i+1)%len(path)] if i+1<len(path) or closed else p
            axis = (end-start).normalized()
            a = axis.cross(up).normalized()
            b = axis.cross(a)
            rows.append([p + radius*(a*cos(tau*n/sides) + b*sin(tau*n/sides))
                         for n in range(sides)])
        self.grid(rows, slot, loop_u=True, loop_v=closed, ends=not closed)

    def sew(self, path, normal, spacing=3.65, radius=.265, slot=THREAD):
        """Accumulate the actual surface distance for a regular stitch length."""
        lengths = [0]
        for a, b in zip(path, path[1:]):
            lengths.append(lengths[-1]+(b-a).length)
        count = max(1, round(lengths[-1]/spacing))
        step = lengths[-1]/count
        i = 0
        def sample(distance):
            nonlocal i
            while i+2 < len(lengths) and lengths[i+1] < distance:
                i += 1
            return path[i].lerp(path[i+1], (distance-lengths[i])/(lengths[i+1]-lengths[i]))
        for k in range(count):
            a, b = sample((k+.09)*step), sample((k+.91)*step)
            mid = (a+b)*.5
            tang = (b-a).normalized()
            side = tang.cross(normal(mid)).normalized()
            out = side.cross(tang)
            center = mid + .085*out
            ends = [self.point(p - .11*out) for p in (a, b)]
            belt = [self.point(center + radius*d) for d in (side, -out, -side, out)]
            for l in range(4):
                x = l * radius*1.414
                w = radius*1.414
                p, q = belt[l], belt[(l+1)%4]
                self.face((p, q, ends[1]), slot, [(x, 0), (x+w, 0), (x+w*.5, step*.41)])
                self.face((q, p, ends[0]), slot, [(x+w, 0), (x, 0), (x+w*.5, -step*.41)])

    def turn(self, center, axis, profile, segments, slot, closed=False):
        x = axis.orthogonal().normalized()
        y = axis.cross(x)
        rings = [[center + radius*(cos(a)*x + sin(a)*y) + axis*z
                  for a in (tau*i/segments for i in range(segments))]
                 for radius, z in profile]
        self.grid(rings, slot, loop_u=True, loop_v=closed, ends=not closed)

    def finish(self):
        mesh = bpy.data.meshes.new(LABEL)
        floor = min(p.z for p in self.points)
        mesh.from_pydata([(p - floor*Z)*.001 for p in self.points], [], self.faces, shade_flat=False)
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        materials(mesh)
        mesh.polygons.foreach_set("material_index", self.slots)
        uv = mesh.uv_layers.new(name="Tailoring")
        uv.data.foreach_set("uv", np.asarray(self.uv, dtype=np.float32).ravel())
        # Tangent export requires triangles or quads for every surface.
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", rotate=True, rotate_method="CARDINAL",
                                margin_method="ADD", margin=.245)
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()
        return obj


def twill():
    """Create a periodic two-over-two weave using a tangent-space normal tile."""
    y, x = np.mgrid[:128, :128] * .375
    rx, ry = x%1-.5, y%1-.5
    over = (np.floor(x)+np.floor(y)) % 4 < 2
    depth = np.where(over, .5-rx*rx, .5-ry*ry)
    depth += .084*np.sin((x+y)*pi*.5)
    depth += np.random.default_rng(345).normal(0, .036, x.shape)
    normal = np.stack([np.roll(depth, 1, 1)-np.roll(depth, -1, 1),
                       np.roll(depth, 1, 0)-np.roll(depth, -1, 0),
                       np.ones_like(depth)*1.25], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    rgba = np.concatenate((.5+.5*normal, np.ones((128, 128, 1))), axis=2)
    with TemporaryDirectory() as folder:
        path = Path(folder)/"Pilot twill.png"
        tile = bpy.data.images.new("Temporary weave", 2048, 2048, alpha=False)
        tile.colorspace_settings.name = "Non-Color"
        tile.pixels.foreach_set(np.tile(rgba, (16, 16, 1)).astype(np.float32).ravel())
        tile.filepath_raw = str(path)
        tile.file_format = "PNG"
        tile.save()
        bpy.data.images.remove(tile)
        image = bpy.data.images.load(str(path))
        image.colorspace_settings.name = "Non-Color"
        image.pack()
        image.filepath_raw = "//"+path.name
        image.packed_files[0].filepath = "//"+path.name
    return image


def materials(mesh):
    weave = twill()
    for name, color, roughness, metallic, strength in (
        ("Midnight twill", (.013, .032, .072), .78, 0, .71),
        ("Grosgrain binding", (.007, .016, .035), .74, 0, .75),
        ("Wheat piping", (.82, .435, .088), .56, 0, .8),
        ("Storm blue thread", (.10, .169, .24), .67, 0, 0),
        ("Brushed brass", (.62, .338, .11), .36, .82, 0),
        ("Eyelet recess", (.002, .004, .008), .95, 0, 0),
        ("Indigo visor", (.007, .019, .046), .76, 0, .68),
    ):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1)
        mat.use_nodes = True
        tree = mat.node_tree
        shader = tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = mat.diffuse_color
        shader.inputs["Roughness"].default_value = roughness
        shader.inputs["Metallic"].default_value = metallic
        if strength:
            tex = tree.nodes.new("ShaderNodeTexImage")
            tex.image = weave
            tex.location = (-680, -100)
            bump = tree.nodes.new("ShaderNodeNormalMap")
            bump.location = (-340, -100)
            bump.inputs["Strength"].default_value = strength
            tree.links.new(tex.outputs["Color"], bump.inputs["Color"])
            tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
        mesh.materials.append(mat)


# From the lower binding to the top button, each station gives the height,
# the radius fraction, and the forward shift of the crown center.
STATIONS = [(0, 1, 0), (1, 1.006, 0), (3, 1.008, 0), (6, 1.009, 0), (13, 1.012, 0),
            (20, 1.013, .1), (29, 1.013, .7), (38, 1.008, 1.4), (49, .994, 2.3),
            (60, .967, 3.5), (71, .923, 4.6), (81, .859, 5.8), (90, .776, 6.5),
            (98, .672, 6.8), (105, .553, 6.1), (110, .424, 5.4), (114, .28, 4.7),
            (116, .144, 4.2), (116.6, .056, 4)]
ANGLES = [0, .65, 2.3, 5, 9, 14, 19, 24, 30, 36, 41, 46, 51, 55, 57.7, 59.35]
U = [k*pi/3 + a*pi/180 for k in range(6) for a in ANGLES]


def crown(a, station, lining=False):
    h, r, shift = STATIONS[station]
    f = max(0, cos(a))
    arch = 43*sqrt(max(0, 1-(sin(a)/.407)**2)) if cos(a)<0 else 0
    # The front hem sits on the visor. It gradually drops behind the temples.
    blend = min(1, max(0, (f-.012)/.48))
    blend = blend*blend*(3-2*blend)
    brim = visor_height(85*sin(a), -104*cos(a))
    base = (brim-.68)*blend + (1-blend)*(2+2.6*exp(-(cos(a)/.46)**2))
    z = h + base*(1-h/117)**1.55 + arch*(1-h/117)**2
    # Soft creases above the sweatband and puckering at each stitched dart.
    seam = (1-cos(6*a))
    pucker = -1.56*exp(-seam*225) + .72*exp(-seam*22)
    folds = (.96*sin(12*a+.08*h) + .48*sin(21*a-.06*h) + .62*cos(9*a-.17*h))
    folds *= 1.68*(1-.76*f)*min(1, h/14)*exp(-((h-25)/24)**2)
    crease = h - 27 - 8*cos(a*5+.3) - 3*sin(a*7)
    folds -= (1-.62*f)*2.55*exp(-(crease/7)**2)*(sin(5*a-.3)**2)
    relief = (folds+pucker+1.04*seam)*r
    if lining:
        relief -= 1.65*r
        z -= 1.55*(1-r)
    return Vector(((84*r+relief)*sin(a), -(103*r+relief)*cos(a)-shift, z))


def outside(p):
    return Vector((p.x, p.y*.74, max(0, p.z-39))).normalized()


def make_crown(t):
    end = len(STATIONS)
    rows = [[crown(a, n) for a in U] for n in range(end)]
    inner = [[crown(a, n, True) for a in U] for n in reversed(range(end))]
    t.grid(rows+inner, lambda j: CLOTH if j<end-1 else BAND, True, True, panels=6)
    t.turn(Vector((0, -4, 116.5)), Z, [(5, -2.5), (7.6, -1), (8, .8), (7.6, 2), (6, 3.2), (3, 3.9)],
           24, PEAK)
    for k in range(6):
        for index in (k*16-2, k*16+2):
            t.sew([r[index] for r in rows[2:-1]], outside, radius=.32)
        mid = k*16+8
        p = rows[12][mid]
        tangent = rows[12][mid+1]-rows[12][mid-1]
        up = rows[13][mid]-rows[11][mid]
        axis = tangent.cross(up).normalized()
        t.turn(p, axis, [(3.65, -.5), (3.6, .3), (3.15, .78), (2.35, .89), (1.9, .6), (1.8, -.5)],
               16, METAL, True)
        t.turn(p, axis, [(2, -.44), (2, .2)], 16, DARK)
    t.sew(rows[3]+[rows[3][0]], outside, radius=.31)
    t.rope(rows[0], 1.27, BAND, closed=True)


def visor_height(x, y):
    return 32 - 25*(x/80)**2 + .235*(y+100)


def peak(a, s, z=0):
    x = (76+3*s)*sin(a)
    y = -(97*sqrt(1-(x/84)**2)*(1-s) + (49+123*max(0, cos(a))**.78)*s)
    return Vector((x, y, visor_height(x, y)+z))


def visor(t):
    angles = [pi*(i/48-.5) for i in range(49)]
    levels = [(0, -3.3), (.2, -3.3), (.45, -3.3), (.7, -3.3), (.93, -3.3), (.99, -3.1),
              (1, -2.6), (1, -.7), (.99, -.18), (.97, 0), (.9, 0), (.82, 0), (.7, 0),
              (.58, 0), (.45, 0), (.3, 0), (.15, 0), (0, 0)]
    t.grid([[peak(a, s, z) for a in angles] for s, z in levels], PEAK, loop_v=True, ends=True)
    t.rope([peak(a, 1, -1.57) for a in angles], 1.04, CORD)
    for s in (.94, .87, .8, .73, .66):
        t.sew([peak(a, s, .06) for a in angles[1:-1]], lambda p: Z, spacing=3.8, radius=.27)


def fastener(t):
    def back(x, z, depth):
        return Vector((x, 104*sqrt(1-(x/86)**2)+depth, z))
    xs = range(-46, 47, 2)
    strap = [(3, -1.5), (2, -.6), (2, .6), (3, 1.5), (17, 1.5), (18, .6), (18, -.6), (17, -1.5)]
    t.grid([[back(x, z, d) for x in xs] for z, d in reversed(strap)], PEAK, loop_v=True, ends=True)
    for z in (4.7, 15.3):
        t.sew([back(x, z, 1.51) for x in xs], outside)
    t.grid([[back(x, z, d+3) for x in range(3, 38, 2)] for z, d in reversed(strap)],
           CLOTH, loop_v=True, ends=True)
    clasp = []
    for side in range(4):
        for i in range(5):
            a = (side+i/4)*pi/2
            x = (6 if side in (0, 3) else -6)+3*cos(a)
            z = (18 if side<2 else 2)+3*sin(a)
            clasp.append(back(x, z, 3.9))
    y = Vector((0, 1, 0))
    t.rope(clasp, 1.5, METAL, y, True)
    t.rope([back(0, z, 4.3) for z in (-.8, 20.8)], 1.25, METAL, y)


def render(scene):
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 816
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    sky = scene.world.node_tree.nodes["Background"]
    sky.inputs[0].default_value = (.68, .8, 1, 1)
    sky.inputs[1].default_value = .38
    bpy.ops.mesh.primitive_plane_add(size=15, location=(0, 0, -.0001))
    ground = bpy.data.materials.new("Backdrop")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (.32, .36, .396, 1)
    bpy.context.object.data.materials.append(ground)
    def aim(obj, point=(0, -.03, .05)):
        obj.rotation_euler = (Vector(point)-obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.camera_add(location=(.45, -.56, .355))
    camera = scene.camera = bpy.context.object
    camera.data.lens = 87
    aim(camera)
    for p, w, size, c in [
        ((-.28, -.36, .5), 5.7, .34, (1, .87, .72)),
        ((.54, -.16, .28), 2.45, .36, (.74, .87, 1)),
        ((.03, .32, .31), 5.7, .24, (.69, .81, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=p)
        light = bpy.context.object
        light.data.energy = w
        light.data.color = c
        light.data.shape = "DISK"
        light.data.size = size
        aim(light)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    for path in (LIB, GLB):
        path.parent.mkdir(exist_ok=True)
    parts = Tailor()
    make_crown(parts)
    visor(parts)
    fastener(parts)
    obj = parts.finish()
    obj.asset_mark()
    obj.asset_data.license = "MIT"
    obj.asset_data.description = DESC
    obj["asset_id"] = ID
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "MATERIAL"
                space.clip_start = .001
                view = space.region_3d
                view.view_distance = .41
                view.view_location = (0, -.03, .05)
                view.view_rotation = Vector((-.45, .53, -.31)).to_track_quat("-Z", "Y")
    obj.data.calc_loop_triangles()
    entry = {
        "id":ID, "kind":"mesh", "label":LABEL, "description":DESC, "tags":TAGS,
        "blender":{"path":LIB.relative_to(PACK.parents[1]).as_posix(), "object":LABEL},
        "glb":GLB.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender":[round(v, 4) for v in obj.dimensions],
        "triangles":len(obj.data.loop_triangles), "pivot":"headband-center",
    }
    (PACK/"entry.json").write_text(json.dumps(entry, indent=2)+"\n")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True,
                              export_yup=True, export_tangents=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)
    render(scene)
    bpy.ops.wm.open_mainfile(filepath=str(LIB))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)


if __name__ == "__main__":
    main()
