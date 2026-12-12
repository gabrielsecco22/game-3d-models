"""Construct a deck crew hard hat with a molded crown and suspended head cradle.
Blender 4.5 LTS. Construction dimensions are in millimeters, output is in meters.
"""
import json
from math import acos, atan2, cos, dist, pi, sin, sqrt, tau
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ASSET = "deck-helmet"
NAME = "Deck Crew Hard Hat"
TAGS = ["marine", "workwear", "crew", "helmet", "industrial", "headgear"]
DESCRIPTION = ("Safety-yellow hard hat with a molded peak, reflective strips, "
               "crossed suspension straps and a rear adjustment wheel.")
BLEND = ROOT / "library" / (ASSET + ".blend")
GLB = ROOT / "exports" / (ASSET + ".glb")
IMAGE = ROOT / "preview.png"

# Linear RGB, roughness and metalness
FINISH = {
    "Signal yellow": ((1.0, .443, .006), .247, 0),
    "Recess": ((.012, .016, .018), .61, 0),
    "Graphite": ((.035, .047, .063), .34, 0),
    "Reflective tape": ((.775, .86, .86), .31, .24),
    "Stainless": ((.58, .63, .64), .26, .9),
    "Webbing": ((.17, .204, .22), .79, 0),
    "Sweatband": ((.058, .065, .072), .92, 0),
}
YELLOW, VOID, GRAPHITE, TAPE, STEEL, WEAVE, FELT = FINISH


def ramp(t, a, b):
    s = max(0, min(1, (t-a)/(b-a)))
    return s*s*(3-2*s)


class Loft:
    """Build closed volumes from profiles, then pack proportional UV charts."""

    def __init__(self):
        self.points = []
        self.faces = []
        self.tex = []
        self.finish = []
        self.smooth = []

    def vertex(self, xyz):
        self.points.append(tuple(xyz))
        return len(self.points)-1

    def face(self, ids, tex, finish, smooth=True):
        self.faces.append(ids)
        self.tex.extend(tex)
        self.finish.append(list(FINISH).index(finish))
        self.smooth.append(smooth)

    def bridge(self, rings, finish, *, closed=False):
        """Cut along one meridian. Use average distances to avoid thin UV faces."""
        size = len(rings[0])
        if closed:
            rings = rings + [rings[0]]
        u = [0.]
        for i in range(size):
            u.append(u[-1]+sum(dist(self.points[r[i]], self.points[r[(i+1)%size]])
                               for r in rings)/len(rings))
        v = 0
        for row, (a, b) in enumerate(zip(rings, rings[1:])):
            next_v = v+sum(dist(self.points[x], self.points[y]) for x, y in zip(a, b))/size
            for i in range(size):
                j = (i+1) % size
                surface = finish(i, row) if callable(finish) else finish
                self.face([a[i], a[j], b[j], b[i]], [(u[i], v), (u[i+1], v),
                          (u[i+1], next_v), (u[i], next_v)], surface)
            v = next_v

    def solid(self, sections, finish, caps=None):
        rings = [[self.vertex(pt) for pt in section] for section in sections]
        self.bridge(rings, finish)
        for r, surface in zip([rings[0][::-1], rings[-1]], caps or (finish, finish)):
            points = [Vector(self.points[i]) for i in r]
            along = (points[1]-points[0]).normalized()
            across = (points[len(points)//2]-points[0]).cross(along).cross(along).normalized()
            self.face(r, [(p.dot(along), p.dot(across)) for p in points], surface, False)

    def object(self):
        mesh = bpy.data.meshes.new(NAME)
        # Pivot at the middle of the footprint, on the lowest point of the dial.
        xyz = list(zip(*self.points))
        origin = [(min(v)+max(v))*.5 for v in xyz[:2]] + [min(xyz[2])]
        local = [tuple((x-d)*.001 for x, d in zip(pt, origin)) for pt in self.points]
        mesh.from_pydata(local, [], self.faces)
        uv = mesh.uv_layers.new(name="UV0")
        for loop, xy in zip(uv.data, self.tex):
            loop.uv = (xy[0]/1000, xy[1]/1000)
        for poly, index, smooth in zip(mesh.polygons, self.finish, self.smooth):
            poly.material_index = index
            poly.use_smooth = smooth
        # Orient all closed components after building the mirrored fittings.
        bm = bmesh.new()
        bm.from_mesh(mesh)
        assert all(edge.is_manifold for edge in bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for name, (rgb, roughness, metallic) in FINISH.items():
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            mat.diffuse_color = (*rgb, 1)
            shader = mat.node_tree.nodes["Principled BSDF"]
            shader.inputs["Base Color"].default_value = (*rgb, 1)
            shader.inputs["Roughness"].default_value = roughness
            shader.inputs["Metallic"].default_value = metallic
            mesh.materials.append(mat)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION", margin=.002,
                                rotate=True, rotate_method="CARDINAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        return obj


def brow(front):
    return 36 + 7*front + 3*front*front


def shell(model):
    """Sweep a triple crest along a fan of vertical arcs from brow to neck."""
    # Abscissas are fractions of the transverse radius. Cluster samples at the
    # two corners of each raised spine so the shoulders catch narrow highlights.
    samples = [(0, 9), (.08, 8.75), (.124, 8.4), (.141, 7.8), (.155, 6.4),
               (.17, 2.15), (.182, .7), (.201, 0), (.235, 0), (.29, 0),
               (.309, .55), (.325, 3.8), (.339, 4.75), (.36, 5.1), (.383, 4.9),
               (.398, 4.2), (.417, .9), (.428, .2), (.445, 0)]
    samples.extend((sin(.46 + i*(pi*.5-.46)/15), 0) for i in range(1, 16))
    samples = [(-s, h) for s, h in reversed(samples[1:])] + samples
    meridians = 34
    boundaries = []
    for inset in (0, 3):
        grid = []
        uv = {}
        for s, height in samples:
            c = sqrt(max(0, 1-s*s))
            line = []
            for j in range(meridians+1 if c else 1):
                t = pi*j/meridians
                q, f = sin(t)*c, cos(t)*c
                end = (.25 if abs(s) < .25 else .42)
                fade = ramp(t, end, end+.27)*ramp(pi-t, .11, .39)
                rise = height*fade
                pos = ((102-inset)*s, -(119-inset+rise)*f+4*q,
                       brow(f)+(104-inset+rise)*q)
                v = model.vertex(pos)
                scale = acos(q)/sqrt(1-q*q) if q < .99999999 else 1
                uv[v] = (102*scale*s, -119*scale*f)
                line.append(v)
            grid.append(line if c else line*(meridians+1))
        for a, b in zip(grid, grid[1:]):
            for i in range(meridians):
                ids = list(dict.fromkeys([a[i], b[i], b[i+1], a[i+1]]))
                model.face(ids, [uv[k] for k in ids], YELLOW)
        boundaries.append([r[0] for r in grid] + [r[-1] for r in grid[-2:0:-1]])

    # The flare transitions to a projecting peak at the front and a rolled
    # rain channel at the sides. Both turn under into the inner shell.
    outline = [s for s, h in samples] + [s for s, h in samples[-2:0:-1]]
    rim = []
    for i, side in enumerate(outline):
        f = sqrt(max(0, 1-side*side)) * (1 if i < len(samples) else -1)
        z = brow(f)
        p = max(0, f)
        extra = 12 + 37*p**4 + 3*max(-f, 0)**2
        drop = 10 + 12*p**2 + 6*max(-f, 0)**2
        floor = z-drop
        lip = 2.3*(1-ramp(f, .35, .84))
        levels = [
            (.16, z-4), (.55, z-7), (1.2, z-8.4), (2.45, z-9.3),
            (extra*.4, z-9.5-(drop-10)*.32), (extra*.72, floor+.7+(drop-10)*.18),
            (extra-2.2, floor+1+lip*.36), (extra-1.45, floor+1.15+lip),
            (extra-.6, floor+.94+lip), (extra, floor+.3+lip),
            (extra+.18, floor-.45+lip), (extra+.18, floor-2.0),
            (extra-.16, floor-2.75), (extra-.9, floor-3.12), (extra-1.9, floor-3.14),
            (extra*.65, floor-2.45+(drop-10)*.22), (extra*.32, z-12.6-(drop-10)*.25),
            (.5, z-12.3), (-1.5, z-11.5), (-2.5, z-10.15), (-2.96, z-8)]
        rim.append([model.vertex(((102+r)*side, -(119+r)*f, h)) for r, h in levels])
    rings = [boundaries[0]]+[list(r) for r in zip(*rim)]+[boundaries[1]]
    model.bridge(rings, YELLOW)


def rectangle(w, h, rad, steps=3):
    """Rounded rectangle profile with full dimensions w and h."""
    for i, (x, y) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        for j in range(steps+1):
            u = pi*.5*(i+j/steps)
            yield (x*(w/2-rad)+rad*cos(u), y*(h/2-rad)+rad*sin(u))


def button(model, center, axis, profile, finish, count=24, grip=False):
    x = Vector((1, 0, 0)) if axis.x == 0 else Vector((0, 1, 0))
    y = axis.cross(x)
    sections = []
    for depth, radius in profile:
        points = []
        for i in range(count):
            angle = tau*i/count
            radius_i = radius + (1 if grip and i%4 in (1, 2) else 0)
            points.append(Vector(center)+axis*depth + radius_i*(x*cos(angle)+y*sin(angle)))
        sections.append(points)
    model.solid(sections, finish)


def hardware(model):
    for side in (-1, 1):
        # Slotted accessory clips with a captive pivot.
        for levels, finish in [
            ([(98, 39, 25), (104, 39, 25), (105.5, 37, 23)], YELLOW),
            ([(105, 31, 19), (107.8, 31, 19), (108.7, 29.2, 17.2)], GRAPHITE)]:
            model.solid([[(side*d, 4+u, 39+v) for u, v in rectangle(w, h, 2.8)]
                         for d, w, h in levels], finish)
        model.solid([[(side*d, 4+u, 42+v) for u, v in rectangle(24, 4, 1.65)]
                     for d in (108.45, 108.9)], VOID)
        for y in (-5, 13):
            button(model, (side*108, y, 35.8), Vector((side, 0, 0)),
                   [(0, 2), (1, 2), (1.65, 1.35)], STEEL, 12)
        # Strips of conspicuity tape wrap the curved shoulder of the hard hat.
        for angle1, angle2 in [(.44, .97), (1.01, 1.16), (2.01, 2.19), (2.23, 2.64)]:
            sections = []
            for i in range(13):
                t = angle1+(angle2-angle1)*i/12
                section = []
                for v, offset in [(0, 0), (0, 1.3), (14, 1.3), (14, 0)]:
                    angle = t+v*.003
                    q = (12+v)/104
                    r = sqrt(1-q*q)
                    f = cos(angle)*r
                    section.append((side*(101.4+offset)*sin(angle)*r,
                                    -(118.4+offset)*f+4*q, brow(f)+104*q))
                sections.append(section)
            start = len(model.faces)
            model.solid(sections, TAPE)
            for i in range(start, len(model.faces)):
                if (i-start)%4 != 1:
                    model.smooth[i] = False
        # Louver frames rise above deeply shaded slot centers.
        for k in range(4):
            sections = []
            for off, w, h in [(-1.3, 10.8, 20), (1.25, 10.4, 19.5),
                              (2.0, 9, 18), (2.1, 6.7, 15.6), (.8, 5, 14)]:
                section = []
                for u, v in rectangle(w, h, w*.42):
                    t = 1.38+.138*k + (u+v*.36)/100
                    q = (46+v)/104
                    r = sqrt(1-q*q)
                    f = cos(t)*r
                    section.append((side*(102+off)*sin(t)*r, -(119+off)*f+4*q, brow(f)+104*q))
                sections.append(section)
            model.solid(sections, lambda i,j: YELLOW if j<3 else GRAPHITE, (YELLOW, VOID))


def cradle(model):
    """Closed headband, padded forehead insert, four anchors and two cross straps."""
    def band(t, depth, lift):
        back = max(0, -cos(t))**4
        z = 32 + 5*cos(t) - back*12 - 20*back**3
        return ((83+depth)*sin(t), -(104+depth)*cos(t), z+lift)
    rings = [[model.vertex(band(tau*i/64, d, v)) for i in range(64)]
             for d, v in rectangle(3.4, 23, 1.2, 2)]
    model.bridge(rings, GRAPHITE, closed=True)
    model.solid([[band(-1.38+2.76*i/32, d-3.3, v) for d, v in rectangle(5.6, 26, 2.3, 2)]
                 for i in range(33)], FELT)
    for k in (-1, 1):
        angle = k*.84
        for t in (angle, angle+pi):
            model.solid([[band(t+u/93, depth, v+6) for u, v in rectangle(23, 18, 2)]
                         for depth in (0, 15.25)], GRAPHITE)
            x, y, z = band(t, -2, 5)
            button(model, (x, y, z), Vector((-sin(t), cos(t), 0)),
                   [(0, 3.5), (2, 3.5), (3, 2.7)], STEEL, 12)
        # Offset in height at the intersection to keep the two straps layered.
        sections = []
        for i in range(27):
            t = pi*i/26
            sections.append([((88+d)*sin(angle)*cos(t)+u*cos(angle),
                              -(109+d)*cos(angle)*cos(t)+u*sin(angle),
                              29+5*cos(t)+(78+2*k+d)*sin(t))
                             for u, d in rectangle(18, 2.3, .8, 2)])
        model.solid(sections, WEAVE)
    # Rear adjuster and knurled dial.
    axis = Vector((0, 1, 0))
    center = (0, 103, -5)
    model.solid([[(u, d, -5+v) for u, v in rectangle(w, h, 6)]
                 for d, w, h in [(100, 57, 32), (111, 57, 32), (113, 53, 28)]], GRAPHITE)
    button(model, center, axis, [(8, 14), (11, 16), (17, 16), (18, 14)], VOID, 64, True)
    button(model, center, axis, [(17, 11), (19, 11), (20, 10)], GRAPHITE)
    button(model, center, axis, [(19, 4.6), (20, 4.6), (20.7, 4)], YELLOW)


def aim(location):
    return (Vector((0, 0, .077))-Vector(location)).to_track_quat("-Z", "Y")


def preview():
    scene = bpy.context.scene
    # Let the prop rest on the front brim and rear ratchet for the studio shot.
    obj = bpy.data.objects[NAME]
    points = [v.co for v in obj.data.vertices]
    rear = min(points, key=lambda p: p.z)
    obj.rotation_euler.x = min(atan2(p.z-rear.z, rear.y-p.y)
                               for p in points if p.y < rear.y-.15)
    obj.location.z = -min((obj.rotation_euler.to_matrix()@p).z for p in points)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(IMAGE)
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (.52, .66, .89, 1)
    bg.inputs["Strength"].default_value = .32
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -.00012))
    mat = bpy.data.materials.new("Backdrop")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.045, .078, .114, 1)
    bpy.context.object.data.materials.append(mat)
    bpy.ops.object.camera_add(location=(.46, -.475, .248))
    camera = bpy.context.object
    camera.rotation_euler = aim(camera.location).to_euler()
    camera.data.lens = 69
    camera.data.shift_x = -.018
    camera.data.shift_y = -.05
    camera.data.clip_start = .01
    scene.camera = camera
    for pos, power, x, y, tone in [
        ((-.26, -.34, .56), 4.85, .37, .25, (1, .91, .8)),
        ((.2, .33, .39), 6.5, .42, .14, (.74, .87, 1)),
        ((.55, -.21, .194), 1.45, .15, .40, (.78, .9, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.shape = "RECTANGLE"
        lamp.data.size, lamp.data.size_y = x, y
        lamp.data.color = tone
        lamp.rotation_euler = aim(pos).to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = "METRIC"
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    model = Loft()
    shell(model)
    hardware(model)
    cradle(model)
    obj = model.object()
    obj.asset_mark()
    obj.asset_data.license = "MIT"
    obj.asset_data.description = DESCRIPTION
    obj["asset_id"] = ASSET
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "MATERIAL"
                view.clip_start = .001
                view.region_3d.view_distance = .45
                view.region_3d.view_location = (0, 0, .084)
                view.region_3d.view_rotation = aim((.46, -.475, .248))
    obj.data.calc_loop_triangles()
    bpy.context.view_layer.update()
    entry = {
        "id": ASSET, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(v, 5) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center"}
    (ROOT/"entry.json").write_text(json.dumps(entry, indent=2)+"\n")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    preview()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(IMAGE))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
