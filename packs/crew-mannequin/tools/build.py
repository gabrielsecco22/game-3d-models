"""Generate the Crew Mannequin in Blender 4.5 LTS.

Run blender -b -t 2 --factory-startup --python-exit-code 1 --python tools/build.py
Append -- --height 1.87 --build 1.08 to regenerate the pack at another size.
Height is standing height in metres, including boots (1.50 to 2.05, default 1.78).
Build varies the cross section of the uniform from slim (0.86) through regular
(1.00) to broad (1.18). These are art controls, not clothing measurements.

The figure faces -Y. Construction coordinates below are in mm at the default
height. Parts are modeled together as a single unrigged mesh with UV islands.
"""
import argparse
import json
from math import sin, cos, pi, tau, exp, copysign
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Vector

PACK = Path(__file__).resolve().parents[1]
ID = "crew-mannequin"
NAME = "Crew Mannequin"
DESCRIPTION = ("Adult A-pose mannequin in a navy deck coverall with a safety-orange "
               "yoke, reflective trim, cargo pockets and lace-up work boots.")
TAGS = ["crew", "mannequin", "maritime", "coverall", "A-pose", "workwear"]
BLEND = PACK / "library" / f"{ID}.blend"
GLB = PACK / "exports" / f"{ID}.glb"
PREVIEW = PACK / "preview.png"

# sRGB swatches, roughness, metalness
COLORS = {
    "Drill": ("233C56", .78, 0),
    "Canvas": ("324F68", .73, 0),
    "Guard": ("152638", .67, 0),
    "Orange": ("FA601C", .55, 0),
    "Tape": ("DBE5DC", .32, .32),
    "Binding": ("577289", .74, 0),
    "Porcelain": ("B7A696", .56, 0),
    "Hardware": ("99AFB6", .32, .82),
    "Leather": ("352D2C", .47, 0),
    "Rubber": ("171C25", .70, 0),
    "Cord": ("BD8752", .73, 0),
}
X, Y, Z = (Vector(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))


def linear(c):
    c /= 255
    return c / 12.92 if c < .04045 else ((c + .055) / 1.055) ** 2.4


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2*x)


def power(x, e):
    return copysign(abs(x)**e, x)


def interpolate(profile, height):
    for a, b in zip(profile, profile[1:]):
        if height <= b[0]:
            return [x + (y-x) * (height-a[0]) / (b[0]-a[0]) for x, y in zip(a[1:], b[1:])]
    return profile[-1][1:]


class Tailor:
    def __init__(self):
        self.vertices, self.faces, self.uv, self.slots = [], [], [], []
        self.side = 1

    def face(self, face, uv, fabric):
        self.faces.append(face)
        self.uv.extend(uv)
        self.slots.append(list(COLORS).index(fabric))

    def loft(self, rows, fabrics, bottom=True, top=True):
        """Close a run of contours, unwrap by mean arc length and split off the ends."""
        n = len(rows[0])
        rings = []
        for row in rows:
            assert len(row) == n
            rings.append(list(range(len(self.vertices), len(self.vertices)+n)))
            self.vertices.extend(Vector((self.side*x, y, z)) for x, y, z in row)
        # The mirrored leg shares the inseam vertices. Separate its UVs before
        # welding so Blender will still pack the two panels independently.
        lengths = [2000 if self.side < 0 else 0]
        for i in range(n):
            span = sum((self.vertices[r[i]] - self.vertices[r[(i+1)%n]]).length for r in rings)
            lengths.append(lengths[-1]+span/len(rows))
        v = 0
        for k, (a, b) in enumerate(zip(rings, rings[1:])):
            v1 = v + sum((self.vertices[j]-self.vertices[i]).length for i, j in zip(a, b))/n
            for i in range(n):
                j = (i+1) % n
                f = fabrics(k, i) if callable(fabrics) else fabrics
                u, u1 = lengths[i:i+2]
                self.face((a[i], a[j], b[j], b[i]), ((u, v), (u1, v), (u1, v1), (u, v1)), f)
            v = v1
        for r, close, k in [(rings[0][::-1], bottom, 0), (rings[-1], top, len(rows)-2)]:
            if close:
                radius = sum((self.vertices[r[i]]-self.vertices[r[i-1]]).length for i in range(n))/tau
                uv = [(radius*cos(i*tau/n), radius*sin(i*tau/n)) for i in range(n)]
                self.face(r, uv, fabrics(k, 0) if callable(fabrics) else fabrics)

    def round(self, sections, n, fabric, axis=X, other=Y):
        self.loft([[Vector(c)+axis*(a*cos(i*tau/n))+other*(b*sin(i*tau/n))
                    for i in range(n)] for c, a, b in sections], fabric)

    def cord(self, points, radius, material, n=6):
        path = list(map(Vector, points))
        contours = []
        for i, center in enumerate(path):
            tangent = (path[min(i+1, len(path)-1)]-path[max(i-1, 0)]).normalized()
            if i == 0:
                normal = Z if abs(tangent.z) < .94 else X
            normal = (normal - tangent * tangent.dot(normal)).normalized()
            cross = tangent.cross(normal)
            contours.append([center + radius * (normal*cos(j*tau/n)+cross*sin(j*tau/n))
                             for j in range(n)])
        self.loft(contours, material)

    def stud(self, p, normal, radius, material="Hardware"):
        t = Vector(normal).normalized()
        a = t.cross(X if abs(t.x) < .85 else Y).normalized()
        self.round([(Vector(p)+t*h, radius*s, radius*s)
                    for h, s in ((-1, .9), (1, 1), (2.2, .76))], 10, material, a, t.cross(a))

    def object(self, height, build):
        points = []
        for x, y, z in self.vertices:
            # Widen from the centre of the trunk. Translate the sleeves out at
            # the shoulders, keeping the finger lengths and boot sizes stable.
            limb = ease((z-145)/430)
            strength = (build - 1) * (.63 + .37*ease((z-700)/230))
            strength *= 1 - .86*ease((z-1410)/145)
            shift = min(abs(x), 195) * strength
            x += copysign(1, x) * (shift * limb + (1-limb)*150*strength)
            y *= 1 + strength*limb*(1 - .74*ease((abs(x)-265)/275))
            points.append(Vector((x, y, z)) * (height / 1780))
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(points, [], self.faces)
        mesh.update()
        mesh.polygons.foreach_set("material_index", self.slots)
        uv = mesh.uv_layers.new(name="UV0")
        uv.data.foreach_set("uv", [v for pair in self.uv for v in pair])
        bm = bmesh.new()
        bm.from_mesh(mesh)
        # The trouser legs share a saddle and join the lower torso here.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.000001)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        assert all(e.is_manifold for e in bm.edges)
        for f in bm.faces:
            f.smooth = len(f.verts) <= 4
        for e in bm.edges:
            e.smooth = e.calc_face_angle() < 1.06
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for label, (color, rough, metal) in COLORS.items():
            mat = bpy.data.materials.new(label)
            rgba = tuple(linear(x) for x in bytes.fromhex(color)) + (1,)
            mat.diffuse_color = rgba
            mat.use_nodes = True
            shader = mat.node_tree.nodes["Principled BSDF"]
            shader.inputs["Base Color"].default_value = rgba
            shader.inputs["Roughness"].default_value = rough
            shader.inputs["Metallic"].default_value = metal
            mesh.materials.append(mat)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION",
                                rotate=True, rotate_method="CARDINAL", margin=.0018)
        bpy.ops.uv.select_all(action="DESELECT")
        bpy.ops.uv.select_overlap(extend=False)
        edit = bmesh.from_edit_mesh(mesh)
        layer = edit.loops.layers.uv.active
        assert not any(loop[layer].select for f in edit.faces for loop in f.loops)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        obj["asset_id"] = ID
        obj["height_m"] = height
        obj["build"] = build
        bpy.context.view_layer.update()
        return obj


# Heights, lateral radius, front/back radius, fore-aft translation, squareness
TRUNK = [
    (880, 183, 130, 17, .87), (913, 188, 134, 15, .89), (963, 184, 126, 9, .9),
    (1000, 173, 115, 0, .94), (1030, 162, 107, -3, .94),
    (1055, 164, 110, -2, .94), (1070, 174, 119, -3, .9),
    (1085, 178, 120, -5, .90), (1093, 175, 115, -4, .9),
    (1121, 168, 113, -2, .95), (1165, 171, 119, -4, .95),
    (1230, 187, 128, -5, .94), (1289, 208, 137, 0, .9),
    (1348, 217, 135, 3, .88), (1355, 218, 134, 4, .88),
    (1360, 219, 134, 4, .88), (1385, 220, 128, 7, .9),
    (1392, 222, 127, 7, .9), (1423, 222, 119, 10, .91),
    (1450, 210, 106, 12, .95), (1468, 182, 96, 11, .96),
    (1489, 111, 82, 9, .98), (1504, 66, 67, 6, 1),
]


def torso(t, z, relief=0):
    a, b, cy, e = interpolate(TRUNK, z)
    wrinkle = exp(-((z-1096)/50)**2)
    swell = wrinkle*(3*sin(7*t+z*.066)+3*cos(11*t))
    return Vector(((a+relief+swell)*power(sin(t), e), cy-(b+relief+swell)*power(cos(t), e),
                   z + wrinkle*(6*cos(3*t+z*.04)+3*sin(5*t))))


def body(m):
    def textile(k, i):
        z = TRUNK[k][0]
        if z >= 1392:
            return "Orange"
        if z >= 1360:
            return "Tape" if z < 1385 else "Guard"
        if z >= 1348:
            return "Guard" if z >= 1355 else "Orange"
        return "Guard" if i in (7, 8, 23, 24) else "Drill"
    m.loft([[torso(i*tau/32, z) for i in range(32)] for z, *_ in TRUNK], textile, bottom=False)
    m.loft([[torso(i*tau/32, z, r) for i in range(32)]
            for z, r in ((1010, -1), (1011, 4), (1016, 5), (1048, 5), (1052, 3), (1053, -2))],
           lambda k, i: "Guard" if k == 2 else "Canvas")
    # Reinforced zipper placket with a contrasting central run and ring pull.
    sections = []
    for z in (918, 950, 980, 1011, 1035, 1051, 1070, 1085, 1093, 1121, 1165,
              1230, 1289, 1348, 1360, 1385, 1392, 1423, 1450, 1468):
        c = torso(0, z, 6 if 1011 <= z <= 1051 else 0)
        sections.append([c+x*X-y*Y for x, y in ((-15, -4), (-15, 2), (-13, 4), (-4, 4),
                                                 (-3, 3), (3, 3), (4, 4), (13, 4), (15, 2), (15, -4))])
    m.loft(sections, lambda k, i: "Binding" if i == 4 else "Guard")
    top = torso(0, 1453, 6)
    m.stud(top, -Y, 6)
    m.cord([top+Vector(p) for p in ((-3, 0, 0), (-5, -8, -21), (5, -8, -21), (3, 0, 0))],
           2.4, "Hardware")
    # Undershirt and raised storm collar, cut away under the chin.
    m.round([((0, 4, z), a, b) for z, a, b in ((1460, 91, 93), (1509, 80, 81),
                                                 (1522, 76, 76), (1524, 66, 68))], 28, "Guard")
    m.loft([[Vector((a*sin(t), 5-b*cos(t), z-drop*max(cos(t), 0)**6))
             for t in [i*tau/32 for i in range(32)]]
            for a, b, z, drop in ((101, 94, 1470, 26), (97, 98, 1487, 39),
                                  (91, 91, 1533, 67), (90, 90, 1539, 69), (78, 79, 1538, 68),
                                  (73, 75, 1496, 46))],
           lambda k, i: ("Canvas", "Drill", "Orange", "Canvas", "Guard")[k])


def head(m):
    # The blank resin face has a distinct brow plane, nasal bridge, jaw and chin.
    m.round([((0, y, z), x, r) for z, x, y, r in ((1465, 78, 8, 74), (1504, 65, 10, 62),
              (1540, 57, 10, 57), (1570, 56, 8, 60), (1610, 62, 1, 64))], 24, "Porcelain")
    rings = []
    for z, w, front, back, e, nose, width in [
        (1540, 17, -88, -52, .99, 0, 12), (1544, 28, -98, -29, .88, 0, 12),
        (1553, 42, -100, -2, .85, 0, 12), (1567, 54, -97, 23, .84, 0, 12),
        (1583, 63, -99, 44, .83, 1, 13), (1597, 67, -98, 59, .86, 2, 13),
        (1605, 69, -96, 71, .86, 8, 14), (1611, 71, -96, 77, .9, 20, 14),
        (1617, 73, -95, 83, .9, 21, 13), (1627, 75, -95, 89, .89, 15, 12),
        (1644, 75, -94, 95, .92, 10, 11), (1655, 75, -95, 98, .92, 7, 10),
        (1666, 77, -101, 99, .94, 3, 13), (1680, 79, -102, 99, .96, 0, 1),
        (1701, 80, -98, 96, .96, 0, 1), (1724, 77, -91, 90, 1, 0, 1),
        (1735, 74, -84, 86, 1, 0, 1), (1744, 70, -77, 79, 1, 0, 1),
        (1751, 65, -70, 73, 1, 0, 1), (1758, 58, -63, 66, 1, 0, 1),
        (1770, 43, -44, 48, 1, 0, 1), (1775, 32, -32, 36, 1, 0, 1),
        (1778, 22, -22, 26, 1, 0, 1),
        (1780, 8, -7, 11, 1, 0, 1)]:
        row = []
        for i in range(-24, 24):
            t = i*pi/24
            t -= .52*sin(t)
            x = w*power(sin(t), e)
            y = (front+back)/2-(back-front)/2*power(cos(t), e)
            if cos(t) > 0:
                y -= nose*exp(-(x/width)**2)
                y += 5.8*exp(-((z-1651)/11)**2-((abs(x)-32)/17)**2)
                y -= 3*exp(-((z-1628)/19)**2-((abs(x)-45)/20)**2)
            row.append((x, y, z))
        rings.append(row)
    m.loft(rings, "Porcelain")


def ear(m):
    # Rolled outer rim and recessed concha in a single surface.
    rings = []
    for x, a, b in ((65, 10, 20), (74, 15, 27), (82, 14, 26), (87, 11, 23),
                    (87, 8, 19), (84, 6, 14), (83, 3, 9)):
        row = []
        for i in range(16):
            t = i*tau/16
            z = b*sin(t)
            row.append((x+.15*z, -5+a*cos(t)*(1+.12*sin(t))+.21*z, 1637+z))
        rings.append(row)
    m.loft(rings, "Porcelain")


# Trouser cross sections, following the slight bend at the knee.
LEG = [
    (139, 155, 14, 59, 68), (145, 155, 14, 71, 80), (152, 154, 14, 74, 83),
    (162, 154, 16, 73, 82), (168, 154, 15, 70, 80), (183, 153, 17, 74, 85),
    (201, 153, 18, 68, 79), (218, 152, 19, 73, 83), (242, 151, 19, 72, 82),
    (249, 151, 19, 73, 83), (254, 151, 19, 73, 83), (286, 149, 20, 75, 85),
    (291, 148, 20, 75, 85), (300, 148, 20, 75, 85), (344, 146, 23, 77, 87),
    (386, 143, 19, 77, 87), (408, 142, 11, 75, 85), (427, 141, 4, 78, 87),
    (445, 139, 1, 75, 87), (486, 136, -7, 73, 87), (505, 134, -6, 76, 90),
    (529, 133, -5, 75, 88), (550, 132, -1, 77, 89), (564, 131, -3, 78, 92),
    (585, 129, -2, 75, 88), (603, 127, -2, 77, 92), (649, 121, 0, 81, 100),
    (722, 115, 0, 88, 109), (766, 108, 1, 95, 116), (785, 105, 3, 97, 118),
    (810, 102, 4, 98, 121),
]


def trouser(t, z, d=0):
    x, y, a, b = interpolate(LEG, z)
    fold = sum(exp(-((z-c)/29)**2) for c in (191, 429, 564, 790))
    dr = fold*(2.5*sin(3*t+.062*z)+2*sin(6*t-.03*z))
    dz = fold*(10*cos(t+.065*z)+6*cos(2*t-.08*z))
    return Vector((x+(a+d+dr)*sin(t), y-(b+d+dr)*cos(t), z+dz))


def leg(m):
    # The first 17 points of the top loop meet half the hip circumference.
    # The remaining seven form the shared U-shaped inseam from back to front.
    thigh = [[trouser((i-2)*tau/24, z) for i in range(24)] for z, *_ in LEG]
    saddle = [torso(i*pi/16, 880) for i in range(17)]
    saddle.extend(Vector((0, 17+130*cos(i*pi/8), 880-53*sin(i*pi/8))) for i in range(1, 8))
    thigh.append([p.lerp(q, .54) + X*(7*max(0, sin(i*pi/16))) for i, (p, q) in
                  enumerate(zip(thigh[-1], saddle))])
    thigh.append(saddle)

    def material(k, i):
        z = LEG[min(k, len(LEG)-1)][0]
        if z < 152:
            return "Guard"
        if 242 <= z < 300:
            if 254 <= z < 286:
                return "Tape"
            return "Orange" if z == 242 or z == 291 else "Guard"
        if 427 <= z < 564 and (i <= 5 or i >= 22):
            return "Guard" if z in (427, 550) or i in (5, 22) else "Canvas"
        return "Canvas" if i in (7, 8) else "Drill"
    m.loft(thigh, material, top=False)
    for z in (453, 534):
        m.cord([trouser(j*pi/12, z, 1) for j in range(-3, 4)], 1.65, "Binding")
    m.cord([trouser(pi/2, z, 1) for z, *_ in LEG[13:26]], 1.8, "Guard")
    # Diagonal front slash pocket just below the waist.
    m.cord([torso(1.41-i*.095, 893+i*12, 2) for i in range(10)], 5.8, "Guard")
    m.cord([torso(1.41-i*.095, 887+i*12, 3) for i in range(10)], 2.8, "Canvas")


def pocket(m, surface, lo, hi, flap, depth):
    """Box pleat pocket and separate flap, both curved around the shell."""
    def row(z, d, w, edge):
        return [surface(t*w, z - edge*(1-abs(t)), r) for t, r in (
            (-1, -5), (-1, d-3), (-.94, d), (-.50, d), (0, d), (.50, d), (.94, d),
            (1, d-3), (1, -5), (.5, -5), (0, -5), (-.5, -5))]
    m.loft([row(z, d, w, 0) for z, d, w in ((lo, depth-2, .78), (lo+6, depth, .97),
            (lo+12, depth, 1), ((hi+lo)/2, depth, 1), (hi-8, depth, 1), (hi, depth-2, .98))], "Canvas")
    m.loft([row(z, d, w, bevel) for z, d, w, bevel in (
        (hi-flap, depth+3, .89, 6), (hi-flap+4, depth+6, 1.02, 6),
        (hi-3, depth+5, 1.02, 0), (hi+5, depth+1, 1.0, 0), (hi+9, 4, .96, 0))],
        lambda k, i: "Guard" if k < 2 else "Drill")
    m.cord([surface(t, lo+9, depth+.35) for t in (-.83, -.5, 0, .5, .83)], 1.1, "Binding")
    center = surface(0, hi-flap+6, depth+6)
    normal = center - surface(0, hi-flap+6, 0)
    m.stud(center, normal, 4.5)
    m.cord([surface(-.68, hi+5, depth+1), surface(-.67, hi-12, depth+6)], 3, "Orange")


def trim(m):
    pocket(m, lambda t, z, d: torso(.497+.282*t, z, d), 1207, 1319, 30, 8)
    pocket(m, lambda t, z, d: trouser(1.42+.61*t, z, d), 626, 756, 34, 15)
    pocket(m, lambda t, z, d: torso(2.59+.332*t, z, d), 890, 985, 26, 7)
    # Belt loops with bartacks.
    for center in (.38, 1.48, 2.64):
        m.loft([[torso(center+t, z, d+r) for t, r in ((-.055, -4), (-.055, 1), (0, 2),
                                                    (.055, 1), (.055, -4), (0, -4))]
                for z, d in ((1004, 1), (1011, 7), (1051, 7), (1060, 0))], "Canvas")
    m.cord([torso(.99, z, 2) for z in (1121, 1165, 1230, 1289, 1348)], 2.0, "Canvas")
    # Folded lapels.
    m.loft([[Vector((x, y, z)) for x, y in [(x1, y1), ((x1+x2)/2, (y1+y2)/2-9),
                                              (x2, y2), (x2, y2+14), (x1, y1+12)]]
            for z, x1, y1, x2, y2 in ((1423, 48, -115, 54, -115), (1432, 38, -116, 62, -114),
                                      (1461, 16, -110, 89, -93), (1474, 19, -107, 100, -74),
                                      (1506, 52, -85, 90, -42), (1520, 70, -57, 86, -35))],
           "Drill")


# Distances measured along the upper arm. Positive offsets are to the back.
ARM = [
    (-64, 0, 19, 30), (-56, 0, 43, 53), (-41, 0, 62, 72), (-18, 0, 77, 84),
    (9, 1, 83, 90), (43, 2, 82, 88), (67, 2, 80, 87), (77, 2, 79, 86),
    (83, 2, 79, 86), (111, 3, 76, 82), (116, 3, 75, 81), (125, 4, 74, 80),
    (174, 6, 69, 76), (227, 8, 65, 72), (254, 11, 62, 68), (269, 13, 67, 71),
    (285, 16, 61, 67), (308, 16, 64, 70), (329, 14, 61, 66), (344, 11, 64, 68),
    (361, 8, 61, 67), (397, -2, 60, 66), (432, -12, 58, 62), (459, -21, 54, 58),
    (468, -23, 54, 58), (474, -25, 54, 58), (492, -30, 52, 56), (499, -32, 51, 55),
    (508, -34, 51, 56), (526, -38, 53, 56), (538, -42, 47, 53), (544, -44, 41, 46),
    (548, -44, 42, 47), (578, -52, 38, 43), (582, -53, 37, 42),
]
SHOULDER = Vector((193, 0, 1409))
DOWN = Vector((.582, 0, -.813)).normalized()
OUT = Vector((-DOWN.z, 0, DOWN.x))


def sleeve(t, distance, d=0):
    cy, a, b = interpolate(ARM, distance)
    fold = exp(-((distance-301)/54)**2)+.59*exp(-((distance-530)/21)**2)
    swell = 3.1*fold*cos(4*t+distance*.05)
    drift = fold*(7*sin(t+distance*.07)+4*sin(2*t-distance*.05))
    return (SHOULDER + DOWN*(distance+drift) + OUT*((a+d+swell)*cos(t))
            + Y*(cy-(b+d+swell)*sin(t)))


def arm(m):
    def cloth(k, i):
        s = ARM[k][0]
        if s < 67:
            return "Orange"
        if 83 <= s < 111 or 474 <= s < 492:
            return "Tape"
        if 116 <= s < 125 or 459 <= s < 468 or 499 <= s < 508:
            return "Orange"
        if 67 <= s < 116 or 468 <= s < 499 or s >= 544:
            return "Guard"
        if 227 <= s < 361 and 11 <= i < 19:
            return "Canvas"
        return "Drill"
    m.loft([[sleeve(i*tau/20, s) for i in range(20)] for s, *_ in ARM], cloth)
    m.cord([sleeve(0, s, 1) for s, *_ in ARM[11:24]], 1.9, "Canvas")
    m.stud(sleeve(.32, 562, .5), OUT - .32*Y, 5.2)
    hand(m)


def hand(m):
    # Palm normal faces inwards. Stagger the knuckles and gently flex each
    # digit toward the centre of the body. The thumb leaves the thenar pad.
    start = SHOULDER + DOWN*578 - Y*52
    axis = (DOWN-.25*Y-.1*OUT).normalized()
    lateral = (OUT-.31*Y).normalized()
    forward = axis.cross(lateral).normalized()
    lateral = forward.cross(axis).normalized()

    def p(d, w=0, out=0):
        return start + d*axis + forward*w + lateral*out

    m.round([(p(d, w, h), a, b) for d, w, h, a, b in (
        (-16, 0, 0, 24, 31), (5, 0, 0, 23, 31), (21, 2, 0, 21, 33), (41, 5, 0, 20, 39),
        (57, 4, -1, 21, 44), (76, 0, 0, 19, 43), (87, 1, 1, 16, 41),
        (96, 5, 1, 12, 37), (102, 14, 0, 7, 24))], 16, "Porcelain", lateral, forward)
    for d, w, length, r, spread, flex in (
        (91, 31, 78, 11, 6, .86), (94, 10, 83, 11, 1, 1),
        (90, -11, 79, 10.4, -3, 1.18), (82, -30, 66, 9.4, -9, 1.28)):
        sections = []
        for t, bend, a in ((-.09, 0, 1), (.11, 0, 1.01), (.38, 3, .86), (.48, 5, .9),
                           (.69, 11, .76), (.76, 14, .77), (.91, 21, .69), (1, 26, .37)):
            sections.append((p(d+length*t, w+spread*t, 1-bend*flex), a*r, .92*a*r))
        m.round(sections, 9, "Porcelain", lateral, forward)
    m.round([(p(d, w, h), a, b) for d, w, h, a, b in (
        (21, 20, -8, 11, 11), (36, 29, -11, 16, 14), (54, 41, -14, 15, 15),
        (70, 53, -18, 13, 13), (83, 60, -21, 12, 12), (93, 63, -25, 11, 11),
        (107, 66, -31, 9, 10), (113, 65, -33, 5, 6))], 10, "Porcelain", lateral, forward)


def boot(m):
    angle = .15
    right, back = X*cos(angle)+Y*sin(angle), Y*cos(angle)-X*sin(angle)

    def shoe(x, y, z):
        return Vector((155, 14, z))+x*right+y*back

    # Lateral width, toe and heel limits at each height.
    shell = [(7, 65, -199, 80), (11, 68, -204, 84), (19, 68, -204, 84),
             (23, 67, -202, 83), (26, 65, -200, 81), (29, 67, -200, 81),
             (32, 66, -199, 80), (35, 62, -196, 78), (55, 61, -194, 77),
             (68, 59, -188, 75), (76, 57, -177, 74), (82, 56, -142, 73),
             (88, 55, -114, 70), (101, 54, -92, 68), (119, 53, -76, 66),
             (140, 51, -63, 65), (153, 52, -61, 66), (159, 56, -62, 67),
             (173, 56, -60, 67), (178, 52, -53, 62)]

    def leather(z, a, toe, heel, t):
        x = a * power(sin(t), .64) * (1-.11*ease(.6-cos(t)))
        y = (heel+toe)/2 - (heel-toe)*power(cos(t), .64)/2
        return shoe(x, y, z)

    def panel(k, i):
        if k == 4:
            return "Cord"
        if k < 6 or k >= 16 or (min(i, 23-i) < 4 and k < 11) or 9 <= i <= 14:
            return "Rubber"
        return "Leather"
    m.loft([[leather(*row, i*tau/24) for i in range(24)] for row in shell], panel)
    # Transverse tread with angled ends. The recessed arch is free of lugs.
    for y, half in ((-176, 42), (-148, 57), (-119, 61), (-90, 62), (-61, 60),
                    (-32, 57), (11, 55), (36, 54), (61, 43)):
        m.loft([[shoe(x*(half-cut), y+dy, z) for x, dy in (
            (-1, -6), (-.8, -11), (.8, -11), (1, -6), (1, 6), (.8, 11), (-.8, 11), (-1, 6))]
                for z, cut in ((0, 2), (2, 0), (11, 0))], "Rubber")
    # Laces, eyelets and protective tongue.
    line = [(88, -114), (101, -92), (119, -76), (140, -63), (153, -61)]
    m.loft([[shoe(x, y+j, z) for x, j in ((-33, 1), (-19, -4), (0, -5), (19, -4),
                                           (33, 1), (33, 17), (-33, 17))] for z, y in line], "Rubber")
    for direction in (-1, 1):
        for i, (z, y) in enumerate(line[:-1]):
            m.stud(shoe(direction*26, y-2, z), -.88*back+.48*Z, 5.4)
            z1, y1 = line[i+1]
            m.cord([shoe(direction*26, y-4, z), shoe(0, (y+y1)/2-9, (z+z1)/2+3+2*direction),
                    shoe(-direction*26, y1-4, z1)], 2.65, "Cord")
    m.cord([shoe(0, y, z) for z, _, _, y in shell[7:16]], 5, "Leather")


def mannequin(height=1.78, build=1.0):
    m = Tailor()
    body(m)
    head(m)
    for m.side in (-1, 1):
        ear(m)
        leg(m)
        boot(m)
        arm(m)
        trim(m)
    return m.object(height, build)


def render(scene, height):
    scale = height/1.78
    scene.render.engine = "CYCLES"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 960, 1160
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(PREVIEW)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Skylight")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (.46, .60, .77, 1)
    background.inputs[1].default_value = .35
    bpy.ops.mesh.primitive_plane_add(size=250, location=(0, 0, -.0001))
    floor = bpy.data.materials.new("Studio floor")
    floor.use_nodes = True
    shader = floor.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.21, .28, .36, 1)
    shader.inputs["Roughness"].default_value = .95
    bpy.context.object.data.materials.append(floor)

    def aim(obj, target_z):
        obj.rotation_euler = (Vector((0, 0, target_z*scale))-obj.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=scale*Vector((2.3, -6.6, 2.27)))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2.04*scale
    aim(scene.camera, .88)
    for p, watts, diameter, color in (
            ((-1.95, -2.1, 3.05), 230, 1.55, (1, .85, .70)),
            ((1.5, -2.25, 1.73), 72, 1.65, (.64, .83, 1)),
            ((1.4, 1.4, 2.85), 225, 1.5, (.72, .87, 1)),
            ((-.6, 2.2, 2.4), 130, 1.8, (.91, .96, 1))):
        bpy.ops.object.light_add(type="AREA", location=scale*Vector(p))
        light = bpy.context.object
        light.data.energy = watts*scale**2
        light.data.size = diameter*scale
        light.data.shape = "DISK"
        light.data.color = color
        aim(light, 1.04)
    bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=float, default=1.78)
    parser.add_argument("--build", type=float, default=1.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    if not (1.50 <= args.height <= 2.05 and .86 <= args.build <= 1.18):
        parser.error("Choose a height in [1.50, 2.05] and build in [0.86, 1.18].")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    obj = mannequin(args.height, args.build)
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_yup=True, export_extras=True)
    obj.data.calc_loop_triangles()
    data = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(PACK.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(PACK.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(v, 5) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (PACK/"entry.json").write_text(json.dumps(data, indent=2)+"\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "MATERIAL"
                view = space.region_3d
                view.view_distance = args.height*1.69
                view.view_location.z = args.height*.5
                view.view_rotation = Vector((-.32, 1, -.12)).to_track_quat("-Z", "Y")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    render(scene, args.height)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
