"""Original compact inboard diesel model. Run in Blender 4.5 LTS.

Dimensions below are in millimetres. The shaft coupling faces +Y, over a
44.2 mm socket. Its mating face is at (0, 429.405, 145) relative to the base
centre. The 48-sided bore admits a nominal 44 mm shaft to a depth of 70 mm.
"""
import json
from math import acos, atan2, cos, sin, tau
from pathlib import Path

import bpy
from mathutils import Vector as V


ROOT = Path(__file__).resolve().parents[1]
ID = "marine-diesel"
NAME = "Four-Cylinder Marine Diesel"
DETAIL = ("Compact inboard engine with a heat exchanger, belt drive, four injector "
          "lines and a 44.2 mm shaft socket facing +Y, 145 mm above the mounts.")
TAGS = ["marine", "engine", "inboard", "diesel", "propulsion", "machinery"]
LIBRARY = ROOT / "library" / (ID + ".blend")
EXPORT = ROOT / "exports" / (ID + ".glb")
IMAGE = ROOT / "preview.png"

# Enamel, elastomers and metals. Colors are linear for both Cycles and glTF.
FINISHES = [
    ("Lagoon enamel", (.018, .235, .207), .19, .32),
    ("Ocean castings", (.012, .098, .099), .25, .41),
    ("Graphite", (.030, .042, .051), .36, .32),
    ("Neoprene", (.010, .015, .019), .01, .54),
    ("Satin steel", (.42, .49, .52), .84, .26),
    ("Aluminium", (.41, .45, .45), .56, .38),
    ("Brass", (.60, .327, .102), .78, .30),
    ("Service yellow", (.97, .44, .018), .14, .30),
    ("Ivory enamel", (.84, .817, .714), .14, .30),
]
TEAL, DARK, GRAY, RUBBER, STEEL, ALU, BRASS, GOLD, IVORY = range(len(FINISHES))

X, Y, Z = (V(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
verts, faces, texcoords, materials = [], [], [], []


def face(indices, uv, mat):
    faces.append(indices)
    texcoords.extend(uv)
    materials.append(mat)


def loft(rows, coords, mat, loop=False):
    """Bridge rings and unwrap the curved surface into a proportional strip."""
    n = len(rows[0])
    rings = []
    for row in rows:
        rings.append(list(range(len(verts), len(verts) + n)))
        verts.extend(row)
    steps = len(rows) if loop else len(rows) - 1
    width = [0]
    for j in range(n):
        width.append(width[-1] + sum((r[(j+1) % n] - r[j]).length for r in rows) / len(rows))
    v = 0
    for i in range(steps):
        k = (i+1) % len(rows)
        d = sum((p - q).length for p, q in zip(rows[i], rows[k])) / n
        for j in range(n):
            s = (j+1) % n
            face((rings[i][j], rings[i][s], rings[k][s], rings[k][j]),
                 [(width[j], v), (width[j+1], v), (width[j+1], v+d), (width[j], v+d)], mat)
        v += d
    if not loop:
        face(rings[0][::-1], [(x, -y) for x, y in coords[0][::-1]], mat)
        face(rings[-1], coords[-1], mat)


def profile(p, axis, levels, mat, n=20, straight=None, phase=0, loop=False):
    """Turn a height/radius profile. Optional straight spans form rounded boxes."""
    a = axis.normalized()
    b = X if abs(a.x) < .99 else Y
    c = a.cross(b).normalized()
    b = c.cross(a)
    rows, uv = [], []
    for h, radius in levels:
        ring = []
        for i in range(n):
            if straight:
                q, step = divmod(i, n // 4)
                t = (q + step / (n // 4 - 1)) * tau/4
                x = straight[0] * (1 if q in (0, 3) else -1)
                y = straight[1] * (1 if q < 2 else -1)
            else:
                t = tau*i/n + phase
                x = y = 0
            ring.append((x + radius*cos(t), y + radius*sin(t)))
        rows.append([V(p) + a*h + b*u + c*v for u, v in ring])
        uv.append(ring)
    loft(rows, uv, mat, loop)


def box(p, size, mat, r=3, bevel=1, n=8, axis=Z):
    w, d, h = [x * .5 for x in size]
    assert min(w, d) > r > bevel and h > bevel, (p, size)
    levels = [(-h + bevel, r), (h - bevel, r)]
    if bevel:
        levels = [(-h, r-bevel)] + levels + [(h, r-bevel)]
    profile(p, axis, levels, mat, n, (w-r, d-r))


def pin(p, axis, h, r, mat, n=12, bevel=0):
    levels = [(0, r), (h, r)]
    if bevel:
        levels = [(0, r-bevel), (bevel, r), (h-bevel, r), (h, r-bevel)]
    profile(p, axis, levels, mat, n)


def bolt(p, axis=Z, r=7, mat=STEEL, washer=False):
    pos = V(p) - axis*.5
    if washer:
        pin(pos, axis, .38*r, 1.38*r, GRAY, 10)
        pos += axis * (.33*r)
    profile(pos, axis, [(0, r), (.68*r, r), (.87*r, .81*r)], mat, 6, phase=sum(p)*.08)


def pipe(points, radius, mat, bend=22, n=10):
    """Fillet polyline elbows and parallel-transport the section along the hose."""
    p = list(map(V, points))
    spine = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        d = min(bend, (b-a).length*.46, (c-b).length*.46)
        u, v = b+(a-b).normalized()*d, b+(c-b).normalized()*d
        for j in range(5):
            t = j/4
            spine.append(u*(1-t)**2 + 2*t*(1-t)*b + v*t*t)
    spine.append(p[-1])
    section = [(cos(i*tau/n)*radius, sin(i*tau/n)*radius) for i in range(n)]
    rows = []
    for i, center in enumerate(spine):
        a = (spine[min(i+1, len(spine)-1)] - spine[max(i-1, 0)]).normalized()
        if i == 0:
            b = X if abs(a.x) < .9 else Y
        c = a.cross(b).normalized()
        b = c.cross(a)
        rows.append([center + b*u + c*v for u, v in section])
    loft(rows, [section, section], mat)


def block():
    # A stepped oil pan, crankcase rails, recessed cylinder flanks and head gasket.
    box((0, 0, 94), (240, 457, 100), DARK, 24, 9, 16)
    box((0, 0, 140), (289, 505, 17), TEAL, 20, 3, 12)
    box((0, 0, 152), (283, 499, 10), RUBBER, 18, 1)
    box((0, 0, 220), (279, 495, 133), TEAL, 22, 7, 12)
    box((0, 0, 343), (237, 484, 141), DARK, 16, 6)
    for side in (-1, 1):
        for y in (-204, -102, 0, 102, 204):
            box((side*123, y, 340), (28, 25, 138), TEAL, 5)
            bolt((side*139, y, 181), side*X)
        box((side*128, 0, 279), (37, 483, 15), TEAL)
    box((0, 0, 411), (285, 506, 22), TEAL, 22, 3, 12)
    box((0, 0, 425), (274, 496, 9), RUBBER, 20, 1)
    box((0, 0, 461), (275, 498, 69), TEAL, 17, 5, 12)
    box((0, 0, 498), (186, 457, 9), RUBBER, 22, 1, 12)
    # Cam cover with a machined crown, raised fins and locking oil filler.
    profile((0, 0, 500), Z, [(0, 33), (10, 33), (14, 27), (53, 22), (64, 16), (69, 8)],
            GRAY, 20, (63, 201))
    box((0, 46, 569), (107, 331, 5), DARK, 16, 1, 16)
    for x in (-32, 0, 32):
        box((x, 46, 573), (8, 313, 5), ALU, 3, 1)
    for x in (-70, 70):
        for y in (-192, -66, 66, 192):
            bolt((x, y, 568), Z, 6, STEEL, True)
    pin((0, -167, 568), Z, 12, 34, RUBBER, 22, 2)
    pin((0, -167, 578), Z, 13, 32, GOLD, 16, 2)
    box((0, -167, 594), (15, 60, 13), GOLD, 4, 2)
    # Engine beds with isolators, through studs and leveling nuts.
    for side in (-1, 1):
        for y in (-194, 194):
            x = side * 214
            box((x, y, 8), (126, 86, 16), GRAY, 18, 3, 12)
            for dx in (-47, 47):
                bolt((x+dx, y, 16), Z, 9)
            profile((x, y, 14), Z, [(0, 36), (7, 39), (14, 39), (43, 29), (51, 29)],
                    RUBBER, 14)
            pin((x, y, 60), Z, 9, 34, STEEL, 14, 2)
            pin((x, y, 68), Z, 66, 11, STEEL)
            box((181*side, y, 102), (140, 70, 24), TEAL, 11, 3)
            box((139*side, y, 125), (67, 70, 60), TEAL, 13, 4)
            bolt((x, y, 114), Z, 16, ALU, True)


def gearbox():
    profile((0, 243, 211), Y,
            [(0, 173), (16, 173), (22, 164), (67, 156), (84, 134)], DARK, 32)
    for j in range(12):
        angle = tau*(j+.5)/12
        dx, dz = cos(angle), sin(angle)
        bolt((159*dx, 264, 211+159*dz), Y, 9)
        pipe([(149*dx, 263, 211+149*dz), (146*dx, 315, 211+146*dz)], 14, TEAL, n=6)
    box((0, 361, 197), (215, 252, 117), TEAL, 46, 9, 20, Y)
    for y in (327, 398):
        box((0, y, 197), (233, 267, 16), DARK, 53, 3, 16, Y)
    for x in (-91, 91):
        for z in (113, 197, 281):
            bolt((x, 420, z), Y, 7)
    pin((0, 409, 252), Y, 25, 45, DARK, 20, 4)
    bolt((0, 434, 252), Y, 15, BRASS)
    # Hollow output hub. The socket extends into the transmission casing.
    profile((0, 0, 145), Y,
            [(418, 60), (423, 69), (433, 69), (437, 43), (466, 43),
             (470, 75), (487, 75), (490, 72), (490, 26), (487, 22.1), (418, 22.1)],
            STEEL, 48, loop=True)
    for i in range(6):
        t = tau*i/6
        bolt((57*cos(t), 470, 145+57*sin(t)), -Y, 9, GRAY)


def belt(centers):
    """Outer tangents between unequal pulleys, traversed CCW in the XZ plane."""
    angles, rings = [], []
    for (x, z, r), (u, v, s) in zip(centers, centers[1:] + centers[:1]):
        angles.append(atan2(v-z, u-x) - acos((r-s)/((u-x)**2+(v-z)**2)**.5))
    for i, (x, z, radius) in enumerate(centers):
        start, arc = angles[i-1], (angles[i]-angles[i-1]) % tau
        steps = int(arc*6)+1
        for j in range(steps+1):
            t = start + j*arc/steps
            rings.append([V((x+r*cos(t), y, z+r*sin(t))) for r, y in (
                (radius, -347), (radius+8, -347), (radius+8, -327), (radius, -327))])
    loft(rings, None, RUBBER, True)


def accessories():
    box((0, -260, 312), (264, 335, 54), TEAL, 53, 7, 16, -Y)
    centers = [(0, 209, 84), (181, 385, 32), (-25, 438, 57)]
    for i, (x, z, r) in enumerate(centers):
        pin((x, -277, z), -Y, 48, r*.86, DARK, 18, 6)
        profile((x, 0, z), -Y,
                [(316, r), (320, r+5), (325, r+5), (326, r), (348, r),
                 (349, r+5), (353, r+5), (355, r+2), (355, r*.75),
                 (350, r*.67)], GRAY, 24)
        pin((x, -349, z), -Y, 9, r*.47, STEEL, 16, 1)
        bolt((x, -358, z), -Y, 13)
        if i != 1:
            for j in range(4):
                a = tau*j/4
                bolt((x+r*.33*cos(a), -358, z+r*.33*sin(a)), -Y, 5, BRASS)
    # Crank and pump stiffening lips, painted timing case and inspection plugs.
    for x, z, r in (centers[0], centers[2]):
        profile((x, -354, z), -Y,
                [(0, r*.83), (2, r*.83), (4, r*.82), (4, r*.75), (0, r*.75)],
                DARK, 24, loop=True)
    for x, z in ((-101, 396), (108, 391), (101, 233), (-107, 212), (73, 445)):
        bolt((x, -287, z), -Y, 8, ALU, True)
    pin((39, -286, 335), -Y, 13, 32, DARK, 20, 3)
    bolt((39, -299, 335), -Y, 15, BRASS, True)
    belt(centers)
    # Split cast aluminium alternator cage and copper windings.
    p = (181, -157, 385)
    pin(p, -Y, 130, 57, GRAY, 20)
    pin((181, -184, 385), -Y, 77, 59, BRASS, 20)
    for y in (-151, -205, -268):
        pin((181, y, 385), -Y, 24, 66, ALU, 20, 4)
    for i in range(16):
        a = i*tau/16
        x, z = 181 + 60*cos(a), 385 + 60*sin(a)
        pin((x, -169, z), -Y, 108, 6, ALU, 6)
    box((144, -211, 306), (103, 51, 39), DARK, 9, 3)
    bolt((196, -211, 306), X, 11)
    for i in range(8):
        t = i*tau/8
        bolt((181+49*cos(t), -292, 385+49*sin(t)), -Y, 6)
    # Raw water pump, bronze front access plate, and barb.
    pin((-139, -202, 293), -Y, 96, 46, DARK, 16, 4)
    pin((-139, -295, 293), -Y, 12, 49, BRASS, 18, 2)
    for i in range(6):
        t = i*tau/6
        bolt((-139+38*cos(t), -307, 293+38*sin(t)), -Y, 6)
    pipe([(-139, -263, 275), (-139, -263, 200), (-201, -263, 200)], 15, BRASS, 32)
    profile((-194, -263, 200), -X, [(0, 16), (10, 18), (34, 18), (34, 12), (0, 12)],
            BRASS, 16, loop=True)


def service():
    # Pump, filter heads and spun steel cans.
    box((152, -42, 363), (91, 188, 76), TEAL, 14, 5, 12)
    box((196, -42, 363), (146, 50, 11), DARK, 8, 2, 12, X)
    for y in (-101, 17):
        for z in (350, 376):
            bolt((202, y, z), X, 5)
    pin((178, -55, 362), Y, 205, 11, BRASS)
    box((162, 146, 356), (106, 185, 41), DARK, 12, 3)
    for y in (102, 201):
        p = (187, y, 0)
        profile(p, Z, [(192, 33), (196, 39), (204, 42), (323, 42), (327, 44), (335, 44)],
                IVORY, 20)
        pin((187, y, 294), Z, 14, 42.6, TEAL, 20)
        pin((187, y, 286), Z, 5, 42.6, DARK, 20)
        pin((187, y, 334), Z, 27, 46, TEAL, 20, 4)
        bolt((187, y, 376), Z, 11, BRASS, True)
        bolt((187, y, 192), -Z, 10, GRAY)
    # Each delivery line has its own pair of hex compression fittings.
    for i, y in enumerate((-168, -56, 56, 168)):
        py = -102+40*i
        x = 186 + 12*i
        pin((172, py, 399), Z, 20, 12, BRASS, 6)
        pin((172, py, 418), Z, 6, 8, STEEL, 10)
        pin((112, y, 490), Z, 17, 13, GRAY, 10)
        pin((112, y, 506), Z, 11, 11, BRASS, 6)
        h = 473+11*i
        pipe([(172, py, 420), (172, py, h-18), (x, py, h),
              (x, y, 519), (x, y, 543), (112, y, 543),
              (112, y, 514)], 4.2, STEEL, 23, 8)
        pin((112, y, 515), Z, 8, 7.5, STEEL, 10)
    # Flexible return and oil dipstick.
    pipe([(171, 203, 365), (171, 234, 405), (130, 237, 413)], 9, RUBBER)
    # Cast access ribs, filters with rolled rims and a return-gallery fitting.
    for y in (-76, -54, -32, -10):
        box((202, y, 363), (6, 35, 6), TEAL, 2, 1, axis=X)
    for y in (102, 201):
        pin((187, y, 315), Z, 8, 43, ALU, 20)
    pin((129, -23, 231), X, 20, 22, DARK, 16, 3)
    bolt((149, -23, 231), X, 14, STEEL, True)
    box((143, -5, 267), (15, 285, 14), DARK, 5, 2)
    pipe([(112, -65, 186), (203, -65, 186), (230, -65, 317)], 7, STEEL)
    pin((230, -65, 292), Z, 14, 10, GRAY)
    pin((230, -65, 304), Z, 22, 10, GOLD)
    profile((230, -65, 343), X,
            [(-5, 17), (-5, 21), (-2, 24), (2, 24), (5, 21),
             (5, 17), (2, 14), (-2, 14)], GOLD, 16, loop=True)


def cooling():
    # Water-cooled manifold below a long shell-and-tube heat exchanger.
    for y in (-165, -55, 55, 165):
        box((-141, y, 460), (72, 62, 20), GRAY, 11, 2, 8, -X)
        # Constant-radius elbows keep the inside wall clear of itself.
        rim = [(26*cos(i*tau/10), 26*sin(i*tau/10)) for i in range(10)]
        rows = [[V((-145, y+u, 454-v)) for u, v in rim]]
        for i in range(7):
            angle = i*tau/24
            rows.append([V((-152-(40-v)*sin(angle), y+u, 414+(40-v)*cos(angle)))
                         for u, v in rim])
        rows.append([V((-192+v, y+u, 351)) for u, v in rim])
        loft(rows, [rim, rim], ALU)
    pin((-192, -193, 353), Y, 432, 42, DARK, 20, 6)
    pipe([(-192, 215, 353), (-192, 307, 353), (-192, 328, 429), (-192, 407, 429)],
         33, ALU, 43, 14)
    profile((-192, 396, 429), Y, [(0, 40), (14, 40), (17, 37), (63, 37),
            (64, 32), (64, 28), (0, 28)], RUBBER, 18, loop=True)
    pin((-192, 421, 429), Y, 12, 38, STEEL, 18)
    for y in (-126, 129):
        box((-144, y, 483), (124, 43, 54), TEAL, 9, 2)
        pin((-188, y, 491), Y, 25, 70, STEEL, 22, 2)
    pin((-188, -201, 491), Y, 420, 66, TEAL, 24, 3)
    for side in (-1, 1):
        y = -198 if side == -1 else 215
        profile((-188, y, 491), side*Y,
                [(0, 73), (10, 73), (13, 65), (28, 62), (35, 53)], DARK, 24)
        pin((-188, y+33*side, 491), side*Y, 7, 44, TEAL, 20, 2)
        for i in range(6):
            a = tau*i/6
            bolt((-188+48*cos(a), y+35*side, 491+48*sin(a)), side*Y, 7)
    pin((-188, -71, 543), Z, 34, 23, DARK, 16)
    pin((-188, -71, 573), Z, 16, 33, STEEL, 16, 3)
    box((-188, -71, 580), (80, 25, 12), STEEL, 8, 2)
    pin((-188, -71, 588), Z, 3, 21, GOLD, 16)
    pipe([(-188, -230, 491), (-188, -295, 491), (-62, -295, 491), (-25, -295, 441)],
         21, RUBBER, 57, 14)
    for x in (-145, -100):
        pin((x, -295, 491), X, 12, 22.6, STEEL, 14)
    pipe([(-139, -249, 310), (-139, -249, 373), (-192, -166, 375)], 15, RUBBER)
    # Starter, solenoid and cable on the port flank.
    pin((-163, -80, 218), Y, 287, 43, GRAY, 18, 5)
    for y in (-60, 165):
        pin((-163, y, 218), Y, 32, 46, ALU, 18, 3)
    pin((-163, 88, 272), Y, 99, 21, DARK, 14, 4)
    pin((-163, 74, 272), Y, 20, 9, BRASS, 8)
    pipe([(-163, 77, 272), (-163, 12, 272), (-131, -18, 224)], 6, RUBBER, n=8)


def build():
    for part in (block, gearbox, accessories, service, cooling):
        part()
        print(part.__name__, sum(len(f)-2 for f in faces))
    limits = [tuple(v[i] for v in verts) for i in range(3)]
    shift = V([(min(a)+max(a))/2 for a in limits[:2]] + [min(limits[2])])
    outlet = V((0, 490, 145)) - shift
    assert (outlet - V((0, 429.405, 145))).length < .001
    mesh = bpy.data.meshes.new(NAME)
    mesh.from_pydata([(v-shift)*.001 for v in verts], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(NAME, mesh)
    bpy.context.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for label, color, metal, rough in FINISHES:
        material = bpy.data.materials.new(label)
        material.diffuse_color = (*color, 1)
        material.use_nodes = True
        inputs = material.node_tree.nodes["Principled BSDF"].inputs
        inputs["Base Color"].default_value = (*color, 1)
        inputs["Metallic"].default_value = metal
        inputs["Roughness"].default_value = rough
        mesh.materials.append(material)
    for face, slot in zip(mesh.polygons, materials):
        face.material_index = slot
        face.use_smooth = True
    mesh.set_sharp_from_angle(angle=.68)
    uv = mesh.uv_layers.new(name="UV0")
    for loop, pair in zip(uv.data, texcoords):
        loop.uv = (pair[0]*.001, pair[1]*.001)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(shape_method="AABB", margin_method="FRACTION",
                            margin=.0012, rotate=True, rotate_method="CARDINAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.asset_mark()
    obj.asset_data.description = DETAIL
    obj["asset_id"] = ID
    obj["shaft_center_blender_m"] = [round(value * .001, 6) for value in outlet]
    obj["shaft_socket_diameter_m"] = .0442
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    return obj


TARGET = V((0, -.063, .239))
VIEW = V((1.85, -1.70, 1.32))


def studio(scene):
    scene.render.engine = "CYCLES"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.cycles.device = "CPU"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 1050
    scene.render.resolution_y = 895
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(IMAGE)
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (.46, .60, .82, 1)
    bg.inputs["Strength"].default_value = .46
    bpy.ops.mesh.primitive_plane_add(size=100, location=(0, 0, -.0001))
    mat = bpy.data.materials.new("Backdrop")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.047, .064, .088, 1)
    bpy.context.object.data.materials.append(mat)
    bpy.ops.object.camera_add(location=VIEW)
    scene.camera = bpy.context.object
    scene.camera.data.lens = 80
    scene.camera.rotation_euler = (TARGET-VIEW).to_track_quat("-Z", "Y").to_euler()
    for pos, energy, size, color in (
        ((1, -1.2, 2.2), 108, 1.4, (1, .91, .79)),
        ((-1.45, -.7, 1.1), 54, .85, (.62, .79, 1)),
        ((-.1, 1.4, 1.8), 145, .88, (.76, .91, 1)),
        ((1.8, .55, .7), 45, 1.0, (1, .79, .58)),
    ):
        bpy.ops.object.light_add(type="AREA", location=pos)
        lamp = bpy.context.object
        lamp.data.energy = energy
        lamp.data.color = color
        lamp.data.size = size
        lamp.rotation_euler = (TARGET-lamp.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    obj = build()
    EXPORT.parent.mkdir(exist_ok=True)
    LIBRARY.parent.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(EXPORT), use_selection=True,
                              export_extras=True, export_yup=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DETAIL, "tags": TAGS,
        "blender": {"path": LIBRARY.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": EXPORT.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(v, 4) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "MATERIAL"
                space.region_3d.view_rotation = (TARGET-VIEW).to_track_quat("-Z", "Y")
                space.region_3d.view_distance = 1.59
                space.region_3d.view_location = TARGET
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)
    studio(scene)
    bpy.ops.wm.open_mainfile(filepath=str(LIBRARY))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(IMAGE))
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY), compress=True)


if __name__ == "__main__":
    main()
