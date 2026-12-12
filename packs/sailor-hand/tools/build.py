"""Generate an original right hand in a relaxed pose for Blender 4.5 LTS."""
from pathlib import Path
from tempfile import TemporaryDirectory
from math import pi, tau, sin, cos, exp, radians
import json
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector, Quaternion

ROOT = Path(__file__).resolve().parents[1]
KEY = 'sailor-hand'
LABEL = "Sailor's Right Hand"
TEXT = ('Relaxed right hand with worn nails, a wave tattoo and a navy work shirt cuff. '
        'Static mesh with its pivot at the sleeve opening.')
TAGS = ['crew', 'sailor', 'hand', 'right hand', 'tattoo', 'workwear']
BLEND = ROOT / 'library' / (KEY + '.blend')
GLB = ROOT / 'exports' / (KEY + '.glb')
PREVIEW = ROOT / 'preview.png'
SKIN, NAIL, CLOTH, ORANGE, BRAID, SNAP, LIP = range(7)
SIZE = 2048


class Hand:
    """Loft a closed control cage in millimeters. +Y points toward the fingers."""

    def __init__(self):
        self.points, self.faces, self.slots, self.marks = [], [], [], []

    def vertex(self, point, marks=(0, 0, 0)):
        self.points.append(Vector(point))
        self.marks.append(marks)
        return len(self.points) - 1

    def face(self, ids, slot=SKIN):
        self.faces.append(ids)
        self.slots.append(slot)

    def bridge(self, a, b, slot=SKIN, cutout=False, nail=False):
        for i in range(len(a)):
            if cutout and i >= len(a) - 2:
                continue
            j = (i + 1) % len(a)
            self.face([a[i], a[j], b[j], b[i]], NAIL if nail and i in (1, 2) else slot)

    def palm(self):
        # Axis, center, half width, back height, heel depth, cupping, tendon relief.
        rows = [
            (26, 0, 31, 20, 21, 0, 0), (47, 0, 31, 20, 21, 0, 0),
            (57, 0, 32, 21.5, 22.5, 0, 0), (69, 0, 31, 21, 22, 0, 0),
            (78, 0, 31, 21, 21, 0, .1), (85, .2, 33, 21, 21, .2, .15),
            (92, 0, 33, 20, 21, .4, .25), (102, 0, 35, 19, 21, .7, .4),
            (115, -.4, 38, 18, 20, 1, .65), (130, -.3, 41, 17, 18, 1, .9),
            (143, .2, 43, 16, 16, 1, 1.1), (155, .5, 44, 15, 15, 1, 1.6),
            (164, .5, 44, 15, 15, 1, 2.2), (171, .5, 44, 13, 14, 1, 1.5),
            (178, .5, 44, 11.7, 12, 1, .6),
        ]
        base = 6
        rings = []
        for k, (y, cx, width, high, low, bow, ridges) in enumerate(rows):
            row = []
            for i in range(36):
                mid = i in (17, 35)
                top = i < 17
                col = i if top else (16 if i == 17 else max(0, 34 - i))
                q = col / 8 - 1
                p = .73 * q + .27 * sin(q * pi / 2)
                f = max(0., min(1., (y - 104) / 70))
                # Metacarpal heads form an asymmetric arc, with a shorter fifth ray.
                u = p * (1-f) + f * (q + .057 * (1 - q*q))
                x = cx + width * u * (1.05 if mid else .97)
                if not mid and col in (0, 16):
                    x += q * f * .9
                z = -bow * (5 * u*u + 2.2*u)
                reach = y + f*f * (1.4 - 7 * u*u - 3.2*u)
                edge = 1 - (.34 - .12*f) * abs(q)**5
                crest = -cos(col*pi/2)
                if top:
                    z += high * edge + ridges * crest
                    z += 2.3 * exp(-((y-85)/7)**2 - ((u-.84)/.25)**2)
                elif not mid:
                    z -= low * edge
                    z -= 6.5 * exp(-((y-118)/28)**2 - ((u+.63)/.32)**2)
                    z += 6.0 * exp(-((y-138)/27)**2 - (u/.46)**2)
                if y > 167 and col in (4, 8, 12):
                    z *= 1 - .022 * (y-167)
                    reach -= 1.8
                if k in (7, 8, 9) and i == 35:
                    row.append(None)
                else:
                    row.append(self.vertex((x, reach, z), (0, 1 if top else 0 if mid else -1, 0)))
            if rings:
                self.bridge(rings[-1], row, cutout=base < k <= base + 4)
            else:
                self.face(row[::-1])
            rings.append(row)

        # Share the web edges of adjacent digits with the palm and with each other.
        last = rings[-1]
        webs = [last[-1]]
        for j in (4, 8, 12):
            a, b = self.points[last[j]], self.points[last[34-j]]
            webs.append(self.vertex((a + b) / 2 + Vector((0, 1.7, 0))))
        webs.append(last[17])
        # Proximal knuckle, spread, curl, length, width, rotation.
        fingers = [
            ((-31.5, 166, 1.0), -9.0, 4, 80, 10.3, -7),
            ((-8.2, 169, 2.1), -2.0, 7, 88, 10.6, -2),
            ((13.4, 165, -.4), 4.7, 10, 81, 9.65, 4),
            ((32.8, 158.7, -4.8), 12, 13, 67.5, 8.45, 10),
        ]
        for j, settings in enumerate(fingers):
            start = 4*j
            loop = last[start:start+5] + [webs[j+1]] + last[30-start:35-start] + [webs[j]]
            self.digit(loop, j, *settings)

        window = [rings[base+j][0] for j in range(5)] + [rings[base+4][-1]]
        window += [rings[base+j][-2] for j in range(4, -1, -1)] + [rings[base][-1]]
        self.digit(window, 4, (-31, 116, -5), -46, 17, 89, 12.2, 52)

    def digit(self, loop, index, root, spread, curl, length, radius, roll):
        # Values follow the phalanges. Extra stations define cuticle, nail and free edge.
        thumb = index == 4
        sections = [
            (.215, 1, 1.0), (.295, .968, .925), (.377, .91, .893),
            (.42, .954, .94), (.453, .96, .977), (.491, .902, .90),
            (.55, .844, .824), (.622, .842, .817), (.677, .783, .773),
            (.714, .802, .801), (.739, .83, .82), (.765, .801, .777),
            (.795, .791, .759), (.815, .805, .77), (.84, .818, .776),
            (.905, .821, .775), (.947, .765, .705), (.965, .721, .64),
            (.977, .652, .555), (.994, .458, .39), (1, .24, .2),
        ]
        profile = [(-.874, .665), (-.596, .965), (0, 1.021), (.596, .965), (.874, .665),
                   (1.055, -.045), (.876, -.735), (.52, -1.005), (0, -1.087),
                   (-.52, -1.005), (-.876, -.735), (-1.055, -.045)]
        center = Vector(root)
        t0 = 0
        for k, (t, rw, rh) in enumerate(sections):
            a = radians(spread + (14 if thumb else -.38 * spread) * min(1., t * t * 1.65))
            bend = (curl + max(0., min(1., (t-.38)/.14)) * (17+1.55*index)
                    + max(0., min(1., (t-.65)/.13)) * 11)
            if thumb:
                bend = 21 - min(1, t*1.8) * 13 + max(0, min(1, (t-.68)/.1)) * 9
            b = radians(bend)
            along = Vector((sin(a)*cos(b), cos(a)*cos(b), -sin(b)))
            across = Quaternion(along, -radians(roll * min(1., 1.7*t))) @ Vector((cos(a), -sin(a), 0))
            normal = across.cross(along)
            center += along * (length * (t - t0))
            t0 = t
            row = []
            for i, (s, h) in enumerate(profile):
                height = h * radius * rh
                shift = 0.
                if 13 <= k <= 17 and i in (1, 2, 3):
                    height += (.04 if i != 2 else .065) * radius
                    if k == 13:
                        shift -= 1.55 if i == 2 else -1.39
                        s *= .74
                    if k == 14:
                        s *= .96
                    if k == 17:
                        shift += .84 if i == 2 else -.79
                        s *= .91
                if k in (12, 18) and i in (1, 2, 3):
                    height -= .18
                pos = center + across * (radius * rw * s) + normal * height + along * shift
                row.append(self.vertex(pos, (t, h, s)))
            self.bridge(loop, row, nail=14 <= k <= 17)
            loop = row
        self.face(loop)

    def cuff(self):
        # Sleeve folds converge at the piping, leaving the outer wrist exposed.
        profile = [
            (0, 41, 31, 0, CLOTH), (0, 44, 35, 1, CLOTH), (2, 45, 36, 1, CLOTH),
            (7, 44, 35, 2.3, CLOTH), (13, 44, 34, 2.6, CLOTH), (17, 42, 33, 2, CLOTH),
            (21, 38, 29.5, 1, LIP), (22, 38, 29, 0, LIP), (22, 40.5, 31, 0, CLOTH),
            (23.5, 41, 31.5, 0, CLOTH), (26, 41, 31.5, 0, CLOTH),
            (32, 40, 30, 0, CLOTH), (34, 40, 30, 0, ORANGE), (35, 40.4, 30.4, 0, ORANGE),
            (39, 40.2, 30.3, 0, ORANGE), (40, 39.8, 30, 0, CLOTH),
            (46.5, 39, 29.5, 0, CLOTH), (49, 39, 29.5, 0, LIP),
            (49.5, 38.2, 28.6, 0, LIP), (50, 38, 28.5, 0, CLOTH),
            (51, 39.5, 29.5, 0, CLOTH), (53, 39, 29, 0, CLOTH),
            (54, 37, 27.5, 0, LIP), (54, 34, 23, 0, LIP), (50, 31, 20, 0, LIP),
            (40, 30, 19, 0, LIP),
        ]
        for k, (y, width, height, folds, mat) in enumerate(profile):
            row = []
            for i in range(40):
                a = tau * i / 40
                lift = folds * (1.23 * cos(7*a + y*.078) + .84 * sin(11*a-y*.09))
                edge = min(1, y/22) * (1.4*sin(2*a - .35) + .65*cos(3*a))
                row.append(self.vertex(((width+lift)*sin(a), y+edge, (height+lift)*cos(a))))
            if k:
                self.bridge(prev, row, previous)
            else:
                self.face(row[::-1], CLOTH)
            prev, previous = row, mat
        self.face(prev, LIP)

    def hardware(self):
        # Double rows of short pale stitches along the cuff binding.
        for y, width, height in [(26, 40.85, 31.3), (46, 38.94, 29.35)]:
            for i in range(43):
                for k in range(2):
                    a = tau * (i + .70*k) / 43
                    edge = 1.4*sin(2*a - .35) + .65*cos(3*a)
                    row = []
                    for j in range(4):
                        t = tau*j / 4
                        lift = .38*cos(t)
                        row.append(self.vertex(((width+lift)*sin(a), y+edge+.32*sin(t), (height+lift)*cos(a))))
                    if k:
                        self.bridge(start, row, BRAID)
                        self.face(row, BRAID)
                    else:
                        self.face(row[::-1], BRAID)
                        start = row
        # A pressed brass snap set into a reinforced fabric tab.
        for k, (r, z, mat) in enumerate([
            (8, 26.5, LIP), (8.6, 30, LIP), (8.4, 31.4, LIP), (7, 32, SNAP),
            (6.8, 33, SNAP), (6.2, 34.2, SNAP), (5.9, 34.3, SNAP),
            (5.2, 33.65, SNAP), (4.9, 33.5, SNAP), (4, 33.8, SNAP),
            (2.5, 34.1, SNAP), (1.8, 33.8, SNAP), (1.35, 33.6, SNAP),
        ]):
            row = []
            for i in range(16):
                t = tau*i/16
                p = Vector((r*cos(t), 36+r*sin(t), z))
                p = Quaternion((0, 1, 0), -.32) @ p
                row.append(self.vertex(p + Vector((-4, 0, .6))))
            if k:
                self.bridge(prev, row, previous)
            else:
                self.face(row[::-1], LIP)
            prev, previous = row, mat
        self.face(prev, SNAP)

    def build(self):
        self.palm()
        self.cuff()
        self.hardware()
        mesh = bpy.data.meshes.new(LABEL)
        mesh.from_pydata(self.points, [], self.faces)
        obj = bpy.data.objects.new(LABEL, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for name, rough, metal in [
            ('Sun and salt', .53, 0), ('Trimmed nails', .37, 0), ('Indigo twill', .84, 0),
            ('Signal braid', .63, 0), ('Topstitch', .7, 0), ('Brass', .37, .72), ('Seam', .82, 0),
        ]:
            material = bpy.data.materials.new(name)
            material.use_nodes = True
            bsdf = material.node_tree.nodes.get('Principled BSDF')
            bsdf.inputs['Roughness'].default_value = rough
            bsdf.inputs['Metallic'].default_value = metal
            mesh.materials.append(material)
        mesh.polygons.foreach_set('material_index', np.asarray(self.slots, np.int32))
        attr = mesh.attributes.new('Landmarks', 'FLOAT_VECTOR', 'POINT')
        attr.data.foreach_set('vector', np.asarray(self.marks, np.float32).ravel())
        subd = obj.modifiers.new('Round profiles', 'SUBSURF')
        subd.levels = 1
        bpy.ops.object.modifier_apply(modifier=subd.name)
        mesh = obj.data
        mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), dtype=bool))
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.uv.smart_project(angle_limit=radians(50), island_margin=.003, margin_method='FRACTION')
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh.calc_loop_triangles()
        return obj


def raster(mesh):
    """Interpolate anatomical coordinates onto the islands of the UV set."""
    surface = np.zeros((SIZE, SIZE, 7), np.float32)
    xyz = np.array([v.co for v in mesh.vertices], np.float32)
    attr = mesh.attributes['Landmarks']
    data = np.column_stack((xyz, [v.vector for v in attr.data]))
    uv = np.array([p.uv for p in mesh.uv_layers.active.data]) * SIZE - .5
    for face in mesh.loop_triangles:
        slot = face.material_index
        points = uv[list(face.loops)]
        left, bottom = np.maximum(0, np.ceil(points.min(0)).astype(int))
        right, top = np.minimum(SIZE - 1, np.floor(points.max(0)).astype(int))
        if left > right or bottom > top:
            continue
        p, q, r = points
        h, k = q - p
        f, g = r - p
        det = h*g - k*f
        if abs(det) < 1e-7:
            continue
        ty, tx = np.ogrid[bottom:top+1, left:right+1]
        u = ((tx-p[0])*g - (ty-p[1])*f)/det
        v = ((ty-p[1])*h - (tx-p[0])*k)/det
        inside = (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1.000001)
        section = surface[bottom:top+1, left:right+1]
        section[:, :, 6][inside] = slot+1
        a, b, c = data[list(face.vertices)]
        section[:, :, :6][inside] = a + (b-a)*u[inside, None] + (c-a)*v[inside, None]
    return surface


def clamp(x):
    return np.clip(x, 0, 1)


def tattoo(x, y):
    """Draw a cresting wave, sunset and spray using tapered cubic strokes."""
    distance = np.full_like(x, 20.)

    def stroke(p, a, b, q, start, end):
        nonlocal distance
        px, py = p
        for t in np.linspace(0, 1, 16)[1:]:
            s = 1-t
            def cubic(i):
                return p[i]*s**3 + a[i]*3*s*s*t + b[i]*3*s*t*t + q[i]*t**3
            dx, dy = cubic(0)-px, cubic(1)-py
            h = clamp(((x-px)*dx+(y-py)*dy)/(dx*dx+dy*dy))
            d = np.hypot(x-px-dx*h, y-py-dy*h) - (start*s + end*t)
            distance = np.minimum(distance, d)
            px, py = px+dx, py+dy

    stroke((-18,-2), (-6,-3), (-8,8.4), (1.8,8.4), .25, 1.4)
    stroke((1.8,8.4), (6.2,8.4), (8,5), (7.7,2.7), 1.4, .65)
    stroke((7.7,2.7), (4,8), (-1,1), (5,-1.2), .65, 1.25)
    stroke((5,-1.2), (9,-2.3), (13,0), (18,.1), 1.25, .2)
    stroke((-12,-5.4), (-4,-4), (-3,5), (3,6.1), .22, .98)
    stroke((-9,-8.1), (0,-6.5), (-2.3,.4), (.5,.6), .13, .93)
    stroke((.5,.6), (-.2,-2.4), (4.5,-6), (14.5,-3), .93, .29)
    stroke((-3,-8.9), (4.8,-5), (4,-9), (11,-6.1), .22, .34)
    for px, py, r in [(-9, 6, 1), (-12, 4, .46), (3.8, 11.1, .68), (9.1, 8.4, .62), (16, 3.9, .47)]:
        distance = np.minimum(distance, np.hypot(x-px, y-py)-r)
    return clamp(.5-distance*2.4), clamp((3.65 - np.hypot(x+14, y-8.9))*3)


def pigments(surface):
    # Fixed seed keeps the placement of scuffs and freckles reproducible.
    rng = np.random.default_rng(2026)
    rgb = np.zeros((SIZE, SIZE, 3), np.uint8)
    for slot, base in enumerate([
        (151, 86, 53), (171, 114, 88), (28, 58, 82), (235, 100, 28),
        (185, 187, 163), (196, 138, 64), (14, 33, 45),
    ]):
        mask = surface[:, :, -1] == slot+1
        x, y, z, t, h, w = surface[mask, :6].T
        grain = rng.standard_normal(len(x)).astype(np.float32)
        color = np.tile(np.array(base, np.float32), (len(x), 1))
        def mix(target, weight):
            color[:] += (target - color)*clamp(weight)[:, None]

        if slot == SKIN:
            wrinkles = .55*np.sin(2.4*x + .6*y) + .8*np.sin(1.75*y-.71*x+z)
            speckle = np.sin(7.9*x+2*y) * np.sin(8.9*z+y) + .3*grain
            blotch = (np.sin(x*.21 + .1*y) + np.cos(.27*z+.31*y) +
                      np.sin(.132*x-.412*y)*np.cos(.34*z+.45*x))
            mix((192,122,84), -.73*h)
            mix((111,61,45), .36*clamp((65-y)/16))
            # Small sun spots, pigmentation, warm pads and a darker cuticle.
            mix((95,52,33), .52*clamp(speckle + .4*wrinkles+.2*blotch-1.38))
            mix((163,77,58), .43*clamp((t-.708)*6))
            mix((130,72,54), .24*(1-np.abs(h))*clamp(t*4))
            mix((205,121,90), .45*clamp((t-.75)*6)*clamp(-h))
            knuckle = np.exp(-((t-.448)/.05)**2) + np.exp(-((t-.726)/.04)**2)
            knuckle += np.exp(-((y-164 + x*x*.004)/8)**2)*(t < .1)
            mix((162,69,46), .56*knuckle*clamp(h))
            for n, d in enumerate([.425, .448, .477, .711, .732, .752]):
                s = t - d - (w*w-.28)*.009 * (-1 if n%2 else 1) + .002*wrinkles
                crease = np.exp(-(s/.0041)**2) * (.77+.22*np.sin(1.2*x+.8*y+n))
                mix((95,39,24), .59*crease*(.2 + .8*np.abs(h)))
                mix((239,169,120), .24*np.exp(-((s-.0052)/.004)**2)*abs(h))
            # Flexion creases fade into the palm and wrap around the thenar eminence.
            def fold(distance, strength):
                line = distance + .12*wrinkles
                opacity = clamp(-h) * strength * (.85 + .07*blotch)
                mix((98,41,23), .48*opacity*np.exp(-(line/.51)**2))
                mix((241,160,113), .22*opacity*np.exp(-((line-.78)/.64)**2))

            fold(y-77+.004*x*x+.16*np.sin(x*.44), clamp((31-abs(x))/11))
            fold(y-80.4+.007*x*x+.051*x, .69*clamp((26-abs(x-3))/14))
            fold(y-137+.29*x-.001*x*x, clamp((32-abs(x+2))/12))
            fold(y-151+.22*x-.004*x*x, clamp((33-abs(x-13))/17))
            fold(y-148+.27*x-.003*x*x, .49*clamp((13-abs(x-18))/9))
            dy = y-90
            arc = x+6-.37*dy+.004*dy*dy+.00019*dy**3
            fold(arc/(1+.00028*dy*dy), clamp((31-abs(y-119))/16))
            fold(y-113-.66*x-.016*x*x, .52*clamp((18-abs(x+16))/12))
            dirt = clamp(.1+ .32*blotch+.4*wrinkles+.48*grain)
            edge = clamp(1.25-abs(abs(w)-.532)*9.8)*clamp((t-.79)*40)*clamp((.99-t)*37)
            edge += np.exp(-((t-.803-.082*w*w)/.014)**2)*clamp((.56-abs(w))*7)
            # Salt, grease and working dirt gather around the tips.
            grit = clamp(.45 + .37*blotch + .3*wrinkles + .42*grain)
            mix((48,39,31), (.29+.52*grit)*clamp(edge)*clamp(h*2-.57))
            mix((69,52,36), .43*grit*clamp((t-.912)*14))
            mix((82,51,32), .48*dirt*clamp(1.1-1.8*abs(h))*clamp((t-.55)*3))
            mark = (z > 7) & (y < 87) & (y > 55) & (abs(x) < 21)
            wave, sun = tattoo(x[mark], y[mark]-69)
            color[mark] += ([30,50,50]-color[mark]) * (.91*wave[:, None])
            color[mark] += ([113,51,34]-color[mark]) * (.93*sun[:, None])
            color += (grain*4 + 3*blotch + 1.6*wrinkles)[:, None]
        elif slot == NAIL:
            mix((213,158,126), .58*clamp(1-1.95*abs(w)))
            mix((231,190,150), .76*clamp((.846-t-.091*w*w)*52))
            boundary = t-.944 + .034*w*w + .0022*grain
            mix((52,38,31), (.72+.14*grain)*np.exp(-(boundary/.007)**2))
            mix((226,197,155), .87*clamp((boundary-.002)*130))
            edge = clamp((abs(w)-.37)*8) + clamp((.832+.072*w*w-t)*62)
            mix((68,46,35), (.32+.13*grain+.08*np.sin(x*2+y*.43))*edge)
            color += (3.5*grain + 2.1*np.sin(91*w))[:, None]
        elif slot in (CLOTH, LIP, ORANGE):
            weave = 3*np.sin(11*(x + y + z)) + 2*np.sin(13*(x-y+z))
            color += (grain*4 + weave)[:, None]
        else:
            color += (grain*4)[:, None]
        rgb[mask] = (np.clip(np.rint(color*.5), 0, 127)*2).astype(np.uint8)
    used = surface[:, :, 6] > 0
    for _ in range(5):
        original = used.copy()
        for axis in (0, 1):
            for move in (-1, 1):
                new = np.roll(original, move, axis=axis) & ~used
                rgb[new] = np.roll(rgb, move, axis=axis)[new]
                used |= new
    return rgb


def texture(mesh):
    """Store an 8-bit sRGB atlas in both the Blender file and the glTF."""
    rgb = pigments(raster(mesh))
    def block(key, data):
        return struct.pack('>I', len(data)) + key + data + struct.pack('>I', zlib.crc32(key+data))
    header = struct.pack('>IIBBBBB', SIZE, SIZE, 8, 2, 0, 0, 0)
    scanlines = b''.join(b'\0' + line.tobytes() for line in rgb[::-1])
    png = (b'\x89PNG\r\n\x1a\n' + block(b'IHDR', header) +
           block(b'IDAT', zlib.compress(scanlines, 6)) + block(b'IEND', b''))
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / 'sailor-pigments.png'
        path.write_bytes(png)
        image = bpy.data.images.load(str(path))
        image.pack()
        image.filepath_raw = '//' + path.name
        image.packed_files[0].filepath = image.filepath_raw
    for material in mesh.materials:
        graph = material.node_tree
        tex = graph.nodes.new('ShaderNodeTexImage')
        tex.image = image
        tex.location = (-620, 220)
        graph.links.new(tex.outputs['Color'], graph.nodes['Principled BSDF'].inputs['Base Color'])
    mesh.attributes.remove(mesh.attributes['Landmarks'])
    for vertex in mesh.vertices:
        vertex.co *= .001
    mesh.update()


def studio():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.view_settings.exposure = -.48
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 2
    scene.render.resolution_x = 1040
    scene.render.resolution_y = 820
    scene.render.resolution_percentage = 100
    scene.render.use_stamp_filename = False
    scene.render.filepath = str(PREVIEW)
    scene.world = bpy.data.worlds.new('Softbox')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes['Background']
    bg.inputs[0].default_value = (.52, .63, .82, 1)
    bg.inputs[1].default_value = .34
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -.049))
    floor = bpy.data.materials.new('Slate')
    floor.use_nodes = True
    floor.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.117, .163, .19, 1)
    bpy.context.object.data.materials.append(floor)

    def aim(obj):
        obj.rotation_euler = (Vector((-.009, .12, -.002))-obj.location).to_track_quat('-Z', 'Y').to_euler()

    bpy.ops.object.camera_add(location=(-.29, .296, .59))
    scene.camera = bpy.context.object
    aim(scene.camera)
    scene.camera.data.lens = 83
    for position, power, width, hue in [
        ((-.13, -.07, .37), 3.8, .27, (1, .84, .68)),
        ((.24, .16, .19), 3.3, .19, (.67, .82, 1)),
        ((-.16, .36, .18), 1.35, .24, (1, .87, .79)),
    ]:
        bpy.ops.object.light_add(type='AREA', location=position)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.size = width
        lamp.data.color = hue
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = 'METRIC'
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    obj = Hand().build()
    texture(obj.data)
    obj.asset_mark()
    obj['asset_id'] = KEY
    obj.asset_data.description = TEXT
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                view = area.spaces.active
                view.shading.color_type = 'TEXTURE'
                view.region_3d.view_location = (-.009, .12, -.002)
                view.region_3d.view_distance = .37
                view.region_3d.view_rotation = Vector((.29,-.176,-.592)).to_track_quat('-Z', 'Y')
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True)
    obj.data.calc_loop_triangles()
    entry = {
        'id': KEY, 'kind': 'mesh', 'label': LABEL, 'description': TEXT, 'tags': TAGS,
        'blender': {'path': 'packs/' + KEY + '/library/' + BLEND.name, 'object': LABEL},
        'glb': 'packs/' + KEY + '/exports/' + GLB.name,
        'dimensions_m_xyz_blender': [round(dim, 5) for dim in obj.dimensions],
        'triangles': len(obj.data.loop_triangles), 'pivot': 'sleeve-center',
    }
    (ROOT / 'entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[LABEL]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == '__main__':
    main()
