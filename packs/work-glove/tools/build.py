"""Construct a right-hand leather and canvas deck glove in Blender 4.5 LTS."""
import json
import math
import struct
import zlib
from math import sin, cos, pi, exp, tau, copysign
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SLUG = "work-glove"
NAME = "Deck Work Glove"
DESCRIPTION = "Right-hand deck glove with worn split leather, a knuckle strip, striped cotton drill and a flared bound cuff."
TAGS = ["glove", "deck", "marine", "workwear", "leather", "hand"]
BLEND = ROOT / "library" / (SLUG + ".blend")
GLB = ROOT / "exports" / (SLUG + ".glb")
PREVIEW = ROOT / "preview.png"

# The atlas is laid out on a 480-unit cutting table with a gutter around each piece.
SIZE = 2048
TABLE = 480
SCALE = SIZE / TABLE
DYE = (174, 97, 38)
NAVY = (29, 53, 69)
BINDING = (167, 62, 31)
OIL = (53, 37, 33)
THREAD = (232, 195, 130)


def blend(a, b, value):
    return a + (b - a) * np.clip(value, 0, 1)[..., None]


def stripe(d, width):
    return np.clip(.5 + (width * .5 - abs(d)) * SCALE, 0, 1)


def grain(x, y, period, seed):
    """Sample an interpolated noise field at the cloth pattern's coordinates."""
    rng = np.random.default_rng(seed)
    grid = rng.random((133, 133), dtype=np.float32) - .5
    x, y = x / period, y / period
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - i, y - j
    a *= a * (3 - 2 * a)
    b *= b * (3 - 2 * b)
    return ((1 - b) * ((1 - a) * grid[j % 133, i % 133] + a * grid[j % 133, (i+1) % 133])
            + b * ((1 - a) * grid[(j+1) % 133, i % 133] + a * grid[(j+1) % 133, (i+1) % 133]))


class Cloth:
    """Paint seams, soiling, twill and nap directly in unrolled pattern space."""
    def __init__(self):
        self.bitmap = np.zeros((SIZE, SIZE, 3), np.uint8)
        self.rng = np.random.default_rng(280)

    def piece(self, rect, kind, index=0):
        x0, y0, w, h = rect
        x1, y1 = int((x0 - 1.9)*SCALE), int((y0 - 1.9)*SCALE)
        x2, y2 = int((x0+w+1.9)*SCALE), int((y0+h+1.9)*SCALE)
        y, x = np.mgrid[y1:y2, x1:x2].astype(np.float32)
        x = np.clip((x + .5) / SCALE - x0, 0, w)
        y = np.clip((y + .5) / SCALE - y0, 0, h)
        u = x - w / 2
        angle = u / w * tau
        rough = grain(x, y, 14, index+4)
        stain = grain(x, y, 4, index+9)
        nap = grain(x, y, 1.1, index+12)
        dust = self.rng.random(x.shape, dtype=np.float32) - .5
        leather = np.full((*x.shape, 3), DYE, dtype=np.float32)
        leather += (28 * rough + 22 * stain + 19 * nap + 28 * dust)[..., None]
        twill = np.sin(6 * (x - y)) + .5 * np.cos(8 * (x + y))
        cloth = np.full_like(leather, NAVY)
        tonal = (8 * twill + 22 * dust + 28 * rough + 11 * nap)[..., None]
        color = leather
        seams = []
        if kind == "shell":
            # A continuous lining folds out over the mouth and becomes the cuff.
            cuff = (y > 80) & (y < 146)
            inside = y < 80
            boundary = np.abs(angle) - 1.38 + .06 * np.cos((y-152)*.093)
            boundary += .83 * np.exp(-((y-185)/24)**2) * (angle < 0)
            cotton = (boundary < 0) & (y < 233)
            mark = abs((u + 14) % 28 - 14)
            pair = stripe(mark-4.6, 1.45)
            cuff_rgb = np.full_like(leather, (200, 189, 159))
            cuff_rgb = blend(cuff_rgb, np.array(NAVY), np.maximum(stripe(mark, 5), pair))
            cloth = blend(cloth, np.array([107, 125, 126]), .7*pair)
            cloth = blend(cloth, cuff_rgb, cuff)
            cloth += tonal
            color = blend(leather, cloth, cotton | cuff)
            color = blend(color, np.array(BINDING) + tonal, (y > 75) & (y < 88))
            color = blend(color, np.array(NAVY) + tonal*.6, y <= 75)
            color = blend(color, np.array((74, 43, 23)) + tonal, abs(y - 146) < 3)
            color *= (1 - .76*np.clip((68 - y) / 54, 0, 1))[..., None]
            color *= (1 - .3*np.exp(-((y-150)/6)**2) - .42*np.exp(-((y-212)/6)**2))[..., None]
            color *= (1 - .38 * np.exp(-((y-171)/7)**2) * cotton)[..., None]
            grime = np.exp(-((y-95)/8)**2) + np.exp(-((y-139)/7)**2)
            color = blend(color, np.array(OIL), grime * (.19 + .6*stain + .36*nap))
            seams = [(y-86, x), (y-141, x), (y-149, x), (y-166, x), (y-175, x),
                     (np.where((y > 149) & (y < 215), boundary * 29 - 3, 20), y)]
        elif kind == "digit":
            t = y / h
            edge = np.abs(angle) - 1.01
            # The leather wraps over the nail, with a narrow darker fourchette.
            cord = np.where(t < .91, edge, 10)
            color = blend(leather, leather * [.61, .54, .47], (edge > .02) & (edge < .99))
            wear = np.exp(-((t-.895) / .115)**2) + .4 * np.exp(-((t-.65)/.04)**2)
            pressure = wear * (.39 + .69*rough + .54*stain + .26*nap + .16*dust)
            color = blend(color, np.array(OIL), pressure)
            color = blend(color, np.array((221, 169, 105)),
                          wear * (.14 - .53*stain + .56*nap + .3*dust))
            color *= (1 - .27*np.exp(-(cord*6)**2) - .45*np.exp(-(t/.16)**2))[..., None]
            seams = [(cord * 11 + 1.65, y)]
        elif kind == "guard":
            edge = np.minimum(y, h-y)
            rub = (.36 + rough) * np.exp(-((y-h*.56)/9)**2)
            color = blend(leather, np.array((228, 169, 89)), rub)
            color = blend(color, np.array(OIL), .43*np.exp(-(edge/1.3)**2))
            seams = [(edge-2.3, x), (edge-4.2, x+.55), (np.minimum(x,w-x)-2, y)]
        elif kind == "welt":
            color = leather * (.7 + .2*np.cos(6.28*y/5))[..., None]
        elif kind == "binding":
            color = np.array(BINDING) + tonal
        elif kind == "lining":
            color = np.array((7,11,14)) + .17*tonal
        else:
            color = leather
        for d, length in seams:
            # Oval thread crossings, each with a short recessed needle hole.
            run = (length + .18*nap) % 3.2 - 1.6
            holes = np.hypot(d, 1.6-abs(run))
            thread = np.hypot(d, np.maximum(0, abs(run)-.93))
            color *= (1 - .63 * stripe(holes, .97) - .28 * stripe(d, 1.1))[..., None]
            color = blend(color, np.array(THREAD), .89*stripe(thread, .58))
        self.bitmap[y1:y2, x1:x2] = np.clip(color, 0, 255).astype(np.uint8)

    def png(self):
        def block(name, data):
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        # Palette the cloth using a weighted median cut in RGB space. This keeps
        # the thread relief sharp in a compact, lossless 2048 px PNG.
        r,g,b = (self.bitmap.astype(np.int32) >> 2).transpose(2,0,1)
        bins = (r << 12) | (g << 6) | b
        counts = np.bincount(bins.ravel())
        keys = np.flatnonzero(counts)
        centers = np.column_stack((keys>>12, (keys>>6)&63, keys&63))*4 + 1.5
        freq = counts[keys]**.65
        regions = [np.arange(len(keys))]
        def score(region):
            return freq[region].sum() * np.ptp(centers[region],axis=0).max()**2

        scores = [score(regions[0])]
        while len(regions) < 256:
            parent = int(np.argmax(scores))
            scores.pop(parent)
            a = regions.pop(parent)
            axis = np.ptp(centers[a],axis=0).argmax()
            a = a[np.argsort(centers[a,axis],kind="stable")]
            pivot = np.searchsorted(np.cumsum(freq[a]),freq[a].sum()*.5)+1
            pivot = min(len(a)-1,pivot)
            regions.extend([a[:pivot],a[pivot:]])
            scores.extend([score(a[:pivot]),score(a[pivot:])])
        palette = np.array([np.average(centers[a],axis=0,weights=freq[a]) for a in regions])
        lookup = np.zeros(len(counts),dtype=np.uint8)
        for start in range(0,len(keys),512):
            span = slice(start,start+512)
            distance = np.sum((centers[span,None,:] - palette[None,:,:])**2,axis=2)
            lookup[keys[span]] = distance.argmin(axis=1)
        indexed = lookup[bins]
        header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 3, 0, 0, 0)
        pixels = b"".join(b"\0" + row.tobytes() for row in indexed[::-1])
        return (b"\x89PNG\r\n\x1a\n" + block(b"IHDR", header)
                + block(b"PLTE",palette.round().astype(np.uint8).tobytes())
                + block(b"IDAT", zlib.compress(pixels, 7)) + block(b"IEND", b""))


def power(v, exponent):
    return copysign(abs(v)**exponent, v)


def bell(value, at, width):
    return exp(-((value-at) / width)**2)


def hand(y, angle):
    """Cross sections through the loose sleeve, gathered wrist and knuckles."""
    # The table gives half-width, half-depth, height and lateral drift.
    keys = [
        (-72, 62, 22, 24.4, 1), (-58, 58, 21, 23, 0), (-30, 51, 18, 20, -1),
        (-8, 45, 16, 17.7, -1), (0, 44, 16, 17.5, -1), (17, 44, 16, 17, -2),
        (34, 48, 17, 17.5, -3), (55, 52, 17.2, 17.8, -2), (74, 53, 16.7, 17.6, -.5),
        (85, 52, 14.3, 16, 0), (94, 50, 11.6, 14.5, 0), (100, 46, 6.5, 13, 0)
    ]
    a, b, height, center = keys[0][1:]
    for p, q in zip(keys, keys[1:]):
        if y >= p[0]:
            f = min(1, (y-p[0]) / (q[0]-p[0]))
            a, b, height, center = [v+(w-v)*f for v, w in zip(p[1:], q[1:])]
    s, c = power(sin(angle), .78), power(cos(angle), .76)
    x = center + a*s
    # Puckering radiates out from a twin-stitched band of elastic.
    pleats = (sin(angle*21 + .055*y) + .43*cos(angle*33 - .07*y)) * bell(y, 17, 22)
    fold = (1.8*pleats - 3*bell(y, 19, 5) + 1.55*bell(y, 10, 3) + 1.45*bell(y, 27, 3))
    fold += (.58*sin(7*angle + .13*y) + .61*sin(3*angle - .06*y))
    fold += bell(y, 69, 20)*1.35*cos(4*pi*s + pi)
    fold += .96*cos(5*angle + .1*y)*bell(y, -50, 26)
    x += s*fold
    yy = y - (5.8*s*s + 3.8*s)*bell(y, 95, 43) + 1.4*sin(3*angle+.04*y)
    z = height + c*(b+fold)
    return Vector((x, yy, z))


class Glove:
    """Lengths are in millimeters until the mesh is finalized."""
    def __init__(self):
        self.paint = Cloth()
        self.points = []
        self.faces = []
        self.uv = []
        self.trim = 0
        self.caps = 0

    def face(self, ids, uv):
        self.faces.append(ids)
        self.uv.extend([(x/TABLE, y/TABLE) for x, y in uv])

    def loft(self, rows, lengths, rect, kind, number=0, closed=True):
        """Connect section rings, maintaining an explicit seam at the palm side."""
        self.paint.piece(rect, kind, number)
        x, y, width, h = rect
        n = len(rows[0])
        count = n if closed else n-1
        first = len(self.points)
        for j, row in enumerate(rows):
            self.points.extend(row)
            if not j:
                continue
            start = first + (j-1)*n
            v0, v1 = y+lengths[j-1], y+lengths[j]
            for i in range(count):
                a, b = start+i, start+(i+1)%n
                u0, u1 = x + width*i/count, x + width*(i+1)/count
                self.face((a,b,b+n,a+n), [(u0,v0),(u1,v0),(u1,v1),(u0,v1)])
        if closed:
            for j, reverse in ((0,True),(len(rows)-1,False)):
                ring = [first+j*n + i for i in range(n)]
                # End caps sit on their own small circular islands.
                cx = 10 + (self.caps % 22) * 21
                cy = 267 + 20*(self.caps // 22)
                self.caps += 1
                self.paint.piece((cx-7,cy-7,14,14),
                                 "lining" if reverse and kind=="shell" else "leather")

                uv = [(cx+6*cos(i*tau/n),cy+6*sin(i*tau/n)) for i in range(n)]
                center = len(self.points)
                self.points.append(sum(rows[j],Vector())/n)
                for i in range(n):
                    a,b = ((i+1)%n,i) if reverse else (i,(i+1)%n)
                    self.face((ring[a],ring[b],center), [uv[a],uv[b],(cx,cy)])

    def piping(self, path, radius=.82, style="welt"):
        sections = []
        steps = 6
        for i, center in enumerate(path):
            tangent = (path[min(i+1,len(path)-1)] - path[max(0,i-1)]).normalized()
            side = tangent.cross(Vector((0,0,1))).normalized()
            up = side.cross(tangent)
            sections.append([center + radius*(side*sin(tau*j/steps) + up*cos(tau*j/steps))
                             for j in range(steps)])
        # Use small independent strips for the narrow folded edges.
        rect = (304 + (self.trim%12)*14, 101+(self.trim//12)*89, 8, 83)
        self.trim += 1
        self.loft(sections,[83*i/(len(path)-1) for i in range(len(path))],rect, style)

    def body(self):
        rows, lengths = [], []
        angles = [-pi + tau*i/72 for i in range(72)]
        interior = [(3, 0, -6),(-7, 11, -5),(-27, 32, -3),(-51, 57, -3),
                    (-66, 72, -3),(-70, 76, -3),(-72, 78,-2),(-72.6,79,0),(-72,80,1.2)]
        exterior = [(-70,82,1.8),(-67,85,1.9),(-65,87,1.4),(-64,88,.4),(-63,89,0),
                    (-58,94,0),(-51,101,0),(-44,108,0),(-37,115,0),(-30,122,0),
                    (-23,129,0),(-16,136,0),(-11,141,0),(-10,142,.4),(-9,143,1.2),
                    (-6,146,1.8),(-3,149,1.2),(-2,150,0)]
        sample = [0,4,8,10,12,14,17,20,22,24,27,30,34,38,42,46,51,56,61,65,69,73,77,81,85,89,93,97,100]
        for y, v, offset in interior + exterior + [(y,152+y,0) for y in sample]:
            row = []
            for angle in angles:
                p = hand(y,angle)
                p += offset*Vector((sin(angle),0,cos(angle)))
                if y > 89:
                    # Roll the palm into the finger roots.
                    f = (y-89) / 11
                    p.z += (13-p.z)*.8*f**2
                    p.y -= f*(4+8*abs(sin(angle))**4)
                    p.x *= 1-.15*f**2
                row.append(p)
            rows.append(row)
            lengths.append(v)
        self.loft(rows,lengths,(3,3,294,252),"shell")
        for sign in [-1,1]:
            path = []
            for y in range(-4,83,2):
                angle = sign * (1.38 - .06*cos(y*.093))
                if sign < 0:
                    angle += .83 * bell(y,33,24)
                path.append(hand(y,angle))
            self.piping(path,1.08)

    def guard(self):
        rows = []
        values = [0,.03,.065,.12,.18,.30,.45,.6,.75,.88,.94,.97,1]
        for v in values:
            row = []
            for i in range(45):
                s = i/22 - 1
                theta = s*(1.35 - .05*(2*v-1)**8)
                y = 56 + v*32 - 3*s*s + 2*cos(s*pi) - 2.5*s + .9*sin(7*s+v)
                lift = 1.9 + .5*bell(v,.09,.06) + .5*bell(v,.91,.06)
                lift -= 2.6*(abs(2*v-1)**21 + abs(s)**20)
                row.append(hand(y,theta) + lift*Vector((sin(theta),0,cos(theta))))
            rows.append(row)
        # Fold the return under the guard. Its edges are sewn into the shell.
        start = len(self.points)
        self.loft(rows,[v*32 for v in values],(304,3,145,32),"guard",closed=False)
        underside = [[p - 2.3*Vector((sin((i/22-1)*1.35),0,cos((i/22-1)*1.35)))
                      for i,p in enumerate(row)] for row in reversed(rows)]
        self.loft(underside,[(1-v)*32 for v in reversed(values)],(304,41,145,32),"welt",closed=False)
        n, m = len(rows[0]),len(rows)
        border = ([(i,0) for i in range(n)] + [(n-1,j) for j in range(1,m)]
                  + [(i,m-1) for i in range(n-2,-1,-1)] + [(0,j) for j in range(m-2,0,-1)])
        self.paint.piece((304,78,145,6),"welt")
        for k, ((i,j),(a,b)) in enumerate(zip(border,border[1:]+border[:1])):
            u0, u1 = 304+145*k/len(border),304+145*(k+1)/len(border)
            ids = (a+n*b, i+n*j, i+n*(2*m-1-j), a+n*(2*m-1-b))
            self.face(tuple(start+t for t in ids),[(u1,78),(u0,78),(u0,84),(u1,84)])
        for row in [rows[1],rows[-2]]:
            self.piping(row, .78)

    def digit(self, index, base, end, heading, radius, depth, curl):
        """Shape a sewn finger or thumb around a curved, flexing centerline."""
        thumb = index == 4
        axis = Vector((sin(heading), cos(heading), 0))
        side = Vector((cos(heading),-sin(heading),0))
        zaxis = Vector((0,0,1))
        length = end - base[1]
        h = 135
        def spot(t, theta):
            flex = t+.015*sin(theta+.3*index)*sin(pi*t)**2
            tip = max(0, (flex-.878)/.122)
            cap = math.sqrt(max(.03,1-.97*tip**2))
            knuckle = 1.7*bell(flex,.24,.2) + .63*bell(flex,.50,.05)
            pinch = .85*bell(flex,.42,.027)+.74*bell(flex,.68,.023)
            pinch += .57*bell(flex,.74,.017) + .56*bell(flex,.36,.019)
            r = radius*(1.01-.16*t) + knuckle*.54 - .59*pinch
            z = depth*(1.03-.2*t) + knuckle - pinch
            s,c = power(sin(theta),.81),power(cos(theta),.78)
            if thumb:
                r += 4.7*bell(t,.22,.25)
                z += 1.0*bell(t,.22,.25)
            # Tuck each rounded finger root inside the shell.
            root = .32 + .68*sin(min(1, t/(.24 if thumb else .106))*pi/2)
            r *= root
            z *= root
            displacement = curl*(.6*sin(t*pi) + .65*t*t)
            elevation = base[2]*(1-t) + 8.3*t + 3.4*sin(t*pi) + 1.1*sin(2*t*pi)
            if thumb:
                elevation -= .7*bell(t,.27,.19)
            else:
                elevation -= .6*bell(t,.14,.09)
            waviness = .28*sin(22*t + index + 3*theta)*sin(t*pi)
            return (Vector((base[0],base[1],elevation)) + axis*(length*t)
                    + side*(displacement+s*(cap*r+waviness))
                    + zaxis*(c*(cap*z+waviness)))
        ts = [0,.04,.08,.16,.23,.29,.335,.36,.382,.405,.425,.45,.49,.54,.59,.64,.665,
              .68,.7,.72,.74,.759,.79,.83,.878,.91,.94,.964,.981,.994,1]
        rows = [[spot(t,-pi+tau*i/24) for i in range(24)] for t in ts]
        x = 3+index*89
        rect = (x,337,84 if not thumb else 117,h)
        self.loft(rows, [t*h for t in ts], rect, "digit",index)
        for sign in [-1,1]:
            path = [spot(t, sign*1.02) for t in ts[:-2]]
            self.piping(path,.79)

    def assemble(self):
        self.body()
        self.guard()
        fingers = [
            ((-37.6,76,15),180,-.119,12.7,11.4,-2),
            ((-12.7,77,15),193,-.037,12.9,11.9,-1),
            ((12.8,75,14),183,.059,12.45,11.4,1.8),
            ((36.8,70,13),158,.178,10.8,10.65,2.4),
            ((-27,15,16.0),136,-.571,14.3,11.5,-7.1)]
        for index, data in enumerate(fingers):
            self.digit(index,*data)
        pts = np.array(self.points)
        offset = (pts.min(axis=0) + pts.max(axis=0))*.5
        offset[2] = pts[:,2].min()
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(((pts-offset)*.001).tolist(), [], self.faces)
        mesh.update()
        mesh.polygons.foreach_set("use_smooth", np.ones(len(self.faces),dtype=bool))
        uv = mesh.uv_layers.new(name="UVMap")
        uv.data.foreach_set("uv",np.array(self.uv,dtype=np.float32).ravel())
        obj = bpy.data.objects.new(NAME,mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mat = bpy.data.materials.new("Salt-worn leather and drill")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        shader = nodes["Principled BSDF"]
        shader.inputs["Roughness"].default_value = .77
        texture = nodes.new("ShaderNodeTexImage")
        texture.location = (-530,320)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"Glove.png"
            path.write_bytes(self.paint.png())
            image = bpy.data.images.load(str(path))
            image.pack()
            image.filepath_raw = "//Glove.png"
            image.packed_files[0].filepath = "//Glove.png"
            texture.image = image
        mat.node_tree.links.new(texture.outputs["Color"],shader.inputs["Base Color"])
        obj.data.materials.append(mat)
        return obj


def studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 990
    scene.render.resolution_y = 854
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(PREVIEW)
    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (.54,.69,.89,1)
    background.inputs["Strength"].default_value = .33
    scene.view_settings.look = "AgX - Medium High Contrast"
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0,0,-.00003))
    mat = bpy.data.materials.new("Backdrop")
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (.052,.075,.097,1)
    shader.inputs["Roughness"].default_value = .88
    bpy.context.object.data.materials.append(mat)
    target = Vector((.011,-.021,.012))

    def aim(obj):
        obj.rotation_euler = (target-obj.location).to_track_quat("-Z","Y").to_euler()

    bpy.ops.object.camera_add(location=(-.35,-.27,.51))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 72
    aim(scene.camera)
    for location, power_w, width, color in [
        ((-.26,-.13,.40),3.55,.24,(1,.86,.72)),
        ((.12,.28,.22),2.13,.20,(.72,.86,1)),
        ((.25,-.28,.13),.96,.29,(1,.94,.88))
    ]:
        bpy.ops.object.light_add(type="AREA",location=location)
        lamp = bpy.context.object
        lamp.data.energy = power_w
        lamp.data.size = width
        lamp.data.color = color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = "METRIC"
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    obj = Glove().assemble()
    obj.asset_mark()
    obj.asset_data.license = "MIT"
    obj.asset_data.description = DESCRIPTION
    obj["asset_id"] = SLUG
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "TEXTURE"
                space.region_3d.view_distance = .36
                space.region_3d.view_location.z = .014
                space.region_3d.view_rotation = Vector((.35,.27,-.51)).to_track_quat("-Z","Y")
    bpy.ops.export_scene.gltf(filepath=str(GLB),use_selection=True,export_extras=True)
    obj.data.calc_loop_triangles()
    data = {
        "id": SLUG, "kind": "mesh", "label": NAME,
        "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(v,5) for v in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center"
    }
    (ROOT/"entry.json").write_text(json.dumps(data,indent=2)+"\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)


if __name__ == "__main__":
    main()
