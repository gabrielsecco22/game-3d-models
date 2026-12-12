"""Sculpt a stylized deckhand portrait from anatomical profiles in millimeters."""
from math import atan2, cos, exp, pi, sin, sqrt, tau
from pathlib import Path
import json

import bpy
from mathutils import Vector, Matrix

ROOT = Path(__file__).resolve().parents[1]
IDENT = "deckhand-bust"
NAME = "Deckhand Bust"
DESCRIPTION = "Stylized deckhand portrait with swept hair, a high bun, gold ear studs and a navy watch jacket with a compass badge."
TAGS = ["crew", "deckhand", "bust", "character", "hair", "face", "maritime"]
BLEND = ROOT / "library" / f"{IDENT}.blend"
GLB = ROOT / "exports" / f"{IDENT}.glb"
IMAGE = ROOT / "preview.png"
SKIN, EYES, HAIR, CLOTH, METAL = range(5)
BROWN = Vector((.397, .157, .078))
ESPRESSO = Vector((.034, .012, .008))
NAVY = Vector((.017, .054, .094))
PETROL = Vector((.029, .093, .146))
ORANGE = Vector((1, .176, .025))
SILVER = Vector((.6, .76, .76))
GOLD = Vector((.9, .452, .11))


def blend(a, b, f):
    return Vector(a).lerp(Vector(b), min(1, max(0, f)))


def bell(t):
    return exp(-t*t)


def profile(keys, z):
    """Hermite interpolation of a list of sections arranged by height."""
    if z <= keys[0][0]:
        return keys[0][1:]
    if z >= keys[-1][0]:
        return keys[-1][1:]
    i = next(i for i in range(len(keys)-1) if z <= keys[i+1][0])
    a, b, c, d = keys[max(0, i-1)], keys[i], keys[i+1], keys[min(len(keys)-1, i+2)]
    interval = c[0] - b[0]
    t = (z - b[0]) / interval
    result = []
    for j in range(1, len(a)):
        m = (c[j]-a[j]) * interval / (c[0]-a[0])
        n = (d[j]-b[j]) * interval / (d[0]-b[0])
        result.append(b[j] + t * (m + t * (3*(c[j]-b[j])-2*m-n + t*(m+n-2*(c[j]-b[j])))))
    return result


class Portrait:
    def __init__(self):
        self.xyz, self.colors, self.faces, self.uv, self.surface = [], [], [], [], []
        self.head = False

    def point(self, p, tint):
        p = Vector(p)
        if self.head:
            neck = Vector((0, 0, 180))
            p = neck + Matrix.Rotation(-.084, 3, 'Z') @ Matrix.Rotation(.039, 3, 'Y') @ (p-neck)
        self.xyz.append(p / 1000)
        self.colors.extend((*tint, 1))
        return len(self.xyz)-1

    def polygon(self, ids, uv, surface):
        self.faces.append(ids)
        self.uv.extend(uv)
        self.surface.append(surface)

    def loft(self, rows, surface, wrap=True, caps=True):
        """Coordinates follow the profile. Cut a longitudinal UV seam on each closed loft."""
        count = len(rows[0])
        grid = [[self.point(p, color) for p, color in row] for row in rows]
        lengths = [0]
        for a, b in zip(rows, rows[1:]):
            lengths.append(lengths[-1] + sum((Vector(p)-Vector(q)).length for (p,_), (q,_) in zip(a,b))/count)
        width = max(sum((Vector(p)-Vector(q)).length for (p,_), (q,_) in
                        zip(row, row[1:] + (row[:1] if wrap else []))) for row in rows)
        cells = count if wrap else count-1
        for k, (a, b) in enumerate(zip(grid, grid[1:])):
            for i in range(cells):
                j = (i+1) % count
                u, v = width*i/cells, lengths[k]
                r, s = width*(i+1)/cells, lengths[k+1]
                self.polygon((a[i], a[j], b[j], b[i]), ((u,v), (r,v), (r,s), (u,s)), surface)
        if wrap and caps:
            for row, sign in [(grid[0], -1), (grid[-1], 1)]:
                radius = sum((self.xyz[i]-self.xyz[j]).length for i,j in zip(row, row[1:]+row[:1]))*1000/tau
                uv = [(radius*cos(tau*i/count), sign*radius*sin(tau*i/count)) for i in range(count)]
                self.polygon(row[::sign], uv[::sign], surface)

    def stroke(self, path, surface, sides=8, reference=(0,-1,0)):
        """Sweep a varying, elliptical section perpendicular to a center line."""
        rows = []
        ref = Vector(reference)
        for i,(p, width, depth, color) in enumerate(path):
            tangent = (Vector(path[min(len(path)-1,i+1)][0])-Vector(path[max(0,i-1)][0])).normalized()
            normal = tangent.cross(ref).normalized()
            ref = normal.cross(tangent).normalized()
            rows.append([(Vector(p) + depth*cos(a)*ref + width*sin(a)*normal, color)
                         for a in angles(sides)])
        self.loft(rows, surface)

    def oval(self, center, scale, color, surface, sides=12, rings=7):
        rows = []
        for j in range(rings):
            b = 1.41*(2*j/(rings-1)-1)
            rows.append([((center[0]+scale[0]*cos(b)*sin(a), center[1]-scale[1]*cos(b)*cos(a),
                           center[2]+scale[2]*sin(b)), color) for a in angles(sides)])
        self.loft(rows, surface)


def angles(n):
    return [tau*i/n-pi for i in range(n)]


# Height, half-width, front, back. The low sections sweep up from the chin into the jaw.
SKULL = [
    (161, 11, -80,-58), (164, 22,-90,-39), (170,34,-95,-16), (179,47,-96,14),
    (185,54,-96,29), (196,61,-97,46), (208,66,-96,61), (225,71,-94,79),
    (241,75,-93,91), (257,76,-92,99), (271,75,-92,104), (285,75,-94,106),
    (304,76,-92,106), (324,74,-87,99), (348,67,-73,85), (366,52,-52,66),
    (378,33,-27,43), (384,9,-3,22),
]
# Height, bridge, bridge width, alar breadth.
NOSE = [
    (215,0,8,0), (219,1,8,1), (222,7,9,3), (225,16,10,7), (229,21,11,10),
    (234,23,12,9), (239,21,12,6), (247,16,11,2), (259,11,10,0),
    (271,6,11,0), (282,2,13,0), (295,0,14,0),
]


def face(x, z, back=False):
    w, front, rear = profile(SKULL,z)
    u = abs(x)
    t = min(u/w,1)
    if back:
        return (front+rear)/2 + .5*(rear-front)*sqrt(max(0, 1-t*t))
    # Round the forehead and flatten the plane between the two cheekbones.
    power = 2.2 + .45*bell((z-245)/47)
    y = (front+rear)/2 - .5*(rear-front)*(1-t**power)**(1/power)
    d = 8.3*bell((u-32)/22)*bell((z-262)/13)  # eye sockets
    d -= 4.0*bell((u-29)/25)*bell((z-280)/9)
    d -= 5.1*bell((u-43)/18)*bell((z-241)/15)
    d += 1.6*bell((u-51)/12)*bell((z-214)/12)
    d += 3.3*bell((u-30)/5)*bell((z-204-(1 if x<0 else 0))/5)
    d -= 3.1*bell(u/25)*bell((z-201)/14)
    d += 2.1*bell(u/14)*bell((z-185)/5)
    d += 1.1*bell(u/3)*bell((z-214)/6)
    bridge, radius, wings = profile(NOSE,z)
    d -= bridge*bell(u/radius) + wings*bell((u-13)/6)
    return y+d*(1-t**9)


def complexion(x,z):
    u = abs(x)
    cheek = bell((u-41)/19)*bell((z-239)/14)
    eye = bell((u-32)/23)*bell((z-264)/14)
    nose = bell(u/21)*bell((z-229)/11)
    c = blend(BROWN,(.48,.112,.075),.76*cheek+.51*nose)
    c = blend(c,(.22,.062,.044),.68*eye)
    return c * (1-.24*bell((z-162)/12))


def cranium(model):
    azimuth = sorted([sign*a for sign in (-1,1) for a in
                      [.031*i for i in range(1,10)] + [.28+.054*i for i in range(1,12)]
                      + [.98,1.09,1.22,1.38,1.57,1.79,2.01,2.24,2.47,2.69,2.91]] + [0,-pi])
    heights = [161,163,166,170,175,180,183,186,189] + list(range(191,247,2))
    heights += list(range(247,287,3)) + [290,295,301,309,317,325,333,341,349,357,364,371,377,381,384]
    rows = []
    for z in heights:
        width = profile(SKULL,z)[0]
        row = []
        for a in azimuth:
            x = width*sin(a)
            y = face(x,z,cos(a)<0)
            row.append(((x,y,z),complexion(x,z) if cos(a)>0 else BROWN))
        rows.append(row)
    model.loft(rows,SKIN)


def eyes(model, side):
    """Fit a curved almond to each socket and trim the iris against the eyelids."""
    def socket(u):
        return 261.5 + 1.55*u + .5*side

    def boundary(u, upper):
        span = max(.00001,1-u*u)**.83
        amount = (8.44-.89*u) if upper else (-6.33-.70*u)
        return socket(u)+span*amount

    def eye_y(u,z):
        x = side*(32+20*u)
        amplitude = 1.78+5.35*(1-u*u)-.035*(z-socket(u))**2
        return face(x,z)-amplitude

    def sample(u,z,lift=0):
        return Vector((side*(32+20*u),eye_y(u,z)-lift,z))

    sclera = []
    lines = {True:[], False:[]}
    for j in range(7):
        v = j/6
        row = []
        for i in range(21):
            u = side*(i/10-1)*.996
            z = (1-v)*boundary(u,False)+v*boundary(u,True)
            tone = blend((.84,.75,.63),(.47,.26,.21),.79*u**6)
            row.append((sample(u,z),tone*(1-.35*v**3)))
            if j in (0,6):
                lines[j==6].append((u,z))
        sclera.append(row)
    model.loft(sclera,EYES,False)

    # Hazel radial fibers and a darker limbal ring.
    iris = []
    center = -.058 + .103*side
    cz = socket(center)+.52
    for r,base in [(.39,(.004,.002,.003)), (4.55,(.004,.002,.003)),
                   (4.83,(.118,.046,.014)), (6.35,(.245,.117,.031)),
                   (7.53,(.087,.038,.011)), (7.94,(.013,.006,.004)),
                   (8.68,(.014,.007,.004))]:
        row = []
        for a in angles(28):
            u = center + side*r*sin(a)/20
            z = cz+r*cos(a)
            z = max(boundary(u,False)+.12,min(boundary(u,True)-.12,z))
            value = 1 - .51*cos(a) + .13*sin(11*a)
            row.append((sample(u,z,.35+.35*(1-r*r/72)),Vector(base)*value))
        iris.append(row)
    # From the pupil outward, increasing angle runs clockwise as viewed from the front.
    model.loft(iris,EYES,caps=False)
    # Close the pupil with a flush dark center. Preserve an open perimeter at the limbus.
    start = len(model.xyz)-len(iris)*len(iris[0])
    center_uv = [(cos(a)*.39,sin(a)*.39) for a in angles(28)]
    model.polygon(list(range(start,start+28))[::-1],center_uv[::-1],EYES)
    for dx,dz,r in [(-2.75,3.62,1.47),(2.6,-2.8,.62)]:
        p = sample(center + side*dx/20,cz+dz,1.05)
        model.oval(p,(r,.47*r,r),(.99,.97,.86),EYES,8,5)

    for upper,outline in lines.items():
        lids = []
        lash, crease = [], []
        for v in [0,.19,.42,.72,1]:
            row = []
            for u,z in outline:
                taper = (1-u*u)**.49
                delta = (7 if upper else -5)*(.25+.75*taper)
                p = sample(u,z,.03)
                final_z = z+v*delta
                y = (1-v)*p.y + v*(face(p.x,z+delta)+1.2) - sin(pi*v)*1.74*taper
                tone = blend((.27,.065,.033), complexion(p.x,final_z),v**.4)
                row.append(((p.x,y,final_z),tone))
                if v==0:
                    lash.append((p, .23+(1.29 if upper else .31)*taper,.62,
                                 (.022,.006,.005) if upper else (.136,.036,.021)))
                if v==.72:
                    crease.append(((p.x,y-.04,final_z), .11+.28*taper,.23,(.16,.047,.025)))
            lids.append(row if upper else row[::-1])
        model.loft(lids,SKIN,False)
        model.stroke(lash,HAIR,6)
        if upper:
            model.stroke(crease,SKIN,5)

    brow = []
    for i in range(19):
        t = i/18
        x = side*(12+45*t)
        z = 281 + 5.3*sin(t*pi*.96) - 5.8*t**4 + 1.2*side*(1-t)
        r = .17 + 4*(1-t**2.1)*min(1,.51+5*t)
        brow.append(((x,face(x,z)-.87,z), r,.3+1.8*(1-t*t), ESPRESSO*(1+.72*t)))
    model.stroke(brow,HAIR,8)


def mouth(model):
    """A cupid's bow, slightly raised left corner, rounded lip volume and narrow smile line."""
    seam = []
    for upper in (True,False):
        rows = []
        for v in [0,.12,.32,.59,.82,1]:
            row = []
            for i in range(31):
                u = (i/15-1)*.995
                x = u*30
                curve = (1-u*u)**.76
                z0 = 199 + 4.7*u*u -.86*u + .59*bell(u/.17)
                height = (5.55+2*bell((abs(u)-.26)/.16)-.83*bell(u/.12)) if upper else -8.14
                z = z0 + height*v*curve
                projection = (2.9*(1-v) + (2.04 if upper else 3.5)*sin(pi*v))*curve - 1.1*v**6
                y = face(x,z) - .73 - projection
                color = blend((.162,.026,.018) if upper else (.217,.044,.036),
                              (.346,.079,.069) if upper else (.50,.139,.105),min(v*1.8,1))
                color = blend(color,complexion(x,z),v**6)
                row.append(((x,y,z),color))
                if v==0 and upper:
                    seam.append(((x,y-.08,z),.15+.78*curve,.34,(.074,.011,.010)))
            rows.append(row if upper else row[::-1])
        model.loft(rows,SKIN,False)
    model.stroke(seam,SKIN,6)
    for side in (-1,1):
        nostril = []
        for i in range(11):
            t = i/10
            x = side*(6.9+8.6*t)
            z = 224.6+2.2*sin(t*pi)+.38*t
            w = .13+1.17*sin(pi*t)**.72
            nostril.append(((x,face(x,z)-.34,z),w,.41,(.079,.013,.008)))
        model.stroke(nostril,SKIN,7)
    # A small constellation of sun freckles on each cheek.
    for x,z,r in [(-31,242,.71),(-40,245,1),(-45,242,.65),(-37,238,.58),(-51,239,1.05),
                  (32,240,.81),(41,243,1.11),(45,237,.79),(49,241,.54),(52,237,.75),(38,233,.62),
                  (17,244,.66),(-19,242,.75),(-12,244,.66),(34,214,1.22)]:
        model.oval((x,face(x,z)-.15,z),(r,.5*r,r),(.208,.057,.024),SKIN,6,4)


def ear(model,side):
    # Sculpted helix and recessed concha with the ear angled away from the skull.
    center = Vector((side*78, -4, 248))
    outward = Vector((side*.71,-.70,0))
    tangent = Vector((side*.70,.71,0))

    def local(u,v,d):
        return center + tangent*(u+.15*v) + Vector((0,.21*v,v)) + outward*d

    rows = []
    for radius,height,shade in [
        (.06,-8,.7),(.52,-7,.85),(.88,-4,.96),(1,.5,1),(.97,4,1),(.83,6,1),
        (.72,5,.84),(.62,1,.72),(.40,-.3,.56),(.15,-1,.45),
    ]:
        row = []
        for a in angles(20):
            u,v = 15*cos(a)*radius*(1+.25*sin(a)),29*sin(a)*radius
            p = local(u,v,height)
            row.append((p,blend(BROWN,(.502,.10,.062),.29)*shade))
        rows.append(row[::side])
    model.loft(rows,SKIN)
    fold = []
    for i in range(13):
        a = -1.46 + 3.62*i/12
        fold.append((local(6*cos(a),14*sin(a),2.4),1.86,2.3,BROWN*.92))
    model.stroke(fold,SKIN,6,reference=outward)
    model.oval(local(-2,-21,5.2),(4.55,4.55,4.55),GOLD,METAL,12,7)


def hair(model):
    """Sweep wavy flutes from the hairline to a twisted knot high on the crown."""
    rim = [
        (0,325),(.20,330),(.41,329),(.66,319),(.87,311),(.99,294),(1.09,281),
        (1.16,263),(1.24,267),(1.32,280),(1.50,282),(1.63,277),(1.77,251),
        (1.98,226),(2.4,218),(pi,214),
    ]
    axes = Vector((85,113,114))
    center = Vector((0,7,287))
    pole = Vector((0,.66,.75)).normalized()

    def wave(a,t,lift=0):
        z = profile(rim,abs(a))[0] + 3*sin(4*a)
        h = (z-center.z)/axes.z
        v = sqrt(1-h*h)
        root = Vector((v*sin(a), -v*cos(a),h))
        direction = root.slerp(pole,t)
        wind = .26*sin(t*pi)*(.7+.3*cos(a))
        direction = Matrix.Rotation(wind,3,'Z') @ direction
        flute = (1+cos(15*a + .54*sin(5*a)+.5*sin(8*t+2*a)))/2
        sweep = max(0,cos(a))**2
        size = 1 + .035*flute**.65 + (.008+.036*sweep)*sin(pi*t)**.7 + lift
        tint = ESPRESSO*(.66+.75*flute + .27*sin(7*a)**2 + .14*cos(8*t))
        return center+Vector([c*r*size for c,r in zip(direction,axes)]), tint

    rows = []
    for t,lift in [(0,-.32),(0,-.12),(.006,-.05),(.015,-.01)]+[(.03+.961*j/15,0) for j in range(16)]:
        row = [wave(a,t,lift) for a in angles(96)]
        rows.append(row)
    model.loft(rows,HAIR)
    # An offset bun, slightly irregular in section. A navy band gathers its base.
    z_axis = Vector((.06,.53,.845)).normalized()
    x_axis = Vector((1,0,0))
    y_axis = z_axis.cross(x_axis).normalized()
    x_axis = y_axis.cross(z_axis)
    origin = Vector((4,76,380))
    rows = []
    for j in range(18):
        b = 1.49*(j/8.5-1)
        row = []
        for a in angles(60):
            ridge = .5+.5*cos(10*a+1.1*sin(a*3))
            theta = a+.83*b
            radius = (53 + 5.2*ridge + 2*sin(a*2+b))*cos(b)
            p = origin+z_axis*(10+49*sin(b))+radius*(sin(theta)*x_axis-.96*cos(theta)*y_axis)
            row.append((p,ESPRESSO*(.65+1.15*ridge)))
        rows.append(row)
    model.loft(rows,HAIR)
    rows = []
    for z,r in [(-32,42),(-29,47),(-19,49),(-16,45)]:
        rows.append([(origin+z*z_axis+r*(sin(a)*x_axis-cos(a)*y_axis),NAVY) for a in angles(32)])
    model.loft(rows,CLOTH)


def jacket(model):
    """The knit neck, fitted jacket and two shaped, padded panels of the flotation collar."""
    rows = []
    for z,w,f,b in [
        (54,92,-85,69),(90,79,-70,69),(110,62,-59,62),(132,51,-50,59),
        (145,47,-46,59),(163,44,-45,58),(178,45,-48,57),(198,48,-50,53),(219,46,-48,50),
    ]:
        row = []
        for a in angles(36):
            neck = .038*bell((abs(a)-.53-(z-135)/140)/.21)
            p = (w*(1+neck)*sin(a),(f+b)/2-(b-f)/2*cos(a)*(1+neck),z)
            row.append((p,BROWN*(.69+.24*bell((z-148)/25))))
        rows.append(row)
    model.loft(rows,SKIN)

    coat = [
        (0,196,105),(2,200,108),(8,202,110),(30,201,109),(56,194,104),
        (76,181,98),(87,165,94),(94,146,90),(103,115,81),(115,89,72),
        (127,72,66),(130,66,63),(129,52,55),
    ]
    rows = []
    for z,w,d in coat:
        row = []
        for a in angles(64):
            s = sin(a)
            x = w*s
            y = -d*cos(a)
            zz = z - 9*max(0,cos(a))**4*min(1,z/90)
            fold = (1-.018*cos(15*a+.022*z))*min(1, z/32)
            y *= 1+.012*fold*sin(19*a+.059*z)
            tone = blend(NAVY,PETROL,.09+.62*abs(s)**2) * (.91+.09*fold)
            row.append(((x,y,zz),tone))
        rows.append(row)
    model.loft(rows,CLOTH)

    for s in (-1,1):
        # Axes run from the chest over the shoulder to the back.
        sections = [
            (87,-109,0,37,11),(87,-110,3,40,13),(87,-109,14,41,14),
            (87,-106,44,41,15),(88,-100,67,41,15),(90,-93,84,42,15),
            (93,-80,100,42,15),(96,-60,114,41,14),(99,-39,123,40,14),
            (101,-17,128,39,13),(102,11,129,39,13),(100,42,121,39,14),
            (96,67,105,41,15),(94,83,88,42,15),(89,96,64,42,15),
            (86,104,34,42,14),(85,107,4,40,13),(85,105,0,37,11),
        ]
        rows, tape, piping = [], [], []
        for i,(x,y,z,w,d) in enumerate(sections):
            a = Vector(sections[max(0,i-1)][:3])
            b = Vector(sections[min(i+1,len(sections)-1)][:3])
            n = Vector((0,a.z-b.z,b.y-a.y)).normalized() if i not in (0,len(sections)-1) else Vector((0, -1 if i==0 else 1,0))
            radial = Vector((s,0,0))
            p = Vector((s*x,y,z))
            # The outer edge follows the slope of the sleeve and rounds into the chest.
            def drape(t):
                return n*(12+10*t+1.8*t*t)

            row = []
            for angle in angles(20):
                t,v = sin(angle), cos(angle)
                off = radial*w*(1 if t>=0 else -1)*abs(t)**.66
                out = n*d*(1 if v>=0 else -1)*abs(v)**.66
                shade = blend(ORANGE, (.509,.041,.009), .40*(1-v))
                row.append((p+off+out-drape(off.dot(radial)/w),shade))
            rows.append(row[::s])
            if 1<=i<=16:
                piping.append((p+radial*(w-.9)+n*(.34*d)-drape(.975),1.8,1.8,NAVY))
            if 4<=i<=7:
                tape.append([(p + radial*(w*.82*t) - drape(.82*t) + n*(d*(1-abs(t*.82)**3)**(1/3)+.96),SILVER)
                             for t in [s*(j/5-1) for j in range(11)]])
        model.loft(rows,CLOTH)
        model.loft(tape,CLOTH,False)
        model.stroke(piping,CLOTH,6,reference=(s,0,0))

    # A stitched compass badge follows the left front panel's curvature.
    def badge(x,z,offset):
        t = x/41
        y = -110 + z*.089 + 10*t + 1.8*t*t + 5*abs(t)**3
        return (87+x,y-offset,33+z)

    rows = []
    for radius,lift,shade in [
        (17.6,-2,NAVY),(18.3,.8,NAVY),(17.5,1.74,NAVY),(16.9,1.9,GOLD),
        (15.9,1.9,GOLD),(15.4,1.88,NAVY),(12,1.92,NAVY),(6,2,NAVY),(1.5,2,NAVY),
    ]:
        rows.append([(badge(radius*cos(a),radius*sin(a),lift),shade) for a in angles(32)])
    model.loft(rows,CLOTH)
    for i in range(8):
        a = tau*i/8
        length = (13.6 if i%2==0 else 8.9)
        tint = SILVER if i%2 else GOLD
        rows = []
        for v,w in [(1.2,1.03),(3.9,2.33),(length,.16)]:
            row = []
            for u in [-w,0,w]:
                p = badge(v*cos(a)-u*sin(a), v*sin(a)+u*cos(a),2.7 if u else 3.35)
                row.append((p,tint*(1 if u<=0 else .48)))
            rows.append(row[::-1])
        model.loft(rows,CLOTH,False)
    model.oval(badge(0,0,3.22),(1.84,.84,1.84),GOLD,METAL,10,5)

    # Rolled storm collar cut lower at the zipper.
    rows = []
    for w,d,z in [(79,82,91),(78,79,117),(74,75,152),(73,73,156),(69,70,158),
                  (65,66,155),(62,63,146),(59,61,120),(57,59,105)]:
        row = []
        for a in angles(56):
            dip = 26*max(0,cos(a))**7
            p = (w*sin(a),4-d*cos(a),z-dip)
            shade = blend(NAVY,PETROL,max(0,(z-121)/37))
            row.append((p,shade))
        rows.append(row)
    model.loft(rows,CLOTH)
    # Twin cords and central zipper teeth follow the curved chest.
    zipline = [(0,-111),(8,-111),(30,-110),(56,-105),(76,-98),(90,-89),(103,-81),(116,-75),(130,-70)]
    for off,r,c in [(-5,2.8,PETROL),(5,2.8,PETROL),(0,2.1,(.255,.33,.38))]:
        line = [((off,y,z),r,r,c) for z,y in zipline]
        model.stroke(line,CLOTH,8)
    model.oval((0,-80,111),(5.4,4.5,8),SILVER,METAL)
    model.stroke([((0,-83,111),3,2,GOLD),((0,-91,101),3,2,GOLD),
                  ((0,-95,94),4.8,2,GOLD),((0,-95,92),3.9,1.7,GOLD)],METAL)


def make_object(model):
    mesh = bpy.data.meshes.new(NAME)
    mesh.from_pydata(model.xyz,[],model.faces,shade_flat=False)
    mesh.update()
    obj = bpy.data.objects.new(NAME,mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    uv = mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv",[v for pair in model.uv for v in pair])
    pigment = mesh.color_attributes.new(name="Pigment",type='BYTE_COLOR',domain='POINT')
    pigment.data.foreach_set("color",model.colors)
    for name,roughness,metal in [
        ("Sunlit skin",.59,0),("Hazel eyes",.26,0),("Chestnut hair",.547,0),
        ("Watch jacket",.73,0),("Marine hardware",.29,.82)
    ]:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        shader = nodes["Principled BSDF"]
        shader.inputs["Roughness"].default_value = roughness
        shader.inputs["Metallic"].default_value = metal
        if name == "Chestnut hair":
            shader.inputs["Specular IOR Level"].default_value = .32
        color = nodes.new("ShaderNodeVertexColor")
        color.layer_name = pigment.name
        color.location = (-450,240)
        mat.node_tree.links.new(color.outputs["Color"],shader.inputs["Base Color"])
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index",model.surface)
    mesh.polygons.foreach_set("use_smooth",[True]*len(mesh.polygons))
    mesh.update()
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(shape_method="AABB",margin_method="FRACTION",margin=.0018,
                            rotate=True,rotate_method='CARDINAL')
    bpy.ops.object.mode_set(mode='OBJECT')
    obj.asset_mark()
    obj["asset_id"] = IDENT
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    bpy.context.view_layer.update()
    return obj


def preview(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 14
    scene.cycles.use_denoising = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 2
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 1100
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.filepath = str(IMAGE)
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Portrait studio")
    scene.world.use_nodes = True
    world = scene.world.node_tree.nodes["Background"]
    world.inputs[0].default_value = (.49,.62,.78,1)
    world.inputs[1].default_value = .36
    # A seamless cyclorama sweeps up behind the shoulders.
    backdrop = bpy.data.meshes.new("Cyclorama")
    edge = [(-2,-.0001),(.22,-.0001),(.29,.012),(.34,.048),(.37,.11),(.38,.18),(.38,2)]
    backdrop.from_pydata([(x,y,z) for y,z in edge for x in (-2,2)],[],
                         [(i,i+1,i+3,i+2) for i in range(0,2*len(edge)-2,2)],shade_flat=False)
    bg = bpy.data.objects.new("Backdrop",backdrop)
    bpy.context.collection.objects.link(bg)
    mat = bpy.data.materials.new("Ocean slate")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.046,.097,.121,1)
    backdrop.materials.append(mat)

    def aim(obj,at):
        obj.rotation_euler = (Vector(at)-obj.location).to_track_quat("-Z","Y").to_euler()

    bpy.ops.object.camera_add(location=(.369,-1.32,.372))
    camera = bpy.context.object
    camera.data.lens = 92
    scene.camera = camera
    aim(camera,(0,0,.207))
    for pos,energy,size,col in [
        ((-.43,-.52,.71),10,.36,(1,.81,.65)),
        ((.43,-.42,.31),4,.38,(.59,.80,1)),
        ((.23,.245,.65),9,.31,(.74,.89,1)),
        ((-.35,.16,.4),2.8,.29,(1,.60,.34))
    ]:
        bpy.ops.object.light_add(type='AREA',location=pos)
        lamp = bpy.context.object
        lamp.data.energy = energy
        lamp.data.shape = 'DISK'
        lamp.data.size = size
        lamp.data.color = col
        aim(lamp,(0,-.018,.255))
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    bpy.context.preferences.filepaths.save_version = 0
    for path in [BLEND,GLB]:
        path.parent.mkdir(exist_ok=True)
    model = Portrait()
    jacket(model)
    model.head = True
    cranium(model)
    hair(model)
    mouth(model)
    for side in [-1,1]:
        eyes(model,side)
        ear(model,side)
    obj = make_object(model)
    bpy.ops.export_scene.gltf(filepath=str(GLB),use_selection=True,export_extras=True,export_yup=True)
    obj.data.calc_loop_triangles()
    entry = {
        "id": IDENT, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(),"object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(d,4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry,indent=2)+"\n")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                space = area.spaces.active
                space.shading.color_type = 'VERTEX'
                space.region_3d.view_distance = .68
                space.region_3d.view_location.z = .22
                space.region_3d.view_rotation = Vector((-.25,1,-.11)).to_track_quat('-Z','Y')
                space.clip_start = .001
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)
    preview(scene)
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(IMAGE))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)


if __name__ == "__main__":
    main()
