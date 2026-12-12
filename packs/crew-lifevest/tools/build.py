"""Build an original workboat flotation vest in Blender 4.5. Units below are mm."""
import json
from math import sin, cos, pi, exp, floor
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
ID = "crew-lifevest"
TITLE = "Crew Life Vest"
DESC = "Orange foam work vest with bound armholes, reflective shoulder patches, twin webbing belts and a utility pocket."
TAGS = ["crew", "life jacket", "marine", "workwear", "flotation"]
BLEND = ROOT / "library" / (ID + ".blend")
GLB = ROOT / "exports" / (ID + ".glb")
IMAGE = ROOT / "preview.png"

# sRGB, roughness, metallic and textile weave.
FABRICS = {
    "Orange ripstop": ((248, 84, 12), .56, 0, "grid"),
    "Burnt orange": ((190, 48, 9), .6, 0, "grid"),
    "Binding": ((27, 35, 44), .59, 0, "cloth"),
    "Lining": ((49, 59, 67), .72, 0, "cloth"),
    "Webbing": ((38, 46, 54), .58, 0, "rib"),
    "Reflector": ((206, 222, 227), .31, .31, "prism"),
    "Acetal": ((26, 33, 38), .32, 0, ""),
    "Release tabs": ((55, 66, 77), .38, 0, ""),
    "Hardware": ((150, 163, 169), .25, .88, ""),
    "Thread": ((238, 151, 73), .72, 0, ""),
    "Grey thread": ((121, 133, 138), .68, 0, ""),
    "Signal yellow": ((255, 186, 18), .39, 0, ""),
}
ORANGE, RUST, BLACK, LINING, BELT, SILVER, CLIP, GREY, STEEL, THREAD, STITCH, GOLD = range(len(FABRICS))
V = Vector
vertices, faces, uvs, colors, smooth = [], [], [], [], []


def material(title, color, rough, metal, pattern):
    mat = bpy.data.materials.new(title)
    mat.use_nodes = True
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    mat.diffuse_color = (*[(c / 255)**2.2 for c in color], 1)
    shader.inputs["Roughness"].default_value = rough
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Base Color"].default_value = mat.diffuse_color
    if not pattern:
        return mat
    # Each fabric swatch repeats every 96 mm. All pattern periods divide 256 px.
    rng = np.random.default_rng(240)
    y, x = np.mgrid[:256, :256]
    strength = 1 + rng.normal(0, .037, x.shape)
    if pattern == "grid":
        strength += .045 * np.cos((x - y) * pi / 2)
        for axis in (x, y):
            strength += .06 * (axis % 16 == 0) - .063 * (axis % 16 == 1)
    elif pattern == "rib":
        strength += .15 * np.cos(x * pi / 2) + .13 * np.cos(y * pi)
        strength += .11 * (y % 8 == 0)
    elif pattern == "cloth":
        strength += .1 * np.cos((x + y) * pi / 2)
    else:
        strength += .047 * np.sign(np.cos((x - y) * pi / 8) * np.cos((x + y) * pi / 8))
    pixels = np.ones((256, 256, 4), dtype=np.float32)
    pixels[:, :, :3] = np.clip(strength[:, :, None] * np.asarray(color) / 255, 0, 1)
    img = bpy.data.images.new(title, width=256, height=256, alpha=False)
    img.pixels.foreach_set(pixels.ravel())
    img.pack()
    img.filepath_raw = "//" + title + ".png"
    img.packed_files[0].filepath = img.filepath_raw
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.location = (-390, 310)
    tex.image = img
    tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return mat


def vertex(v):
    vertices.append(V(v))
    return len(vertices) - 1


def face(ids, coords, mat, soft=True):
    faces.append(ids)
    colors.append(mat)
    uvs.extend([(u/96, v/96) for u, v in coords])
    smooth.append(soft)


def quilt(surface, us, vs, width, height, thickness, fabric, rim, inner=None, edge=1):
    """Two rounded skins and a bound edge. The two outer samples roll toward the seam."""
    layers = []
    for top in (True, False):
        grid = []
        for j, v in enumerate(vs):
            row = []
            for i, u in enumerate(us):
                d = min(i, len(us)-i-1, j, len(vs)-j-1)
                radius = (0.24, 0.79, .97)[d] if d < 3 else 1.
                depth = (radius - 1) * .5 if top else -(1 + radius) * .5
                row.append(vertex(surface(u, v, thickness * depth)))
                if i and j:
                    mat = fabric if top else (rim if inner is None else inner)
                    if min(i, len(us)-i, j, len(vs)-j) <= edge:
                        mat = rim
                    face([grid[-1][i-1], grid[-1][i], row[i], row[i-1]],
                         [(us[a]*width, vs[b]*height) for a, b in
                          [(i-1, j-1), (i, j-1), (i, j), (i-1, j)]], mat)
            grid.append(row)
        layers.append(grid)
    for layer in layers:
        path = layer[0] + [r[-1] for r in layer[1:]] + layer[-1][-2::-1] + [r[0] for r in layer[-2::-1]]
        if layer is layers[0]:
            outer = path
        else:
            start = 0
            for i in range(1, len(path)):
                end = start + (vertices[path[i]]-vertices[path[i-1]]).length
                face([outer[i-1], outer[i], path[i], path[i-1]],
                     [(start,0), (end,0), (end,thickness), (start,thickness)], rim)
                start = end


def cord(path, radius, mat, count=6):
    path = [V(p) for p in path]
    closed = path[0] == path[-1]
    axis = V((0, 1, 0))
    length = 0
    for i, p in enumerate(path):
        direction = (path[min(i+1,len(path)-1)] - path[max(i-1,0)]).normalized()
        if closed and i in (0, len(path)-1):
            direction = (path[1] - path[-2]).normalized()
        if abs(direction.dot(axis)) > .99:
            axis = V((1, 0, 0))
        side = direction.cross(axis).normalized()
        axis = side.cross(direction).normalized()
        if closed and i == len(path)-1:
            row = first
        else:
            row = [vertex(p + radius*(axis*cos(2*pi*k/count) + side*sin(2*pi*k/count))) for k in range(count)]
        if i:
            end = length + (path[i]-path[i-1]).length
            for k in range(count):
                n = (k+1) % count
                s, t = k*radius*2*pi/count, (k+1)*radius*2*pi/count
                face([previous[k],previous[n], row[n],row[k]], [(length,s),(length,t),(end,t),(end,s)], mat)
            length = end
        if i == 0:
            first = row
        if not closed and i in (0,len(path)-1):
            face(row, [(radius*cos(2*pi*k/count),radius*sin(2*pi*k/count)) for k in range(count)], mat, False)
        previous = row


def block(center, size, mat, radius=1.2, angle=0):
    """Rounded injection-moulded parts with planar broad faces."""
    x, y, z = center
    w, d, h = [a/2 for a in size]
    r = min(radius, .96*w, .96*d, .96*h)
    def point(a, b, c):
        return V((x+a*cos(angle)-c*sin(angle), y+b, z+a*sin(angle)+c*cos(angle)))
    for i, (b, shrink) in enumerate([(-d, r*.6), (-d+r*.6,0), (d-r*.6,0), (d,r*.6)]):
        shape = []
        for j in range(4):
            for k in range(3):
                theta = pi*(j+k/2)/2
                a = (w-r)*(1 if j in [0,3] else -1) + (r-shrink)*cos(theta)
                c = (h-r)*(1 if j < 2 else -1) + (r-shrink)*sin(theta)
                shape.append((a, c))
        row = [vertex(point(a,b,c)) for a,c in shape]
        if i in (0,3):
            face(row, shape, mat, False)
        if i:
            for k in range(12):
                n = (k+1)%12
                face([last[k],last[n], row[n], row[k]], [(k, i-1), (k+1, i-1), (k+1, i), (k, i)], mat)
        last = row


# Cross sections run from the front hem, over the shoulder, down to the rear.
# First and last points define the neck and arm hole edges.
SECTIONS = [
    ((10,-152,  1), (176,-154,  1), (199,-42, 12)),
    (( 8,-155, 60), (178,-156, 60), (204,-46, 60)),
    (( 8,-162,155), (190,-162,155), (216,-45,155)),
    (( 8,-169,210), (190,-169,210), (218,-55,208)),
    (( 8,-175,263), (145,-176,263), (184,-116,255)),
    ((19,-174,315), (110,-174,315), (162,-135,310)),
    ((52,-163,370), (105,-157,370), (156,-130,365)),
    ((83,-135,423), (133,-128,418), (171,-105,405)),
    ((93,-100,463), (146, -97,458), (191, -76,445)),
    ((97, -53,493), (144, -53,484), (195, -41,470)),
    ((95,  10,502), (145,  10,494), (196,  15,477)),
    ((84,  62,493), (143,  65,486), (197,  60,468)),
    ((52, 110,472), (139, 110,466), (194,  91,446)),
    (( 3, 144,426), (119, 143,426), (178, 102,407)),
    (( 1, 148,354), (122, 148,354), (174, 115,349)),
    (( 1, 149,280), (149, 151,280), (193, 102,273)),
    (( 1, 147,210), (186, 146,210), (218,  48,208)),
    (( 1, 145,155), (183, 144,155), (216,  40,155)),
    (( 1, 139, 60), (179, 138, 60), (204,  42, 60)),
    (( 4, 138,  1), (175, 138,  1), (200,  42, 12)),
]


def outline(u, t):
    i = min(18, max(0, floor(t)))
    v = t-i
    def section(j):
        a,b,c = [V(p) for p in SECTIONS[j]]
        return a*((1-u)**2) + b*(2*u*(1-u)) + c*(u*u)
    b, c = section(i), section(i+1)
    a = section(i-1) if i else 2*b-c
    d = section(i+2) if i < 18 else 2*c-b
    return b + .5*v*(c-a+v*(2*a-5*b+4*c-d+v*(3*(b-c)+d-a)))


def pad(sign, u, t, offset=0):
    base = outline(u, t)
    normal = (outline(u+.001,t)-base).cross(outline(u,t+.001)-base).normalized()
    # Front flotation is thicker than the yoke. Slight gathers near bound edges.
    depth = 1 - .43 * exp(-((t-10)/3.1)**4) - .17 * exp(-((t-16)/3)**4)
    ripple = sin(23*t+5*u+sign)*exp(-min(u,1-u)*16) + .4*sin(17*u+3*t)
    p = base + normal*(offset*depth + ripple)
    return V((sign*p.x, p.y, p.z))


def shells(sign):
    us = [0,.026,.057,.105,.17,.25,.33,.42,.5,.58,.67,.75,.83,.895,.943,.974,1]
    ts = [0,.12,.26] + [v/2 for v in range(1,38)] + [18.74,18.88,19]
    ts = sorted(ts + [3.25,3.75,4.25,4.75,5.25,6.25,7.25,7.75,8.25,8.75,9.25,9.75,10.25,10.75,11.25,11.75,12.25,12.75])
    quilt(lambda u,t,d:pad(sign,u,t,d), us, ts, 193, 56, 47, ORANGE, BLACK, LINING)
    for u in [.062,.938]:
        cord([pad(sign,u,t,-.65) for t in ts[2:-2]], .83, RUST, 4)
    # Reflective strips on both sides of the shoulders.
    for start, end in [(5.67,8.98), (11.32,13.45)]:
        def patch(u, v, d):
            t = start + (end-start)*v
            center = .5
            span = min(.62, 56 / (outline(.93,t)-outline(.07,t)).length)
            return pad(sign,center+(u-.5)*span,t,d+3.05)
        quilt(patch,[0,.035,.19,.5,.81,.965,1],[0,.016,.08,.16,.24,.32,.4,.5,.6,.68,.76,.84,.92,.984,1],
              64, (end-start)*56, 4.1, SILVER, RUST)
    # Tapered side inserts sit underneath the armholes.
    def insert(u,v,d):
        z = 13+197*v - 18*sin(pi*u)*v
        w = 201 + .077*z - .0034*(u*132-66)**2
        return V((sign*(w+d), 132*u-66, z))
    quilt(insert, [0,.06,.17,.33,.5,.67,.83,.94,1], [0,.04,.1,.3,.5,.7,.9,.96,1],
          132,197,23,LINING,BLACK)


def belt_line(sign, i, u, h, d):
    # Straight across the closure, bowed around the ribs, straight at the rear seam.
    z = (60 if i == 1 else 155) + h
    if u <= 1 or u >= 1.5:
        back = u >= 1.5
        t = 19-i if back else i
        f = 2.5-u if back else u
        a = outline(f,t)
        b = outline(f+.001,t)-a
        n = V((b.y,-b.x,0)).normalized()
        if back:
            n = -n
        p = a + (d+5 + .085*h)*n
        if back and u == 2.5:
            p.x = 0
    else:
        v = (u-1)*2
        p = belt_line(1,i,1,h,d).lerp(belt_line(1,i,1.5,h,d),v)
        p.x += 5*sin(pi*v)
    return V((p.x*sign,p.y,z))


def belts(sign, i):
    us = [.066,.075,.105,.16,.23,.31,.4,.5,.6,.7,.8,.9,1,1.12,1.25,1.38,1.5,
          1.6,1.7,1.8,1.9,2,2.1,2.2,2.3,2.4,2.47,2.49,2.5]
    quilt(lambda u,v,d:belt_line(sign,i,u,v,d), us, [-20,-19,-17,0,17,19,20],
          255,1,4,BELT,BLACK,BELT)
    for h in (-17,17):
        cord([belt_line(sign,i,u,h,.2) for u in us[2:-3]], .46, STITCH, 4)
    # Strap loops with folded-under ends and transverse bartacks.
    for center in [.366, .832, 1.747]:
        def keeper(u,v,d):
            at = center + (u-.5)*.091
            tuck = max(0, abs(v)-20)
            return belt_line(sign,i,at,v,d+3.6-.68*tuck)
        quilt(keeper, [0,.07,.23,.5,.77,.93,1], [-33,-32,-29,-24,-20,0,20,24,29,32,33],
              23,1,4,BLACK,BLACK)
        for v in [-25,25]:
            cord([keeper(u,v,.15) for u in [.08,.5,.92]], .62, STITCH, 4)


def buckle(i):
    y,z = (-164,60) if i==1 else (-171,155)
    def piece(x, depth, h, width, thick, height, mat=CLIP, r=1.3):
        block((x,y-depth,z+h), (width,thick,height), mat,r)
    for sign in (-1,1):
        for h in (-22,22):
            piece(34*sign,0,h,23,10,5,CLIP,2.4)
        piece(44*sign,0,0,6,11,46,CLIP,2.4)
    piece(29,0,0,5,11,45)
    piece(-6,0,0,48,11,35,CLIP,4)
    piece(-21,0,0,19,13,47,CLIP,5)
    piece(20,0,0,10,13,45,CLIP,3)
    piece(2,1,0,29,11,21,CLIP,4)
    for s in (-1,1):
        piece(1,2,s*18,23,9,9,GREY,3)
        for x in [-5,0,5]:
            piece(x,6.7,s*18,1.6,1.5,6,CLIP,.66)


def pocket():
    # Pleated bellows patch on the left chest.
    def patch(u,v,d):
        t = 2.85 + 2.03*v
        # Compensate for the rapidly varying span of the underlying chest panel.
        target = 39 + (101 - 8*v)*u
        lo, hi = 0., 1.
        for _ in range(14):
            f = (lo+hi)*.5
            if outline(f,t).x < target:
                lo = f
            else:
                hi = f
        return pad(1, f, t, 16 + d + 2.3*sin(pi*u)*sin(pi*v))
    us = [0,.022,.07,.13,.33,.56,.79,.91,.97,1]
    quilt(patch,us,[0,.024,.08,.15,.4,.65,.87,.95,.98,1],116,112,20,ORANGE,RUST)
    def flap(u,v,d):
        return patch(u,.677+.35*v+(.075*abs(2*u-1))*(1-v),d+6.2)
    quilt(flap,us,[0,.08,.19,.5,.81,.92,1],116,39,7,ORANGE,BLACK)
    cord([flap(u,.2,.53) for u in us[2:-2]], .72, THREAD, 5)
    for f in [.078,.906]:
        cord([patch(f,v,-.4) for v in [.084,.15,.4,.56,.71]], .65, THREAD, 4)
    def tab(u,v,d):
        return flap(.396+.166*u, -.29+.57*v,d+2)
    quilt(tab,[0,.095,.32,.68,.905,1],[0,.08,.28,.72,.92,1],20,21,3,BLACK,BLACK)
    cord([tab(u,.58,.16) for u in [.09,.5,.91]], .65, STITCH, 4)


def whistle():
    # D-ring, tether and a moulded signal whistle.
    def loop(u,v,d):
        return pad(-1,.29+.165*u,4.25+.74*v,d+4.4)
    quilt(loop,[0,.075,.18,.5,.82,.925,1],[0,.05,.15,.5,.85,.95,1],34,41,6,BELT,BLACK)
    for v in [.29,.85]:
        cord([loop(u,v,.37) for u in [.09,.5,.91]],.72,STITCH,4)
    center = loop(.5,.12,-1)
    def hook(x,y,z):
        return center + V((x,y-.23*x,z))
    path = [hook(-16,0,0),hook(16,0,0)]
    for i in range(11):
        a = -pi*i/10
        path.append(hook(21*cos(a),-5,-11+20*sin(a)))
    path.append(hook(-16,0,0))
    cord(path, 2.45, STEEL, 8)
    x,y,z = center
    cord([hook(-4,-5,-25), hook(-9,-9,-28), hook(-9,-11,-33), hook(-5,-12,-38),
          hook(2,-12,-42), hook(8,-10,-42), hook(11,-8,-38), hook(9,-5,-33),
          hook(4,-4,-28), hook(-4,-5,-25)],1.8,BLACK)
    def part(dx,depth,h,w,d,l,mat,r=1):
        block((x+dx,y-depth,z+h),(w,d,l),mat,r,.185)
    part(8,9,-48,19,14,15,GOLD,3)
    part(14,10,-78,21,13,49,GOLD,3)
    part(20,10,-105,18,11,15,GOLD,2)
    part(11,16.6,-64,13,1,8,CLIP,.4)
    for k in [-1,0,1]:
        part(15+k*5,16.5,-85,2,2,23,GOLD,.9)
    part(21,10,-112.5,12,7,2,CLIP,.8)


def back():
    # Flat central overlap and upper rescue handle.
    def join(u,v,d):
        return V((u,outline(0,v).y+d+2,outline(0,v).z))
    quilt(join,[-30,-27,-21,-12,0,12,21,27,30],
          [12.92,12.97,13.14,13.5,14,15,16,17,18,18.44,18.65,18.78],
          1,68,39,ORANGE,RUST,LINING)
    def binding(u,v,d):
        return V((u, 139 + d, v))
    quilt(binding,[-24,-21,-16,0,16,21,24],[1,3,5,9,14,17,20],
          1,1,33,BLACK,BLACK)
    def handle(u,v,d):
        return V((u, 127+65*sin(pi*(u+76)/152)+d, 353+77*sin(pi*(u+76)/152)+v))
    quilt(handle,[-76,-72,-66,-60,-44,-24,0,24,44,60,66,72,76],
          [-16,-15,-13,0,13,15,16],1.3,1,5,BELT,BLACK)


    for sign in [-1,1]:
        def anchor(u,v,d):
            return pad(sign,.192 + .162*u,13.59+.97*v,d+3.8)
        quilt(anchor,[0,.076,.21,.5,.79,.924,1],[0,.05,.12,.3,.5,.7,.88,.95,1],
              33,62,6,BLACK,BLACK)
        for v in (.19,.81):
            cord([anchor(u,v,.23) for u in (.08,.5,.92)], .62, STITCH, 4)


def build():
    for sign in [-1,1]:
        shells(sign)
        for i in (1,2):
            belts(sign,i)
    for i in (1,2):
        buckle(i)
    pocket()
    whistle()
    back()
    mesh = bpy.data.meshes.new(TITLE)
    low = np.min(vertices,axis=0)
    high = np.max(vertices,axis=0)
    origin = (low+high)/2
    origin[2] = low[2]
    mesh.from_pydata((np.asarray(vertices)-origin)/1000,[],faces)
    mesh.update()
    obj = bpy.data.objects.new(TITLE,mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for name,params in FABRICS.items():
        mesh.materials.append(material(name,*params))
    mesh.polygons.foreach_set("material_index",np.asarray(colors,dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth",np.asarray(smooth,dtype=bool))
    uv = mesh.uv_layers.new(name="Fabric")
    uv.data.foreach_set("uv",np.asarray(uvs,dtype=np.float32).ravel())
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    assert all(e.is_manifold for e in bm.edges)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    mesh.calc_loop_triangles()
    bpy.context.view_layer.update()
    obj.asset_mark()
    obj.asset_data.license = "MIT"
    obj.asset_data.description = DESC
    obj["asset_id"] = ID
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    return obj


def studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 960
    scene.render.resolution_y = 1018
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(IMAGE)
    scene.world = bpy.data.worlds.new("Blue hour")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (.5,.62,.83,1)
    bg.inputs[1].default_value = .41
    bpy.ops.mesh.primitive_plane_add(size=100,location=(0,0,-.0001))
    bpy.context.object.data.materials.append(material("Slate",(61,82,93),.78,0,""))
    def aim(obj):
        obj.rotation_euler = (V((0,0,.234))-obj.location).to_track_quat("-Z","Y").to_euler()
    bpy.ops.object.camera_add(location=(.645,-1.52,.79))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 93
    aim(scene.camera)
    for p, power, size, color in [
        ((-.65,-.81,1.15),32,.75,(1,.93,.81)),
        ((.85,-.64,.68),16,.69,(.76,.89,1)),
        ((.23,.75,1.1),39,.7,(.66,.83,1)),
    ]:
        bpy.ops.object.light_add(type="AREA",location=p)
        lamp = bpy.context.object
        lamp.data.energy = power
        lamp.data.size = size
        lamp.data.color = color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.preferences.filepaths.save_version = 0
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    obj = build()
    for s in bpy.data.screens:
        for area in s.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params is not None:
                    space.params.directory = b" " * 256
                    space.params.directory = b"//"
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.shading.color_type = "TEXTURE"
                view.region_3d.view_distance = .98
                view.region_3d.view_location.z = .245
                view.region_3d.view_rotation = V((-.4,1,-.26)).to_track_quat("-Z","Y")
    entry = {
        "id": ID, "kind": "mesh", "label": TITLE, "description": DESC, "tags": TAGS,
        "blender":{"path":BLEND.relative_to(ROOT.parents[1]).as_posix(),"object":TITLE},
        "glb":GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender":[round(a,5) for a in obj.dimensions],
        "triangles":len(obj.data.loop_triangles),"pivot":"base-center"
    }
    (ROOT/"entry.json").write_text(json.dumps(entry,indent=2)+"\n")
    bpy.ops.export_scene.gltf(filepath=str(GLB),use_selection=True,export_extras=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)
    studio()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[TITLE]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(IMAGE))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND),compress=True)


if __name__ == "__main__":
    main()
