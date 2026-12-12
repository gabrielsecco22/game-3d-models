"""Build the deck-mounted magnetic compass in Blender 4.5 LTS."""
import json
from math import cos, dist, pi, radians, sin, tau
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zlib

import bpy
from mathutils import Vector
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ID = "marine-compass"
NAME = "Marine Magnetic Compass"
DESCRIPTION = ("Deck-mounted compass with a glazed dome, brass bezel, twin adjustment caps "
               "and a 16-point rose with one-degree graduations.")
TAGS = ["marine", "bridge", "compass", "navigation", "instrument"]
BLEND = ROOT / "library" / f"{ID}.blend"
GLB = ROOT / "exports" / f"{ID}.glb"
PREVIEW = ROOT / "preview.png"
SIZE = 2048
CARD_RADIUS = .33
CARD_CENTER = .34
CASE, BRASS, RUBBER, CHROME, RED, CARD, GLASS = range(7)

# A narrow monoline alphabet drawn on a 6 by 10 grid. Multiple strokes
# are separated by spaces, and 'a' means the top of the grid.
GLYPHS = {
    "0": "2002082a4a68624020", "1": "083a30 0060",
    "2": "082a4a6866020060", "3": "092a4a6866456362401001 2545",
    "4": "505a0363", "5": "6a0a06466462401001",
    "6": "6a3a080220406263452503", "7": "0a6a20",
    "8": "254564624020020425 4566684a2a080625",
    "9": "003062684a2a0807254567",
    "N": "000a606a", "E": "6a0a0060 0555", "W": "0a1036506a",
    "S": "694a2a080726446362402001",
}


def compass_print():
    """Rasterize the card in millimeters, with the north mark along local +Y."""
    n = round(CARD_RADIUS * SIZE)
    c = round(CARD_CENTER * SIZE)
    step = 78 / n
    line = (np.arange(-n-5, n+5, dtype=np.float32) + .5) * step
    x, y = np.meshgrid(line, line)
    radius, angle = np.hypot(x, y), np.arctan2(x, y)
    ink = (12, 27, 38)
    chalk = (244, 242, 213)
    coral = (255, 75, 47)
    gold = (201, 163, 94)
    face = np.full((*x.shape, 3), ink, dtype=np.uint8)

    def circle(r, width, color):
        face[np.abs(radius - r) < width * .5] = color

    for r, width, color in [(76.8, .65, chalk), (68.4, .36, gold),
                            (57.4, .46, gold), (56.5, .18, gold),
                            (39, .45, gold), (37.7, .2, gold),
                            (13.6, .4, gold), (8.5, .8, gold)]:
        circle(r, width, color)
    for interval, length, width, color in [(1, 2.7, .34, chalk), (5, 5, .67, chalk),
                                            (10, 6.7, .85, chalk), (30, 7.5, 1.35, gold)]:
        period = radians(interval)
        delta = np.abs((angle + period / 2) % period - period / 2)
        face[(delta * radius < width / 2) & (radius >= 76.6 - length) & (radius < 76.6)] = color

    # Half-lit facets on each kite separate the four levels of the rose.
    for offset, stride, tip, width, shade in [
        (22.5, 45, 27, 3.5, (68, 104, 114)),
        (45, 90, 34.5, 5.2, gold),
        (0, 90, 41, 7.4, chalk),
    ]:
        sector = radians(stride)
        a = (angle - radians(offset) + sector/2) % sector - sector/2
        local_x, local_y = radius * np.sin(a), radius * np.cos(a)
        edge = (tip - local_y) * width / (tip - 11) - np.abs(local_x)
        face[edge > -.65] = ink
        face[edge > 0] = shade
        face[(edge > .45) & (local_x > 0)] = (33, 57, 67)
        if offset == 0:
            north = (edge > 0) & (y > np.abs(x))
            face[north] = coral
            face[north & (x > 0) & (edge > .45)] = (154, 40, 27)
    circle(8, 1.4, ink)
    circle(8.6, .32, gold)
    face[(np.abs(x) < 1.65) & (y > 69) & (y < 76.8)] = coral

    def letters(word, bearing, distance, height, stroke, color, upright=False):
        t = radians(bearing)
        center_x, center_y = sin(t) * distance, cos(t) * distance
        # Evaluate only a tight box around each word.
        extent = height * max(1, len(word) * .58)
        region = tuple(slice(int((v - extent) / step + n + 5),
                             int((v + extent) / step + n + 6)) for v in (center_y, center_x))
        dx, dy = x[region] - center_x, y[region] - center_y
        u, v = (dx, dy) if upright else (dx*cos(t)-dy*sin(t), dx*sin(t)+dy*cos(t))
        u, v = u / height * 10, v / height * 10 + 5
        for i, char in enumerate(word):
            left = (i - (len(word)-1)/2) * 9 - 3
            for path in GLYPHS[char].split():
                points = [(left + int(a), int(b, 11)) for a, b in zip(path[::2], path[1::2])]
                for (ax, ay), (bx, by) in zip(points, points[1:]):
                    du, dv = bx-ax, by-ay
                    along = np.clip(((u-ax)*du+(v-ay)*dv) / max(du*du+dv*dv, 1), 0, 1)
                    d = np.hypot(u-ax-along*du, v-ay-along*dv) - stroke*5/height
                    alpha = np.clip(.5-d*height/(10*step), 0, 1)[..., None]
                    face[region] = (1-alpha) * face[region] + alpha * color

    for bearing in range(0, 360, 30):
        letters(f"{bearing:03d}", bearing, 63, 6.1, 1, coral if not bearing else chalk)
    # Small brass lozenges mark the halfway bearings without crowding the numerals.
    offset = (angle % radians(30)) - radians(15)
    face[np.abs(offset)*radius + np.abs(radius - 63)*.55 < 1.35] = gold
    for i, word in enumerate(["N", "NE", "E", "SE", "S", "SW", "W", "NW"]):
        diagonal = i % 2
        letters(word, i*45, 46 if diagonal else 48.6, 6.1 if diagonal else 9.2,
                .95 if diagonal else 1.65, coral if i == 0 else gold if diagonal else chalk, True)
    pixels = np.full((SIZE, SIZE, 3), ink, dtype=np.uint8)
    pixels[c-n-5:c+n+5, c-n-5:c+n+5] = face
    return pixels


def png(pixels):
    """Write untagged, lossless RGB without depending on external libraries."""
    def block(key, payload):
        return (struct.pack(">I", len(payload)) + key + payload
                + struct.pack(">I", zlib.crc32(key + payload)))

    h, w = pixels.shape[:2]
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels[::-1])
    return (b"\x89PNG\r\n\x1a\n" + block(b"IHDR", header)
            + block(b"IDAT", zlib.compress(rows, 9)) + block(b"IEND", b""))


def material(name, color, metal, roughness, texture=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = color
    shader = mat.node_tree.nodes["Principled BSDF"]
    for key, value in [("Base Color", color), ("Metallic", metal),
                       ("Roughness", roughness), ("Alpha", color[3])]:
        shader.inputs[key].default_value = value
    if color[3] < 1:
        mat.surface_render_method = "BLENDED"
        mat.use_backface_culling = True
    if texture is not None:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.location = (-650, 300)
        with TemporaryDirectory() as temp:
            filename = Path(temp) / (name + ".png")
            filename.write_bytes(png(texture))
            tex.image = bpy.data.images.load(str(filename))
            tex.image.pack()
            tex.image.filepath_raw = "//" + filename.name
            tex.image.packed_files[0].filepath = tex.image.filepath_raw
        mat.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return mat


def surfaces():
    rng = np.random.default_rng(1961)
    grain = rng.normal(0, 3, (512, 1)) + rng.normal(0, 2, (512, 512))
    brass = np.clip([215, 164, 94] + grain[..., None], 0, 255).astype(np.uint8)
    return [
        material("Midnight enamel", (.014, .043, .061, 1), .25, .29),
        material("Turned brass", (.67, .37, .112, 1), .89, .285, brass),
        material("Graphite gasket", (.006, .01, .013, 1), .08, .53),
        material("Satin nickel", (.48, .53, .55, 1), .92, .25),
        material("Vermilion index", (.88, .044, .013, 1), .2, .29),
        material("Compass rose", (.012, .027, .039, 1), .02, .51, compass_print()),
        material("Optical cover", (.20, .39, .48, .115), .45, .157),
    ]


class Instrument:
    """Profiles and planar details are specified in mm. Every shell gets its own UV island."""
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.islands = []
        self.moving = []

    def point(self, xyz):
        self.vertices.append(tuple(v * .001 for v in xyz))
        return len(self.vertices) - 1

    def island(self, width, height):
        self.islands.append((width, height, []))
        return self.islands[-1][2]

    def face(self, indices, uv, mat, island=None, smooth=True):
        self.faces.append((indices, uv, mat, smooth))
        if island is not None:
            island.append(uv)

    def turn(self, profile, material_id, n=96, origin=(0, 0, 0), azimuth=None,
             caps=True, closed=False, phase=0, knurl=0, dial=False, dome=False):
        """Revolve a section, optionally around a horizontal shaft facing outwards."""
        if azimuth is None:
            u, v, axis = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        else:
            u, v = Vector((cos(azimuth), sin(azimuth), 0)), Vector((0, 0, 1))
            axis = u.cross(v)
        origin = Vector(origin)
        angles = [tau*i/n + phase for i in range(n)]
        rings = []
        for r, z in profile:
            rings.append([self.point(origin + axis*z + (u*cos(a)+v*sin(a))*(r + knurl*(i%2)))
                          for i, a in enumerate(angles)])
        max_r = max(r for r, z in profile)
        if closed:
            rings.append(rings[0])
            profile = [*profile, profile[0]]
        length = sum(dist(p, q) for p, q in zip(profile, profile[1:]))
        width = tau * max_r
        strip = self.island(2*max_r, 2*max_r) if dome else self.island(width, length)

        def disc(level, i, side=1):
            r = profile[level][0]
            return (max_r + r*cos(angles[i]), max_r + side*r*sin(angles[i]))

        t = 0
        for level, (lower, upper) in enumerate(zip(rings, rings[1:])):
            stop = t + dist(profile[level], profile[level+1])
            for i in range(n):
                j = (i + 1) % n
                a, b = width*i/n, width*(i+1)/n
                uv = ([(a, t), (b, t), (b, stop), (a, stop)] if not dome else
                      [disc(level, i), disc(level, j), disc(level+1, j), disc(level+1, i)])
                self.face([lower[i], lower[j], upper[j], upper[i]], uv, material_id, strip,
                          smooth=not knurl and n > 8)
            t = stop
        if caps and not closed:
            for k, side in [(0, -1), (-1, 1)]:
                ring = rings[k][::side]
                if dial and side == 1:
                    uv = [(CARD_CENTER+CARD_RADIUS*cos(a), CARD_CENTER+CARD_RADIUS*sin(a))
                          for a in angles]
                    self.face(ring, uv, CARD, smooth=False)
                else:
                    patch = self.island(2*max_r, 2*max_r)
                    self.face(ring, [disc(k, i, side) for i in range(n)[::side]],
                              material_id, patch, smooth=False)
        if dome:
            pole = self.point(origin + axis*141)
            for i in range(n):
                j = (i+1) % n
                self.face([rings[-1][i], rings[-1][j], pole],
                          [disc(-1, i), disc(-1, j), (max_r, max_r)], material_id, strip)

    def slot(self, center, angle, radius, azimuth=None):
        """Darkened flat screwdriver recess with clipped ends."""
        d, w = radius * .79, radius * .14
        if azimuth is None:
            u, v = Vector((1, 0, 0)), Vector((0, 1, 0))
        else:
            u, v = Vector((cos(azimuth), sin(azimuth), 0)), Vector((0, 0, 1))
        a, b = u*cos(angle)+v*sin(angle), v*cos(angle)-u*sin(angle)
        uv = [(0, w), (.65*w, 0), (2*d-.65*w, 0), (2*d, w), (2*d-.65*w, 2*w), (.65*w, 2*w)]
        points = [self.point(Vector(center)+a*(x-d)+b*(y-w)) for x, y in uv]
        self.face(points, uv, RUBBER, self.island(2*d, 2*w), False)

    def index(self, side):
        # A stationary pointer sits just above the graduation ring.
        y = side
        points = [(0, y*73.5, 85), (3.2, y*84, 89), (-3.2, y*84, 89)]
        if side < 0:
            points.reverse()
        top = [self.point(p) for p in points]
        lower = [self.point((x, y, z-1.45)) for x, y, z in points]
        uv = [(0, 0), (6.4, 0), (3.2, 11)]
        self.face(top, uv, RED, self.island(6.4, 11), False)
        self.face(lower[::-1], uv.copy(), RED, self.island(6.4, 11), False)
        for i in range(3):
            j = (i+1)%3
            w = dist(points[i], points[j])
            self.face([lower[i], lower[j], top[j], top[i]],
                      [(0, 0), (w, 0), (w, 1.45), (0, 1.45)], RED, self.island(w, 1.45), False)

    def build(self):
        # An elastomer foot, a flared stand and the hollow cup supporting the card.
        self.turn([(113, 0), (116, .6), (116, 2.8), (113, 3.3)], RUBBER)
        self.turn([(116, 2.5), (119, 2.7), (120, 3.8), (120, 8), (119.3, 9.2),
                   (117.5, 10), (93, 10), (88, 10.5), (84, 12), (81, 15.8),
                   (79, 23), (79, 29), (81, 30), (82, 32), (82, 48),
                   (83, 51), (89, 57), (96, 62), (98, 66), (98, 71),
                   (97, 72), (96, 72.6), (96, 75), (98.6, 76), (99, 78),
                   (99, 82), (97, 83), (85, 83), (81, 81), (78, 78)], CASE)
        self.turn([(79, 23.4), (80.1, 24), (80.1, 26.5), (79, 27)], BRASS)
        self.turn([(96, 72.7), (97, 73), (97, 74.6), (96, 75)], BRASS)
        self.turn([(96, 81), (102, 81.7), (102.5, 82.5), (102.5, 84.5),
                   (102, 85), (80, 85), (80, 79.5)], RUBBER, closed=True)
        self.turn([(101, 84.6), (103, 85.3), (104, 86.5), (104, 89.6),
                   (103.6, 90.3), (102.2, 91), (102.2, 91.9), (103.3, 92.4),
                   (103.3, 93.3), (102.5, 94), (100.5, 94.2), (89.3, 94.2),
                   (87, 93.1), (86, 90.5), (86, 85)], BRASS, closed=True)
        self.turn([(88, 84.7), (88, 92), (87, 93.8), (85.7, 94.1),
                   (84.7, 93.2), (81.5, 85), (81, 84.7)], RUBBER, closed=True)

        # Keep the independently movable print and its rim on one isolated shell.
        start = len(self.vertices)
        self.turn([(76, 79.6), (78.7, 80), (78.7, 82.1), (78, 82.8)], BRASS, dial=True)
        self.moving = list(range(start, len(self.vertices)))
        self.turn([(6.6, 82.8), (7, 83.3), (6.9, 84.1), (5, 84.6), (4.7, 85.5),
                   (4.1, 87), (2.1, 88), (1, 88.15)], BRASS, n=32)
        self.turn([(1.9, 87.9), (1.6, 88.4), (1, 88.65)], RUBBER, n=16)
        self.index(1)
        self.index(-1)
        # The spherical lens is a single shell, so real-time renderers composite it once.
        self.turn([(99*sin(radians(i)), 42+99*cos(radians(i)))
                   for i in range(60, 0, -4)], GLASS, caps=False, dome=True)

        for i in range(8):
            a = tau*i/8 + pi/8
            x, y = 94.8*cos(a), 94.8*sin(a)
            self.turn([(4.7, 94), (4.7, 94.25), (4.3, 94.55)], RUBBER, n=16, origin=(x, y, 0))
            self.turn([(3.9, 94.4), (4, 94.8), (3.7, 95.5), (3.25, 95.7)],
                      CHROME, n=16, origin=(x, y, 0))
            self.slot((x, y, 95.76), a * 7.277, 3.6)

        for i in range(8):
            a = tau*i/8
            x, y = 109*cos(a), 109*sin(a)
            self.turn([(7.3, 9.7), (7.5, 10.5), (7.2, 11.3), (6.8, 11.5)],
                      CHROME, n=16, origin=(x, y, 0))
            self.turn([(5.6, 11.4), (6.1, 12.1), (6.1, 15.7), (5.1, 16.4)],
                      BRASS, n=6, origin=(x, y, 0), phase=i*.93)
            self.slot((x, y, 16.47), i*1.27 + .4, 4.9)

        for sign in (-1, 1):
            a = radians(29 * sign)
            center = (0, 0, 40.5)
            self.turn([(13, 79), (13, 82.7), (12.3, 84.4), (11.5, 84.7)],
                      CASE, n=32, origin=center, azimuth=a)
            self.turn([(10.8, 84), (11, 85.2), (10.7, 86.2)],
                      RUBBER, n=32, origin=center, azimuth=a)
            self.turn([(9.3, 86), (9.8, 86.8), (9.8, 93.1), (9.1, 94)],
                      BRASS, n=64, origin=center, azimuth=a, knurl=.64)
            self.turn([(8.4, 93.9), (8.3, 94.5), (7.2, 95), (5.3, 95)],
                      CHROME, n=32, origin=center, azimuth=a)
            self.slot((95.1*sin(a), -95.1*cos(a), 40.5), sign * .45, 7.35, a)
        return self.finish()

    def unwrap(self):
        """Place the dial in the lower left and pack the remaining islands around it."""
        for unit in range(1000, 2400, 50):
            boxes = [(0, .68, 1, .32), (.68, 0, .32, .68)]
            placements = []
            for w, h, patch in sorted(self.islands, key=lambda item: -item[1]):
                W, H = w/unit + .003, h/unit + .003
                choices = [b for b in boxes if b[2] >= W and b[3] >= H]
                if not choices:
                    break
                box = min(choices, key=lambda b: b[3])
                x, y, width, height = box
                boxes.remove(box)
                boxes.extend([(x+W, y, width-W, H), (x, y+H, width, height-H)])
                placements.append((x+.0015, y+.0015, patch))
            else:
                for x, y, patch in placements:
                    for uv in patch:
                        uv[:] = [(x+u/unit, y+v/unit) for u, v in uv]
                return
        raise ValueError("Mechanical UV layout does not fit.")

    def finish(self):
        self.unwrap()
        mesh = bpy.data.meshes.new(NAME)
        mesh.from_pydata(self.vertices, [], [f[0] for f in self.faces])
        mesh.update()
        obj = bpy.data.objects.new(NAME, mesh)
        bpy.context.collection.objects.link(obj)
        for mat in surfaces():
            mesh.materials.append(mat)
        coords = mesh.uv_layers.new(name="UV0")
        for poly, (_, uv, slot, smooth) in zip(mesh.polygons, self.faces):
            poly.material_index = slot
            poly.use_smooth = smooth
            for i, p in zip(poly.loop_indices, uv):
                coords.data[i].uv = p
        obj.vertex_groups.new(name="Compass Card").add(self.moving, 1, "REPLACE")
        obj["asset_id"] = ID
        obj.asset_mark()
        obj.asset_data.description = DESCRIPTION
        for tag in TAGS:
            obj.asset_data.tags.new(tag)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.context.view_layer.update()
        mesh.calc_loop_triangles()
        return obj


def aim(obj, center):
    obj.rotation_euler = (Vector(center)-obj.location).to_track_quat("-Z", "Y").to_euler()


def render():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.use_stamp_filename = False
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 920
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(PREVIEW)
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (.48, .58, .71, 1)
    background.inputs["Strength"].default_value = .37
    bpy.ops.mesh.primitive_plane_add(size=25, location=(0, 0, -.0001))
    bpy.context.object.data.materials.append(material("Slate", (.057, .087, .115, 1), .07, .54))
    bpy.ops.object.camera_add(location=(.129, -.422, .51))
    camera = scene.camera = bpy.context.object
    camera.data.lens = 78
    center = (0, 0, .032)
    aim(camera, center)
    for pos, power, width, height, color in [
        ((-.44, .06, .32), 5.7, .14, .40, (1, .86, .67)),
        ((.435, .22, .16), 4.2, .085, .35, (.65, .8, 1)),
        ((-.19, .37, .12), 3.4, .30, .045, (.65, .86, 1)),
        ((.04, -.38, .35), 2.6, .48, .42, (.87, .96, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        obj = bpy.context.object
        obj.data.shape = "RECTANGLE"
        obj.data.size, obj.data.size_y = width, height
        obj.data.energy, obj.data.color = power, color
        aim(obj, center)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.scene.unit_settings.system = "METRIC"
    for path in (BLEND, GLB):
        path.parent.mkdir(exist_ok=True)
    obj = Instrument().build()
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.color_type = "TEXTURE"
                    space.shading.type = "MATERIAL"
                    space.region_3d.view_distance = .39
                    space.region_3d.view_location.z = .05
                    space.region_3d.view_rotation = Vector((.19, -.65, .83)).to_track_quat("Z", "Y")
                    space.clip_start = .001
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b" " * 256
                    space.params.directory = b"//"
    entry = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION,
        "tags": TAGS, "blender": {"path": BLEND.relative_to(ROOT.parents[1]).as_posix(), "object": NAME},
        "glb": GLB.relative_to(ROOT.parents[1]).as_posix(),
        "dimensions_m_xyz_blender": [round(x, 5) for x in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "base-center",
    }
    (ROOT / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    # Render a fresh import. The preview therefore shows the actual game asset,
    # including the packed dial and the alpha-blended dome.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(GLB))
    assert len(bpy.data.objects) == 1
    imported = bpy.data.objects[NAME]
    assert imported.type == "MESH" and len(imported.data.uv_layers) == 1
    imported.data.calc_loop_triangles()
    assert len(imported.data.loop_triangles) == entry["triangles"]
    assert [round(x, 5) for x in imported.dimensions] == entry["dimensions_m_xyz_blender"]
    assert bpy.data.materials["Optical cover"].surface_render_method == "BLENDED"
    render()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    bpy.context.preferences.filepaths.save_version = 0
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
