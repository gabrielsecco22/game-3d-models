"""Build a single pierced-ear accessory with Blender 4.5 LTS, in background mode."""

import json
from math import cos, pi, radians, sin
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


PACK = Path(__file__).resolve().parents[1]
REPO = PACK.parents[1]
ASSET_ID = "jade-earring"
LABEL = "Jade Drop Earring"
BLEND = PACK / "library" / f"{ASSET_ID}.blend"
EXPORT = PACK / "exports" / f"{ASSET_ID}.glb"
PREVIEW = PACK / "preview.png"
UP = Vector((0, 0, 1))
# The hoop sits obliquely across the lobe, with the pendant facing forward.
ANGLE = radians(25)
SPAN = Vector((sin(ANGLE), cos(ANGLE), 0))
AXLE = Vector((cos(ANGLE), -sin(ANGLE), 0))
HOOP_RADIUS = 5.7

bpy.ops.wm.read_factory_settings(use_empty=True)
mesh = bpy.data.meshes.new(LABEL)
stock = bmesh.new()
color_layer = stock.loops.layers.float_color.new("Finish")


def finish(name, color, metallic, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.diffuse_color = (*color, 1)
    material.metallic = metallic
    material.roughness = roughness
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = material.diffuse_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    tint = material.node_tree.nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "Finish"
    tint.location = (-520, 270)
    material.node_tree.links.new(tint.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(material)
    return len(mesh.materials) - 1


# Per-corner color preserves the cut pattern with just two material slots.
metal = finish("Polished honey gold", (.91, .53, .175), 1, .215)
gem = finish("Jadeite", (.012, .24, .127), .06, .21)
GOLD = (metal, (.91, .53, .175, 1))
SATIN = (metal, (.73, .35, .104, 1))
PIVOT = (metal, (.19, .072, .025, 1))
JADE = [
    (gem, (.012, .24, .127, 1)),
    (gem, (.005, .123, .083, 1)),
    (gem, (.025, .348, .204, 1)),
]


def face(vertices, material, smooth=False):
    result = stock.faces.new(vertices)
    result.material_index, tint = material
    for loop in result.loops:
        loop[color_layer] = tint
    result.smooth = smooth


def connect(first, second, material, smooth=True):
    for i in range(len(first)):
        face((first[i - 1], first[i], second[i], second[i - 1]), material, smooth)


def circle(center, axis_a, axis_b, steps):
    points = []
    for i in range(steps):
        angle = i * 2 * pi / steps
        points.append(stock.verts.new(center + axis_a * cos(angle) + axis_b * sin(angle)))
    return points


def turned(center, axis, profile, material=GOLD, steps=16):
    """Lathe a small part from a series of (distance along axis, radius) pairs in mm."""
    axis_a = axis.orthogonal().normalized()
    axis_b = axis.cross(axis_a)
    loops = []
    for offset, radius in profile:
        loops.append(circle(center + offset * axis, axis_a * radius, axis_b * radius, steps))
    for start, end in zip(loops, loops[1:]):
        connect(start, end, material)
    face(loops[0], material)
    face(loops[-1], material)


def radial(angle):
    return SPAN * sin(angle) + UP * cos(angle)


def hoop_at(angle):
    return HOOP_RADIUS * (radial(angle) - UP)


def band(start, end, radius, segments, sides=14, material=GOLD):
    loops = []
    for i in range(segments + 1):
        angle = radians(start + i * (end - start) / segments)
        loops.append(circle(hoop_at(angle), AXLE * radius, radial(angle) * radius, sides))
    for first, second in zip(loops, loops[1:]):
        connect(first, second, material)
    face(loops[0], material)
    face(loops[-1], material)


def hinge_and_hoop():
    # Front and rear leaves end at the same hinge barrel. The finer upper wire
    # crosses the lobe at the origin and enters a stepped sleeve at each end.
    band(-130, -39, .88, 21)
    band(39, 230, .88, 42)
    band(-40, 40, .395, 16, 10)
    for direction in (-1, 1):
        anchor = radians(39 * direction)
        tangent = direction * (SPAN * cos(anchor) - UP * sin(anchor))
        turned(hoop_at(anchor), tangent,
               [(-.28, .72), (-.25, .86), (-.16, .94), (.18, .94), (.26, .87)])
        for angle in (45, 49):
            band(direction * (angle - .7), direction * (angle + .7), .918, 1,
                 material=SATIN)
    pivot = hoop_at(radians(-130))
    turned(pivot, AXLE, [(-.98, .81), (-.89, .97), (-.66, 1.04),
                         (.66, 1.04), (.89, .97), (.98, .81)], SATIN, 20)
    for direction in (-1, 1):
        side = direction * AXLE
        turned(pivot, side, [(.975, .48), (1.0, .48)], PIVOT)
        turned(pivot, side, [(.99, .37), (1.05, .37), (1.09, .27)])


def suspension():
    loops = []
    center = UP * -11.91
    for step in range(30):
        angle = step * 2 * pi / 30
        radius = AXLE * cos(angle) + UP * sin(angle)
        loops.append(circle(center + 1.52 * radius, radius * .34, SPAN * .34, 9))
    for i, loop in enumerate(loops):
        connect(loops[i - 1], loop, GOLD)
    turned(UP * -13.72, UP, [(-.79, 1.02), (-.67, 1.12), (-.35, .76),
                              (-.16, .66), (.04, .68), (.15, .75), (.25, .69),
                              (.31, .51)], steps=20)


# The stone and its mounting share a pear-shaped outline. Each entry is an
# (X, Z) position on the right half, ordered from the tip to the bottom.
HALF = [(0, 6.9), (.87, 6.1), (1.75, 4.91), (2.59, 3.55),
        (3.36, 2.09), (4.03, .57), (4.47, -.96), (4.56, -2.42),
        (4.3, -3.74), (3.65, -4.86), (2.72, -5.76), (1.42, -6.31), (0, -6.48)]
OUTLINE = HALF + [(-x, z) for x, z in HALF[-2:0:-1]]


def stone_loop(depth, scale, stride=1, phase=0):
    loop = []
    for x, z in OUTLINE[phase::stride]:
        loop.append(stock.verts.new((x * scale, depth, -21.83 + scale * (z + .72))))
    return loop


def setting():
    # Closed rounded bezel with a recessed back and raised polished lip.
    # Use parallel offsets for a uniform rim around both the tip and the sides.
    profile = [(-.93, -.08), (-.98, .08), (-.92, .28), (-.75, .45),
               (.51, .45), (.68, .32), (.72, .04), (.62, -.15), (-.78, -.15)]
    rings = [[] for _ in profile]
    for i, (x, z) in enumerate(OUTLINE):
        previous = Vector(OUTLINE[i - 1])
        following = Vector(OUTLINE[(i + 1) % len(OUTLINE)])
        tangent = (following - previous).normalized()
        normal = Vector((-tangent.y, tangent.x))
        for ring, (depth, offset) in zip(rings, profile):
            point = (x + normal.x * offset, depth, -21.11 + z + normal.y * offset)
            ring.append(stock.verts.new(point))
    for i, loop in enumerate(rings):
        connect(rings[i - 1], loop, SATIN if i == 4 else GOLD)


def cut_stone():
    girdle = stone_loop(-.89, 1)
    upper = stone_loop(-1.64, .79, stride=2, phase=1)
    table = stone_loop(-2.12, .515, stride=2)
    pavilion = stone_loop(.54, 1)
    back = stone_loop(1.84, .49, stride=2, phase=1)
    connect(girdle, pavilion, JADE[1], smooth=False)
    for i in range(len(table)):
        k = i * 2
        # Alternate star and kite facets, preserving hard normals at every seam.
        face((girdle[k-1], girdle[k], upper[i-1]), JADE[1])
        face((girdle[k], girdle[k+1], upper[i]), JADE[0])
        face((upper[i-1], girdle[k], table[i]), JADE[(i + 1) % 3])
        face((girdle[k], upper[i], table[i]), JADE[(i + 2) % 3])
        face((table[i-1], upper[i-1], table[i]), JADE[0])
        face((pavilion[k-1], pavilion[k], back[i-1]), JADE[1])
        face((pavilion[k], pavilion[k+1], back[i]), JADE[2])
        face((pavilion[k], back[i], back[i-1]), JADE[i % 3])
    face(table, JADE[0])
    face(back, JADE[1])


def build_mesh():
    hinge_and_hoop()
    suspension()
    setting()
    cut_stone()
    bmesh.ops.recalc_face_normals(stock, faces=list(stock.faces))
    stock.to_mesh(mesh)
    stock.free()
    obj = bpy.data.objects.new(LABEL, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=radians(60), island_margin=.008)
    bpy.ops.object.mode_set(mode="OBJECT")
    # Model in millimeters for robust unwrapping, store and export in meters.
    for vertex in mesh.vertices:
        vertex.co *= .001
    mesh.update()
    bpy.context.view_layer.update()
    return obj


def studio(obj):
    """Render in a temporary scene at display scale for macro photography."""
    stage = bpy.data.scenes.new("Jewelry studio")
    scene = bpy.context.scene
    bpy.context.window.scene = stage
    stage.world = bpy.data.worlds.new("Soft fill")
    stage.world.use_nodes = True
    stage.world.node_tree.nodes["Background"].inputs[0].default_value = (.19, .21, .26, 1)
    stage.render.engine = "CYCLES"
    stage.cycles.samples = 32
    stage.cycles.use_denoising = True
    stage.render.resolution_x = 860
    stage.render.resolution_y = 1000
    stage.render.resolution_percentage = 100
    stage.render.filepath = str(PREVIEW)
    stage.render.image_settings.color_mode = "RGB"
    stage.render.image_settings.compression = 85
    stage.view_settings.look = "AgX - Medium High Contrast"

    copy = obj.copy()
    copy.scale = (1000,) * 3
    stage.collection.objects.link(copy)
    target = Vector((0, 0, -13.7))

    def aim(equipment):
        equipment.rotation_euler = (target - equipment.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.camera_add(location=(28, -77, -5))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 34.2
    aim(camera)
    stage.camera = camera

    bpy.ops.mesh.primitive_plane_add(size=150, location=(0, 10, -14),
                                      rotation=(pi / 2, 0, 0))
    backdrop = bpy.data.materials.new("Slate")
    backdrop.use_nodes = True
    backdrop.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
        .012, .027, .036, 1)
    bpy.context.object.data.materials.append(backdrop)

    for location, energy, width, height, tint in [
        ((-17, -19, 0), 8300, 9, 28, (1, .88, .73)),
        ((18, -3, -14), 5100, 5, 32, (.76, .88, 1)),
        ((-11, 4, -17), 2400, 4, 15, (.83, .93, 1)),
        ((-3, 3, 13), 6800, 15, 13, (1, .83, .73)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.object
        light.data.shape = "RECTANGLE"
        light.data.size = width
        light.data.size_y = height
        light.data.spread = radians(120)
        light.data.energy = energy
        light.data.color = tint
        aim(light)
    bpy.ops.render.render(write_still=True)
    bpy.context.window.scene = scene
    bpy.data.scenes.remove(stage)
    bpy.data.orphans_purge(do_recursive=True)


def main():
    for path in (BLEND, EXPORT):
        path.parent.mkdir(exist_ok=True)
    obj = build_mesh()
    studio(obj)
    obj.asset_mark()
    obj["asset_id"] = ASSET_ID
    description = "Gold hinged hoop with a faceted green stone in a pear-shaped bezel. Static mesh."
    tags = ["human", "earring", "jewelry", "accessory", "gold", "jade"]
    obj.asset_data.description = description
    for tag in tags:
        obj.asset_data.tags.new(tag)
    with bpy.context.temp_override(id=obj):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))

    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.length_unit = "MILLIMETERS"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.clip_start = .0001
                space.overlay.show_floor = False
                space.overlay.show_axis_x = False
                space.overlay.show_axis_y = False
                space.shading.type = "MATERIAL"
                view = space.region_3d
                view.view_distance = .064
                view.view_location = (0, 0, -.0137)
                view.view_rotation = Vector((-28, 77, -8.7)).to_track_quat("-Z", "Y")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    bpy.ops.export_scene.gltf(filepath=str(EXPORT), use_selection=True, export_extras=True)
    mesh.calc_loop_triangles()
    entry = {
        "id": ASSET_ID,
        "kind": "mesh",
        "label": LABEL,
        "description": description,
        "tags": tags,
        "blender": {"path": BLEND.relative_to(REPO).as_posix(), "object": LABEL},
        "glb": EXPORT.relative_to(REPO).as_posix(),
        "dimensions_m_xyz_blender": [round(axis, 7) for axis in obj.dimensions],
        "triangles": len(mesh.loop_triangles),
        "pivot": "earlobe piercing, center of the upper wire",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
