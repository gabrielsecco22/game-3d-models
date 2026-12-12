"""Build a fictional bathymetry tile in Blender 4.5 LTS. All lengths are meters."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import struct
import zlib

import bpy
import numpy as np
from mathutils import Vector

PACK = Path(__file__).resolve().parents[1]
ID = "channel-shoal"
NAME = "Channel Bend and Submerged Shoals"
BLEND = PACK / "library" / f"{ID}.blend"
GLB = PACK / "exports" / f"{ID}.glb"
PREVIEW = PACK / "preview.png"
DESCRIPTION = (
    "Synthetic 160 × 120 m channel bed with a curved thalweg, submerged sandbanks "
    "and sediment waves. Synthetic depth colors run from sandy gold in the shallows "
    "to indigo in deep water, with 1 m contours. For illustration only."
)
TAGS = ["bathymetry", "hydrography", "channel", "sandbank", "underwater", "synthetic"]
WIDTH, HEIGHT = 160, 120


def synthetic_depths():
    """Return positive depths from water level, row zero at the south (-Y) edge."""
    x, y = np.meshgrid(np.linspace(-80, 80, 137), np.linspace(-60, 60, 103))
    # Sweep a deeper thread through alternating bends, widening at the crossings.
    offset = y - 19 * np.sin(x / 22) + 2.1 * np.cos(x / 11)
    span = 18 + 3.2 * np.cos(x / 15) + 1.2 * np.sin(x / 10)
    creek = np.exp(-(offset / span)**2)
    depth = 4.9 + 1.15 * np.cos(y / 19 + x / 37) + .42 * np.cos(x / 9 - y / 12)
    depth += 8.4 * creek + 1.65 * np.exp(-((offset - 2) / 8)**2)
    # Curved point bars and a submerged outer shoal.
    for cx, cy, length, width, skew, rise in [
        (-32, 15, 35, 15, .20, 4.25), (32, -17, 33, 13, .22, 4.15),
        (62, -39, 31, 10, -.28, 2.35), (-59, 41, 29, 11, -.29, 2.25),
        (-48, -49, 26, 11, -.22, 1.50), (48, 48, 32, 12, -.12, 1.75),
    ]:
        u = (x - cx) / length
        v = (y - cy - skew * (x - cx)) / width - np.sign(cy) * .36 * u**2
        depth -= rise * np.exp(-u**2 - v**2)
    # Small asymmetric sand waves, aligned in patches along the channel.
    phase = x * .92 + .39 * y + 1.25 * np.sin(y / 6 - x / 15) + .42 * np.cos(x / 6)
    waves = np.sin(phase) + .22 * np.sin(2 * phase + .7)
    depth += (.13 + .09 * np.cos(x / 12 + y / 10)) * waves * (.95 - .56 * creek)
    depth += .055 * np.sin(x / 2.1 + y / 2.9) * np.cos(y / 1.9)
    return depth


def vertex_colors(depths):
    """Piecewise linear ramp in scene-linear RGB, keyed to absolute water depth."""
    stops = [0, 1.75, 3.25, 4.8, 6.5, 9, 12, 15, 18]
    colors = np.array([
        [238, 153, 67], [255, 190, 92], [213, 229, 171], [99, 205, 181],
        [39, 166, 175], [25, 120, 163], [30, 77, 137], [35, 44, 102], [20, 23, 60],
    ]) / 255
    rgb = ((colors + .055) / 1.055)**2.4
    return np.stack([np.interp(depths, stops, channel) for channel in rgb.T], axis=-1)


def contour_mask(depths):
    """Sample depths on the actual triangle planes to trace fractional-meter contours."""
    w, h = 2048, 2048
    ny, nx = np.array(depths.shape) - 1
    u, v = np.meshgrid((np.arange(w) + .5) * nx / w, (np.arange(h) + .5) * ny / h)
    ix, iy = u.astype(int), v.astype(int)
    fx, fy = u - ix, v - iy
    # The south-west to north-east diagonal is shared by both triangles.
    z00, z11 = depths[iy, ix], depths[iy + 1, ix + 1]
    z10, z01 = depths[iy, ix + 1], depths[iy + 1, ix]
    z = z00 * (1 - np.maximum(fx, fy)) + z11 * np.minimum(fx, fy)
    z += np.maximum(fx - fy, 0) * z10 + np.maximum(fy - fx, 0) * z01
    slope = np.hypot(*np.gradient(z, HEIGHT / h, WIDTH / w))
    level = np.round(z)
    major = level % 5 == 0
    sigma = np.clip(slope, .012, .42) * np.where(major, .165, .095)
    mask = 1 - np.where(major, .39, .225) * np.exp(-.5 * ((z - level) / sigma)**2)
    # Store an 8-bit sRGB neutral multiplier. PNG row order starts at +Y.
    pixels = np.rint(255 * (1.055 * mask**(1/2.4) - .055)).astype(np.uint8)
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    header = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels[::-1])
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def build(depths):
    """Accept a rectangular grid in meters, spanning X west to east and Y south to north."""
    depths = np.asarray(depths, dtype=float)
    if depths.ndim != 2 or min(depths.shape) < 2 or not np.isfinite(depths).all() or depths.min() <= 0:
        raise ValueError("Provide a complete 2D grid of finite positive depths.")
    rows, cols = depths.shape
    u, v = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    coords = np.stack(((u - .5)*WIDTH, (v - .5)*HEIGHT, -depths), axis=-1)
    faces = []
    for j in range(rows - 1):
        for i in range(cols - 1):
            a = j * cols + i
            faces.extend([(a, a+1, a+cols+1), (a, a+cols+1, a+cols)])
    mesh = bpy.data.meshes.new(NAME)
    mesh.from_pydata(coords.reshape(-1, 3).tolist(), [], faces)
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    uv = mesh.uv_layers.new(name="Plan")
    uv.data.foreach_set("uv", np.stack([u, v], axis=-1).reshape(-1, 2)[faces].astype("f").ravel())
    color = mesh.color_attributes.new(name="Depth", type="FLOAT_COLOR", domain="POINT")
    rgba = np.column_stack((vertex_colors(depths).reshape(-1, 3), np.ones(depths.size)))
    color.data.foreach_set("color", rgba.astype("f").ravel())
    mesh.color_attributes.active_color = color
    obj = bpy.data.objects.new(NAME, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    obj["asset_id"] = ID
    obj["water_level_m"] = 0.0
    obj["depth_min_m"] = round(float(depths.min()), 4)
    obj["depth_max_m"] = round(float(depths.max()), 4)
    obj["contour_interval_m"] = 1.0
    obj.asset_mark()
    obj.asset_data.description = DESCRIPTION
    for tag in TAGS:
        obj.asset_data.tags.new(tag)
    mat = bpy.data.materials.new("Depth colors and 1 m contours")
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = .84
    tint = nodes.new("ShaderNodeVertexColor")
    tint.layer_name = color.name
    tint.location = (-800, 350)
    lines = nodes.new("ShaderNodeTexImage")
    lines.location = (-800, 110)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "Isobaths.png"
        path.write_bytes(contour_mask(depths))
        lines.image = bpy.data.images.load(str(path))
        lines.image.pack()
        lines.image.filepath_raw = lines.image.packed_files[0].filepath = "//Isobaths.png"
    lines.extension = "EXTEND"
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.location = (-420, 280)
    link(tint.outputs["Color"], mix.inputs[6])
    link(lines.outputs["Color"], mix.inputs[7])
    link(mix.outputs[2], shader.inputs["Base Color"])
    mesh.materials.append(mat)
    bpy.context.view_layer.update()
    return obj


def render():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 18
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x, scene.render.resolution_y = 1080, 840
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(PREVIEW)
    scene.render.use_stamp_filename = False
    scene.world = bpy.data.worlds.new("Sky fill")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (.52, .65, .84, 1)
    bg.inputs["Strength"].default_value = .48
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    bpy.ops.mesh.primitive_plane_add(size=1500, location=(0, 0, -20))
    ground = bpy.data.materials.new("Slate studio")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.052, .082, .12, 1)
    bpy.context.object.data.materials.append(ground)
    def aim(obj):
        obj.rotation_euler = (Vector((0, 0, -5)) - obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.camera_add(location=(111, -310, 330))
    scene.camera = bpy.context.object
    aim(scene.camera)
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 212
    scene.camera.data.clip_end = 1500
    for location, energy, size, color in [
        ((-187, -110, 123), 435000, 94, (1, .93, .78)),
        ((80, 150, 190), 210000, 145, (.70, .90, 1)),
        ((190, -15, 85), 85000, 90, (.84, .95, 1)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=location)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size, lamp.data.color = energy, size, color
        aim(lamp)
    bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.render.use_stamp_filename = False
    bpy.context.preferences.filepaths.save_version = 0
    BLEND.parent.mkdir(exist_ok=True)
    GLB.parent.mkdir(exist_ok=True)
    # To substitute a local depth grid, use np.loadtxt("my_grid.csv", delimiter=",").
    depths = synthetic_depths()
    print("Depth range", depths.min(), depths.max())
    obj = build(depths)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "VERTEX"
                space.shading.type = "MATERIAL"
                space.region_3d.view_distance = 199
                space.region_3d.view_location.z = -5
                space.region_3d.view_rotation = Vector((-111, 310, -330)).to_track_quat("-Z", "Y")
                space.overlay.show_floor = False
                space.overlay.show_axis_x = space.overlay.show_axis_y = False
    bpy.ops.export_scene.gltf(filepath=str(GLB), use_selection=True, export_extras=True,
                              export_vertex_color="ACTIVE", export_yup=True)
    entry = {
        "id": ID, "kind": "mesh", "label": NAME, "description": DESCRIPTION, "tags": TAGS,
        "blender": {"path": f"packs/{ID}/library/{BLEND.name}", "object": NAME},
        "glb": f"packs/{ID}/exports/{GLB.name}",
        "dimensions_m_xyz_blender": [round(d, 4) for d in obj.dimensions],
        "triangles": len(obj.data.loop_triangles), "pivot": "waterline-center",
    }
    (PACK / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)
    render()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    with bpy.context.temp_override(id=bpy.data.objects[NAME]):
        bpy.ops.ed.lib_id_load_custom_preview(filepath=str(PREVIEW))
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND), compress=True)


if __name__ == "__main__":
    main()
