"""Build the industrial kit and index all available model packs."""
import json
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "library" / "industrial-kit.blend"


def material(name, color, metallic, roughness):
    result = bpy.data.materials.new(name)
    result.diffuse_color = (*color, 1)
    result.use_nodes = True
    shader = result.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    return result


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def box(name, center, size, surface, bevel=0.018):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(surface)
    edge = obj.modifiers.new("Edge bevel", "BEVEL")
    edge.width = bevel
    edge.segments = 2
    edge.harden_normals = True
    bpy.ops.object.modifier_apply(modifier=edge.name)
    return obj


def make_asset(asset_id, label, parts, description, tags):
    select(parts)
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = label
    obj.data.name = label
    bpy.context.scene.cursor.location = (0, 0, 0)
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.025)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.asset_mark()
    obj.asset_data.description = description
    for tag in tags:
        obj.asset_data.tags.new(tag)
    obj["asset_id"] = asset_id

    export = ROOT / "exports" / f"{asset_id}.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(export), use_selection=True, export_extras=True, export_yup=True
    )
    obj.data.calc_loop_triangles()
    return obj, {
        "id": asset_id,
        "kind": "mesh",
        "label": label,
        "description": description,
        "tags": tags,
        "blender": {"path": LIBRARY.relative_to(ROOT).as_posix(), "object": label},
        "glb": export.relative_to(ROOT).as_posix(),
        "dimensions_m_xyz_blender": [round(axis, 4) for axis in obj.dimensions],
        "triangles": len(obj.data.loop_triangles),
        "pivot": "base-center",
    }


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    LIBRARY.parent.mkdir(exist_ok=True)
    (ROOT / "exports").mkdir(exist_ok=True)

    steel = material("Blue steel", (0.075, 0.18, 0.24), 0.65, 0.42)
    dark = material("Charcoal trim", (0.045, 0.06, 0.07), 0.52, 0.52)
    amber = material("Safety yellow", (0.88, 0.44, 0.055), 0.2, 0.38)
    inset = material("Pale steel", (0.27, 0.39, 0.42), 0.55, 0.47)

    assets = []
    floor = [box("Deck", (0, 0, .08), (2, 2, .16), dark)]
    for x in (-.48, .48):
        for y in (-.48, .48):
            floor.append(box("Tread plate", (x, y, .172), (.93, .93, .024), steel, .009))
    assets.append(make_asset("deck-tile", "Deck Tile", floor,
                             "A 2 × 2 m floor module with four raised plates.",
                             ["industrial", "modular", "floor"]))

    wall = [box("Wall core", (0, 0, 1.25), (2, .20, 2.5), dark)]
    for y in (-.117, .117):
        for x in (-.49, .49):
            wall.append(box("Inset panel", (x, y, 1.27), (.90, .034, 2.03), steel, .014))
        wall.append(box("Trim", (0, y, .17), (1.91, .042, .13), inset, .014))
    assets.append(make_asset("wall-panel", "Wall Panel", wall,
                             "A 2 m wide and 2.5 m tall wall module finished on both sides.",
                             ["industrial", "modular", "wall"]))

    doorway = [box("Lintel", (0, 0, 2.31), (2, .26, .38), steel)]
    for x in (-.82, .82):
        doorway.append(box("Jamb", (x, 0, 1.06), (.36, .26, 2.12), dark))
    for y in (-.146, .146):
        doorway.append(box("Threshold marker", (0, y, 2.24), (1.28, .032, .095), amber, .012))
    doorway_asset = make_asset("door-frame", "Door Frame", doorway,
                               "A walk-through module with a nominal 1.28 × 2.12 m opening.",
                               ["industrial", "modular", "doorway"])
    doorway_asset[1]["clearance_m_width_height"] = [1.28, 2.12]
    assets.append(doorway_asset)

    crate = [box("Cargo shell", (0, 0, .44), (.86, .86, .82), steel)]
    for x in (-.423, .423):
        for y in (-.423, .423):
            crate.append(box("Corner guard", (x, y, .425), (.115, .115, .85), dark))
    for y in (-.447, .447):
        crate.append(box("Label", (0, y, .58), (.36, .032, .16), amber, .012))
    crate.append(box("Lid", (0, 0, .865), (.91, .91, .07), inset))
    assets.append(make_asset("cargo-crate", "Cargo Crate", crate,
                             "A compact industrial prop with reinforced corners.",
                             ["industrial", "prop", "crates"]))

    for index, (obj, _) in enumerate(assets):
        obj.location.x = (index - 1.5) * 2.7
    select([assets[0][0]])
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "MATERIAL"
                space.region_3d.view_distance = 13
                space.region_3d.view_location.z = 0.8

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(LIBRARY))
    entries = [entry for _, entry in assets]
    asset_ids = {entry["id"] for entry in entries}
    for metadata in sorted((ROOT / "packs").glob("*/entry.json")):
        entry = json.loads(metadata.read_text(encoding="utf-8"))
        if entry["id"] in asset_ids or entry["id"] != metadata.parent.name:
            raise ValueError(f"Conflicting model ID in {metadata}")
        asset_ids.add(entry["id"])
        entry["preview"] = (metadata.parent / "preview.png").relative_to(ROOT).as_posix()
        for path in (entry["blender"]["path"], entry["glb"], entry["preview"]):
            if not (ROOT / path).is_file():
                raise FileNotFoundError(f"Missing {path} from {metadata}")
        entries.append(entry)

    manifest = {
        "schema_version": 1,
        "library": "game-3d-models",
        "license": "MIT",
        "authoring": {"application": "Blender", "version": "4.5 LTS"},
        "units": "meters",
        "axes": {"blender_up": "+Z", "gltf_up": "+Y"},
        "assets": entries,
    }
    (ROOT / "catalog.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
