# Game 3D Models

An MIT-licensed modular industrial kit for 3D games. Each model has an editable
Blender asset and a standalone GLB for import into game engines.

![Four industrial components rendered in Blender](preview.png)

| Asset | Meter dimensions in Blender (X × Y × Z) | Download |
| --- | --- | --- |
| Deck Tile | 2 × 2 × 0.184 | [GLB](exports/deck-tile.glb) |
| Wall Panel | 2 × 0.276 × 2.5 | [GLB](exports/wall-panel.glb) |
| Door Frame | 2 × 0.324 × 2.5 | [GLB](exports/door-frame.glb) |
| Cargo Crate | 0.961 × 0.961 × 0.9 | [GLB](exports/cargo-crate.glb) |

## Use in Blender or a game engine

- **Blender 4.5 LTS.** Open [industrial-kit.blend](library/industrial-kit.blend)
  to inspect the models. To reuse them, add this repository's `library/` folder
  under **Preferences → File Paths → Asset Libraries**, then drag an object
  from the Asset Browser into your scene.
- **Game engines.** Download and import the individual GLB files. Models have
  UVs, simple material assignments and base-center pivots. The library uses
  meters, Blender Z-up and glTF Y-up. The wall and door share a 2 m module
  width. The nominal door opening is 1.28 m wide and 2.12 m high.
- **Physics and performance.** Build collision shapes for your engine,
  especially for the door opening. The initial kit ships one mesh per asset
  with a single UV set and no separate LOD or collision meshes.

## Use from an agent or tool

Read [catalog.json](catalog.json) at the repository root. Each entry has a
stable asset ID, the relative GLB path, the Blender object name, tags,
dimensions in Blender's XYZ order, triangle count, and pivot convention.
For a released build, pin the Git tag or commit used to resolve file paths.
The scripts are for regenerating the library. Import workflows can use the
published files directly.

## Rebuild

From the repository root with Blender 4.5 LTS on your PATH:

```sh
blender --background --factory-startup --python-exit-code 1 --python tools/build.py
```

See [Game PBR Materials](https://github.com/gabrielsecco22/game-pbr-materials)
for tileable surface textures and Blender materials.

The models, scripts and preview in this repository are licensed under [MIT](LICENSE).
