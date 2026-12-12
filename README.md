# Game 3D Models

Original MIT-licensed assets for 3D games, with editable Blender files,
standalone GLBs and Python generators.

| [Shore and vegetation](packs/README.md#coastal-and-freshwater-habitats) | [Ship machinery](packs/README.md#hull-engine-and-deck-machinery) | [Berths](packs/README.md#berth-boarding-and-markers) | [Crew](packs/README.md#crew-and-accessories) |
| --- | --- | --- | --- |
| ![Mangrove](packs/red-mangrove/preview.png) | ![Marine diesel](packs/marine-diesel/preview.png) | ![Mooring bitts](packs/mooring-bitts/preview.png) | ![Deckhand](packs/deckhand-bust/preview.png) |

Browse the [model gallery](packs/README.md) for individual downloads, triangle
counts and mounting points. The [research index in Portuguese](research/README.md)
links each theme to example assets and external projects. For smaller downloads,
choose a themed ZIP from the [releases](https://github.com/gabrielsecco22/game-3d-models/releases).

## Modular industrial kit

![Four industrial components rendered in Blender](preview.png)

| Asset | Meter dimensions in Blender (X × Y × Z) | Download |
| --- | --- | --- |
| Deck Tile | 2 × 2 × 0.184 | [GLB](exports/deck-tile.glb) |
| Wall Panel | 2 × 0.276 × 2.5 | [GLB](exports/wall-panel.glb) |
| Door Frame | 2 × 0.324 × 2.5 | [GLB](exports/door-frame.glb) |
| Cargo Crate | 0.961 × 0.961 × 0.9 | [GLB](exports/cargo-crate.glb) |

## Use in Blender or a game engine

- **Blender 4.5 LTS.** Add the extracted folder under **Preferences → File Paths →
  Asset Libraries**. Each themed pack has its own `library/` folder. The four
  industrial models share [industrial-kit.blend](library/industrial-kit.blend).
- **Game engines.** Import the GLB for the model you need. Keep vertex colors
  and embedded textures enabled. The sea fan requires `KHR_texture_transform`.
  Dimensions use meters, with Z up in Blender and Y up in glTF.
- **Placement.** Use the pivot in the catalog for each mesh. For example, put
  the buoy origin at water level and the ferry fender origin against the wall.
  The wall and door share a 2 m module width. The nominal door opening is
  1.28 m wide and 2.12 m high.
- **Runtime.** The exports are static meshes. Add character rigs, animations,
  collision shapes and levels of detail in the target project. For distant
  vegetation, budget for the modeled spines on the 56,998-triangle mandacaru.

## Use from an agent or tool

Read [catalog.json](catalog.json) at the repository root. Each entry has a
stable asset ID, the relative GLB path, the Blender object name, tags,
dimensions in Blender's XYZ order, triangle count, and pivot convention.
For a released build, pin the Git tag or commit used to resolve file paths.
The scripts are for regenerating the library. Import workflows can use the
published files directly.

## Rebuild

With Blender 4.5 LTS on your PATH, rebuild an individual pack from the
repository root. The first command regenerates the model, metadata and preview
in that folder. The second rebuilds the industrial kit and indexes all packs.

```sh
blender --background --factory-startup --python-exit-code 1 --python packs/mooring-bitts/tools/build.py
blender --background --factory-startup --python-exit-code 1 --python tools/build.py
```

For a different adult mannequin, use the generator's height and build controls.
The accepted ranges are 1.50–2.05 m and 0.86–1.18 respectively.

```sh
blender -b --factory-startup --python-exit-code 1 --python packs/crew-mannequin/tools/build.py -- --height 1.87 --build 1.08
```

See [Game PBR Materials](https://github.com/gabrielsecco22/game-pbr-materials)
for tileable surface textures and Blender materials.

The models, scripts and previews in this repository are licensed under [MIT](LICENSE).
