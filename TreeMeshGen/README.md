# TreeMeshGen

`TreeMeshGen` creates procedural tree and forest meshes for synthetic forest experiments. A forest run writes an OBJ mesh, a metadata JSON file, and, when enabled, per-layer biomass density maps. The layer names come from the forest config. In the current two-layer presets, `overstory` is the upper story and `understory` is the lower layer.

The biomass output is ground truth from the generated model. It is not estimated from a LiDAR scan.

## Running

The code can run in the same conda environment used for the TreeLearn pipeline:

```bash
conda activate TreeLearn
python gen_forest.py
```

The default `main()` currently runs `two_layer_l1w_forest_config`. For demo forests and biomass maps, use or copy `dense_two_layer_forest_config` in `presets/forests.py`.

## Main Outputs

A forest config usually produces:

- an OBJ mesh, with one OBJ group per tree
- a metadata JSON file, with tree id, layer id, layer name, height, DBH, and position
- optional layer density maps, one `.npz` file per configured layer

For an OBJ named `forest.obj`, layer density files are named like:

```text
forest_overstory_density.npz
forest_understory_density.npz
```

## Layer Biomass

Layer biomass is calculated while the procedural model is still in node form, before the noisy mesh rings are written to OBJ. Each parent-child edge in the tree is treated as a tapered cylinder segment.

For one segment:

```text
V = pi * L / 3 * (r1^2 + r1*r2 + r2^2)
mass = V * wood_density_kg_per_m3
```

where `L` is the 3D segment length, and `r1` and `r2` are the radii at the two nodes.

The density map distributes this mass onto an XY grid and reports `kg/m^2`. It is layer-based, not height-based. If a tree belongs to `understory`, all of its woody branch and trunk volume is counted as understory. Overstory trunk volume near the ground is still overstory.

Leaves are not included.

## Config

Layer density output is enabled by adding `layer_density` to a forest config:

```python
"layer_density": {
    "cell_size": 1.0,
    "wood_density_kg_per_m3": 590.0,
    "layers": ["overstory", "understory"],
}
```

`cell_size` is in meters. A value of `1.0` gives a 1 m by 1 m grid.

`wood_density_kg_per_m3` is configurable. The current demo value, `590.0`, is a simple theoretical broadleaf/angiosperm wood density. Replace it with a species or site-specific value when one is available.

If `layer_density` is missing, no density maps are written.

## Density Map Contents

Each `.npz` file contains:

- `layer_name`
- `density`
- `x_edges`
- `y_edges`
- `cell_size`
- `wood_density_kg_per_m3`
- `total_volume_m3`
- `mapped_volume_m3`
- `total_mass_kg`
- `mapped_mass_kg`

`density[row, col]` follows the grid defined by `y_edges` and `x_edges`.

`total_*` values include all generated woody geometry in that layer. `mapped_*` values include only the part that falls inside the plot XY extent used by the density map. These are usually close, but branches can grow outside the plot boundary.

## Demo Outputs

The current biomass demo files are under:

```text
TreeMeshGen/demo_outputs/understory_biomass_demo/
```

The demo has three forests with the same overstory and increasing understory density:

- `low_understory`
- `medium_understory`
- `high_understory`

The summary files are:

```text
TreeMeshGen/demo_outputs/understory_biomass_demo/biomass_summary.csv
TreeMeshGen/demo_outputs/understory_biomass_demo/biomass_summary.json
```

Those files include overstory biomass, understory biomass, total biomass, and paths to the per-layer density maps.
