## Fall 2026 additions: Christian Moczarny (iSENS Lab, UIUC)

**Start here: [CornField/README_christian.md](CornField/README_christian.md)**

- `CornField/lidar_tools.py`: command-line tool for drone LiDAR scans of crops and forests (ground fraction, understory index, maps, side views, report, and Benhao's crop pipeline with my bug fixes)
- `CornField/tree_biomass.py`: trunk finder ("stack of circles"), trunk diameters and biomass estimates
- `CornField/fake_tests.py` and `CornField/tests/`: synthetic benchmark and regression tests
- `CornField/christian_fall2026/`: figures, result tables and the run log

---


# ForestNet

From Benhao's work on forest sensing project at iSENS UIUC.

This codebase works on extracting canopy and forest structures from their point clouds. It contains several modules built for different experiments over time.

The big picture is to use sparse aerial sensing data (UAV Lidar) to estimate canopy parameters that are useful for downstream environmental sensing. 

Part of the work focused on crop fields of corn and soybean. The main work is:
1. Estimating density + canopy height + leaf area index from cropfield point cloud using procedural methods.

Another part of the work focus on forests. Which includes:
1. Synthesizing forest point cloud for model training or validation. The is meant to give pre-labeled data where we know the scene structure. 
2. TreeLearn, from a paper by J. Henrich (https://arxiv.org/html/2309.08471v2) to segment trees from a forest point cloud. Part of Benhao's work was experiments on re-training TreeLearn for better segmentation performance on point cloud where trunk points are occluded in the scan. 
3. Experiments on Biomass estimation from forest point cloud.

## Modules

### TreeMeshGen

`TreeMeshGen` generates procedural tree and forest meshes. It defines tree presets, forest presets, and parameters to support multi-layer canopy generation. The output is an OBJ mesh plus a metadata JSON file. It can also export layer-based woody biomass density maps from the generated branch geometry, which gives a synthetic ground truth for overstory and understory biomass. This is the main synthetic data source for experiments where we need pre-labeled forest geometry. For module specific notes, read [TreeMeshGen/README.md](TreeMeshGen/README.md).

### LidarSimulator

`LidarSimulator` turns a forest mesh into a synthetic LiDAR point cloud. It loads an OBJ file, raycasts from an airborne scanner pattern and maps tree mesh groups into `treeID` labels, and writes LAS file. It also support adding a flat ground plane so that ground points use `treeID = 0` and tree points use positive labels. [LidarSimulator/sample_command.txt](LidarSimulator/sample_command.txt) shows the basic command. Note: the `treeID` are defined this way to match the structure of dataset from the TreeLearn project, since this was primarily developed to generate synthesized data to re-train TreeLearn.

### TreeLearn

`TreeLearn` is the deep learning tree instance segmentation module. It is based on the public github project (see https://github.com/ecker-lab/treelearn) , with local changes and configs for this repository to allow training on local machines. For the original project instructions, read [TreeLearn/README.md](TreeLearn/README.md). For the local pipeline configs see `TreeLearn/configs/pipeline`.

### Biomass

`Biomass` is an procedural pipeline to estimate Biomass from forest point cloud. It reads a point cloud, estimates the ground surface, builds a 3D voxel density grid, applies occlusion correction, and outputs density profiles and figures for reconstructing biomass value. The important caveat is that this currently produces a relative biomass density by a relationship with point cloud density, not an absolute kg value. For details and commands see [Biomass/Readme.md](Biomass/Readme.md). There are several theories applied in the module (for example, Beer-Lambert law) and feel free to use AI to help understanding the code.

Note: the work on Biomass/ was still under experiments and I would expect a new method for this work. The biomass values produced inside `TreeMeshGen` are different: they are calculated directly from the synthetic tree geometry and are useful as a ground truth value.

### CornField

`CornField` contains the crop canopy work for corn and soybean fields. It splits point clouds into tiles and crop rows, then estimates plant density and height. It also includes a leaf density estimator for LAD and LAI style outputs. This module is separate from the forest related pipelines. For details, read [CornField/readme.md](CornField/readme.md), [CornField/METHODOLOGY.md](CornField/METHODOLOGY.md), and [CornField/LEAF_DENSITY_METHODOLOGY.md](CornField/LEAF_DENSITY_METHODOLOGY.md).

This work in this module was part of paper accepted to SenSys.

### MeshFromPoints

`MeshFromPoints` works in the opposite direction from `TreeMeshGen`. It takes a labeled point cloud with `treeID`, fits simplified tree geometry with trunks as cylinders and crown as ellipsoids, and exports OBJ mesh. This module was close to obsolete. Feel free to use AI to understand the code and modify.

### ShortScripts

`ShortScripts` contains small helper scripts that do not belong to a larger package. For example `simulate_occlusion.py`, which randomly thins an existing LAS point cloud using a Beer Lambert model. For usage notes, read [ShortScripts/README.md](ShortScripts/README.md).

## Module Relationship

The main forest workflow is `TreeMeshGen` to `LidarSimulator` to `TreeLearn` or `Biomass`. `TreeMeshGen` creates a synthetic forest mesh with known tree and layer metadata. `LidarSimulator` scans that mesh and writes a labeled point cloud. `TreeLearn` can then test whether individual trees, especially understory trees, can be recovered from the sparse scan. The segmentation result would be helpful for downstream tasks including biomass estimation or allometry-based estimations. 

`MeshFromPoints` can be used after segmentation, either from TreeLearn output or from any point cloud that already has `treeID` labels. It turns segmented points back into simplified geometry (capsule + ellipsoid to represent a tree). 

`CornField` is independent from this forest pipelines, but it shares the broader goal of canopy parameter extraction from sparse point clouds. 

`ShortScripts` are independent helpers.

## Environments

The root `environment.yml` and `environment_windows.yml` are closest to the TreeLearn dependencies. `CornField` has its own `environment_windows.yml`. `Biomass` has a separate/ `requirements.txt`. 

The note is that it's possible to run everything under a single python env, but I experienced dependency issues before.
