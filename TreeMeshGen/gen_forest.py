import json
import math
import os
import random

import numpy as np

from tools.common import process_config, vec3
from tools.gen_mesh import Mesh, generate_tree_mesh, export_meshes_to_obj
from tools.gen_nodes import TreeNode, gen_tree
from tools.understory_density import LayerDensityGrid


def _draw_circle_at_node(ax, node: TreeNode, circle_points: int = 32):
    """Draw a circular cross‑section of the node."""
    d = node.direction
    if d.length() < 1e-6:
        d = vec3(0, 0, 1)
    d = d.normalized()

    up = vec3(0, 0, 1)
    if abs(d.dot(up)) > 0.99:
        up = vec3(1, 0, 0)
    e1 = d.cross(up)
    if e1.length() < 1e-6:
        up = vec3(0, 1, 0)
        e1 = d.cross(up)
    e1 = e1.normalized()
    e2 = d.cross(e1).normalized()

    theta = np.linspace(0, 2 * math.pi, circle_points)
    X, Y, Z = [], [], []
    r = node.radius
    c = node.position
    for t in theta:
        pos = c + e1 * (r * math.cos(t)) + e2 * (r * math.sin(t))
        X.append(pos.x)
        Y.append(pos.y)
        Z.append(pos.z)
    X.append(X[0])
    Y.append(Y[0])
    Z.append(Z[0])
    ax.plot(X, Y, Z, color="r", linewidth=0.8)


def visualize_tree(node: TreeNode, ax, parent_pos=None):
    """Recursively visualize the tree."""
    if node.is_main:
        ax.scatter(node.position.x, node.position.y, node.position.z, c="g", s=10)
    else:
        ax.scatter(node.position.x, node.position.y, node.position.z, c="b", s=10)
    if parent_pos is not None:
        ax.plot([parent_pos.x, node.position.x], [parent_pos.y, node.position.y], [parent_pos.z, node.position.z], "k-", linewidth=0.5)
    _draw_circle_at_node(ax, node)
    for child in node.children:
        visualize_tree(child, ax, node.position)


def _offset_tree_positions(node: TreeNode, offset: vec3):
    """Offset all positions of the tree by a vector."""
    node.position = node.position + offset
    for child in node.children:
        _offset_tree_positions(child, offset)


def _accumulate_limits(node: TreeNode, limits_dict):
    """Store node positions in limits dict."""
    limits_dict["x"].append(node.position.x)
    limits_dict["y"].append(node.position.y)
    limits_dict["z"].append(node.position.z)
    for child in node.children:
        _accumulate_limits(child, limits_dict)


def _required(config, key, owner):
    if key not in config or config[key] is None:
        raise ValueError(f"Missing {key} in {owner}.")
    return config[key]


def _safe_group_part(value):
    text = str(value).strip().lower()
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_") or "layer"


def _legacy_layer_config(forest_config):
    layer = {
        "name": forest_config.get("name", "forest"),
        "layer_id": forest_config.get("layer_id", 1),
        "group_name_style": "legacy",
        "tree_config": forest_config.get("tree_config", {}),
        "tree_count": forest_config.get("tree_count"),
        "minimal_distance": forest_config.get("minimal_distance", 0.0),
        "placement": forest_config.get("placement", {}),
    }
    for key in ("average_height", "variance_height", "height", "max_tries", "radial_segments"):
        if key in forest_config:
            layer[key] = forest_config[key]
    return layer


def _normalize_layer(raw_layer, layer_index):
    name = str(raw_layer.get("name", f"layer_{layer_index + 1:02d}"))
    layer = dict(raw_layer)
    layer["name"] = name
    layer["layer_id"] = int(layer.get("layer_id", layer_index + 1))
    layer["group_name_style"] = layer.get("group_name_style", "layered")
    layer["tree_config"] = dict(_required(layer, "tree_config", name))
    layer["tree_count"] = int(_required(layer, "tree_count", name))
    layer["minimal_distance"] = float(layer.get("minimal_distance", 0.0))

    placement = dict(layer.get("placement", {}))
    placement.setdefault("avoid_trunks_in_layers", [name])
    layer["placement"] = placement

    return layer


def _normalize_forest_config(forest_config):
    width = float(_required(forest_config, "width", "forest_config"))
    length = float(_required(forest_config, "length", "forest_config"))
    raw_layers = forest_config.get("layers")
    if raw_layers is None:
        raw_layers = [_legacy_layer_config(forest_config)]
    layer_density = forest_config.get("layer_density")
    if layer_density is not None:
        layer_density = dict(layer_density)
    elif forest_config.get("understory_density") is not None:
        layer_density = dict(forest_config["understory_density"])
        layer_density.setdefault("layers", ["understory"])

    return {
        "width": width,
        "length": length,
        "random_seed": forest_config.get("random_seed"),
        "output_obj": forest_config.get("output_obj", "test_forest.obj"),
        "output_metadata": forest_config.get("output_metadata"),
        "layer_density": layer_density,
        "tree_id_policy": forest_config.get("tree_id_policy", "global_by_export_order"),
        "cross_layer_minimal_distance": float(forest_config.get("cross_layer_minimal_distance", 0.0)),
        "layers": [_normalize_layer(layer, idx) for idx, layer in enumerate(raw_layers)],
    }


def _xy_distance(a: vec3, b: vec3):
    return math.hypot(a.x - b.x, a.y - b.y)


def _trunk_min_distance(candidate_layer, target_layer_name, cross_layer_minimal_distance):
    if target_layer_name == candidate_layer["name"]:
        return candidate_layer["minimal_distance"]
    return float(candidate_layer.get("cross_layer_minimal_distance", cross_layer_minimal_distance))


def _can_place_trunk(candidate, candidate_layer, anchors_by_layer, cross_layer_minimal_distance):
    for target_layer_name in candidate_layer["placement"].get("avoid_trunks_in_layers", []):
        min_distance = _trunk_min_distance(candidate_layer, target_layer_name, cross_layer_minimal_distance)
        anchors = anchors_by_layer.get(target_layer_name, [])
        if any(_xy_distance(candidate, anchor) < min_distance for anchor in anchors):
            return False
    return True


def _place_layer_trees(layer, width, length, anchors_by_layer, cross_layer_minimal_distance):
    positions = []
    attempts = 0
    max_tries = int(layer.get("max_tries", max(layer["tree_count"] * 50, 1000)))

    while len(positions) < layer["tree_count"] and attempts < max_tries:
        attempts += 1
        candidate = vec3(random.uniform(0, width), random.uniform(0, length), 0)
        if _can_place_trunk(candidate, layer, anchors_by_layer, cross_layer_minimal_distance):
            positions.append(candidate)
            anchors_by_layer.setdefault(layer["name"], []).append(candidate)

    return positions, attempts


def _sample_tree_height(layer):
    if "average_height" in layer:
        return max(0.5, random.gauss(layer["average_height"], layer.get("variance_height", 1.0)))
    return float(layer.get("height", layer["tree_config"].get("Height", 10.0)))


def _tree_config_for_height(layer, height):
    tree_config = dict(layer["tree_config"])
    tree_config["Height"] = height
    return process_config(tree_config)


def _build_tree(tree_config, height):
    starting_radius = tree_config.get("DBH", 0.5) / 2
    tree = gen_tree(
        starting_radius=starting_radius,
        starting_direction=vec3(0, 0, 1),
        total_length=height,
        maximum_levels=tree_config.get("maximum_levels", 4),
        branching_angle_limit=tree_config.get("Branching_Angle_Range:", (15, 45)),
        step_size=tree_config.get("Step_Size", 1),
        base_branching_probability=tree_config.get("Branching_Probability", 0.4),
        curvature_range=tree_config.get("Curvature_Range", (0.0, 0.25)),
        up_straightness=tree_config.get("Up_Straightness", 0.6),
        radius_coefficient=tree_config.get("Radius_Coefficient", 0.5),
        length_coefficient=tree_config.get("Length_Coefficient", 0.33),
        sympodial_chance=tree_config.get("Sympodial_Chance", 0.3),
        max_tree_height=height,
        side_branch_decay=tree_config.get("Side_Branch_Decay", 1.2),
    )
    return tree, starting_radius


def _group_name(layer, local_index):
    if layer.get("group_name_style") == "legacy":
        return f"tree_{local_index:04d}"
    layer_id = layer["layer_id"]
    layer_name = _safe_group_part(layer["name"])
    return f"layer_{layer_id:02d}_{layer_name}_tree_{local_index:04d}"


def _tree_metadata(tree_id, layer, local_index, group_name, position, height, dbh):
    return {
        "tree_id": tree_id,
        "layer_id": layer["layer_id"],
        "layer_name": layer["name"],
        "layer_tree_index": local_index,
        "group_name": group_name,
        "height": height,
        "dbh": dbh,
        "position": {"x": position.x, "y": position.y, "z": position.z},
    }


def _write_metadata(path, normalized_config, tree_records):
    metadata = {
        "width": normalized_config["width"],
        "length": normalized_config["length"],
        "random_seed": normalized_config["random_seed"],
        "tree_id_policy": normalized_config["tree_id_policy"],
        "output_obj": normalized_config["output_obj"],
        "trees": tree_records,
    }
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def _layer_density_output_path(output_obj, layer_name):
    root, _ = os.path.splitext(output_obj)
    return f"{root}_{_safe_group_part(layer_name)}_density.npz"


def run_forest_simulation(forest_config):
    """Generate a forest of trees based on the given config."""
    normalized_config = _normalize_forest_config(forest_config)
    seed = normalized_config["random_seed"]
    if seed is not None:
        random.seed(seed)

    print("generating forest with config:")
    print(forest_config)
    print("---starting generation---")

    anchors_by_layer = {}
    limits = {"x": [], "y": [], "z": []}
    tree_meshes: list[tuple[str, Mesh]] = []
    tree_records = []
    density_config = normalized_config["layer_density"]
    layer_density_grids = {}
    if density_config is not None:
        density_layers = density_config.get("layers", ["understory"])
        for layer_name in density_layers:
            layer_density_grids[layer_name] = LayerDensityGrid(
                normalized_config["width"],
                normalized_config["length"],
                density_config.get("cell_size", 1.0),
                density_config.get("wood_density_kg_per_m3", density_config.get("wood_density", 1.0)),
            )

    for layer in normalized_config["layers"]:
        positions, attempts = _place_layer_trees(
            layer,
            normalized_config["width"],
            normalized_config["length"],
            anchors_by_layer,
            normalized_config["cross_layer_minimal_distance"],
        )
        print(f"Layer '{layer['name']}': placed {len(positions)}/{layer['tree_count']} trees in {attempts} attempts.")

        for local_index, position in enumerate(positions):
            height = _sample_tree_height(layer)
            tree_config = _tree_config_for_height(layer, height)
            tree, starting_radius = _build_tree(tree_config, height)
            _offset_tree_positions(tree, position)
            _accumulate_limits(tree, limits)
            if layer["name"] in layer_density_grids:
                layer_density_grids[layer["name"]].add_tree(tree)

            radial_segments = int(layer.get("radial_segments", 16))
            tree_mesh = generate_tree_mesh(tree, radial_segments=radial_segments)
            tree_id = len(tree_meshes)
            group_name = _group_name(layer, local_index)
            tree_meshes.append((group_name, tree_mesh))
            tree_records.append(_tree_metadata(tree_id, layer, local_index, group_name, position, height, starting_radius * 2))

            if (tree_id + 1) % 5 == 0:
                print("generated ", tree_id + 1, "trees")

    if not tree_meshes:
        print("No trees generated, abort.")
        return None

    print("generated total of ", len(tree_meshes), " trees")

    if limits["x"]:
        x_min, x_max = min(limits["x"]), max(limits["x"])
        y_min, y_max = min(limits["y"]), max(limits["y"])
        z_min, z_max = min(limits["z"]), max(limits["z"])
        max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
        print(f"Bounding box: x({x_min}, {x_max}), y({y_min}, {y_max}), z({z_min}, {z_max})")
        print(f"Bounding range: {max_range}")

    total_vertices = sum(len(m.vertices) for _, m in tree_meshes)
    total_faces = sum(len(m.faces) for _, m in tree_meshes)
    print(f"Forest mesh has {total_vertices} vertices and {total_faces} faces.")

    print("---exporting obj file---")
    export_meshes_to_obj(normalized_config["output_obj"], tree_meshes)
    print(f"Forest mesh exported to '{normalized_config['output_obj']}'.")

    for layer_name, density_grid in layer_density_grids.items():
        density_output = _layer_density_output_path(normalized_config["output_obj"], layer_name)
        density_grid.save_npz(density_output, layer_name)
        print(f"Layer density map for '{layer_name}' exported to '{density_output}'.")

    if normalized_config["output_metadata"]:
        metadata = _write_metadata(normalized_config["output_metadata"], normalized_config, tree_records)
        print(f"Forest metadata exported to '{normalized_config['output_metadata']}'.")
        return metadata

    return {"trees": tree_records}


def main():
    from presets.forests import two_layer_l1w_forest_config
    run_forest_simulation(two_layer_l1w_forest_config)


if __name__ == "__main__":
    main()
