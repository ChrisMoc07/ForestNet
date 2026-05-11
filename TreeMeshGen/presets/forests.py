from presets.trees import broadleaf_config, oak_config, pine_config

broadleaf_forest_config = {
    "tree_config": broadleaf_config,
    "width": 50, #in meters, range on x axis
    "length": 50, #in meters, range on y axis
    "average_height": 8,
    "variance_height": 1, #height randomized based on normal distribution"
    "tree_count": 50,
    "minimal_distance": 5, # minimal distance between distinct trees.
}

# Mimicking the forest from L1W point cloud of TreeLearn paper
L1W_forest_config = { 
    "tree_config": broadleaf_config,
    "width": 112, #in meters, range on x axis
    "length": 103, #in meters, range on y axis
    "average_height": 27,
    "variance_height": 6.5, #height randomized based on normal distribution"
    "tree_count": 156,
    "minimal_distance": 4.5, # minimal distance between distinct trees.
}

test_forest_config = { 
    "tree_config": broadleaf_config,
    "width": 100, 
    "length": 100,
    "average_height": 30,
    "variance_height": 6.5,
    "tree_count": 150,
    "minimal_distance": 4.5,
}

understory_small_tree_config = {
    **broadleaf_config,
    "DBH": 0.06,
    "maximum_levels": 3,
    "Branching_Angle_Range:": (25, 65),
    "Step_Size": 0.5,
    "Branching_Probability": 0.35,
    "Up_Straightness": 0.25,
    "Side_Branch_Decay": 1.5,
}

understory_dense_small_tree_config = {
    **understory_small_tree_config,
    "DBH": 0.06,
    "maximum_levels": 4,
    "Branching_Angle_Range:": (30, 75),
    "Step_Size": 0.25,
    "Branching_Probability": 0.55,
    "Up_Straightness": 0.2,
    "Side_Branch_Decay": 1.2,
}

two_layer_l1w_forest_config = {
    "width": 112,
    "length": 103,
    "random_seed": 20260427,
    "output_obj": "test_forest_two_layer.obj",
    "output_metadata": "test_forest_two_layer_meta.json",
    "cross_layer_minimal_distance": 1.0,
    "tree_id_policy": "global_by_export_order",
    "layers": [
        {
            "name": "overstory",
            "layer_id": 1,
            "tree_config": broadleaf_config,
            "tree_count": 156,
            "average_height": 27.0,
            "variance_height": 6.5,
            "minimal_distance": 4.5,
            "placement": {
                "avoid_trunks_in_layers": ["overstory"],
            },
        },
        {
            "name": "understory",
            "layer_id": 2,
            "tree_config": understory_small_tree_config,
            "tree_count": 400,
            "average_height": 3.0,
            "variance_height": 0.8,
            "minimal_distance": 1.0,
            "placement": {
                "avoid_trunks_in_layers": ["overstory", "understory"],
            },
        },
    ],
}

basic_two_layer_forest_config = {
    "width": 30,
    "length": 30,
    "random_seed": 20260427,
    "output_obj": "basic_two_layer_forest.obj",
    "output_metadata": "basic_two_layer_forest_meta.json",
    "cross_layer_minimal_distance": 1.2,
    "tree_id_policy": "global_by_export_order",
    "layers": [
        {
            "name": "overstory",
            "layer_id": 1,
            "tree_config": broadleaf_config,
            "tree_count": 12,
            "average_height": 14.0,
            "variance_height": 2.0,
            "minimal_distance": 5.0,
            "placement": {
                "avoid_trunks_in_layers": ["overstory"],
            },
        },
        {
            "name": "understory",
            "layer_id": 2,
            "tree_config": understory_small_tree_config,
            "tree_count": 45,
            "average_height": 2.6,
            "variance_height": 0.45,
            "minimal_distance": 1.4,
            "placement": {
                "avoid_trunks_in_layers": ["overstory", "understory"],
            },
        },
    ],
}

dense_two_layer_forest_config = {
    "width": 30,
    "length": 30,
    "random_seed": 20260427,
    "output_obj": "realistic_two_layer_forest.obj",
    "output_metadata": "realistic_two_layer_forest_meta.json",
    "layer_density": {
        "cell_size": 1.0,
        "wood_density_kg_per_m3": 590.0,
        "layers": ["overstory", "understory"],
    },
    "cross_layer_minimal_distance": 0.8,
    "tree_id_policy": "global_by_export_order",
    "layers": [
        {
            "name": "overstory",
            "layer_id": 1,
            "tree_config": broadleaf_config,
            "tree_count": 18,
            "average_height": 14.0,
            "variance_height": 2.0,
            "minimal_distance": 4.2,
            "radial_segments": 12,
            "placement": {
                "avoid_trunks_in_layers": ["overstory"],
            },
        },
        {
            "name": "understory",
            "layer_id": 2,
            "tree_config": understory_dense_small_tree_config,
            "tree_count": 36,
            "average_height": 2.8,
            "variance_height": 0.45,
            "minimal_distance": 1.1,
            "max_tries": 10000,
            "radial_segments": 8,
            "placement": {
                "avoid_trunks_in_layers": ["overstory", "understory"],
            },
        },
    ],
}
