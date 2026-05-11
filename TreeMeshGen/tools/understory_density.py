import math

import numpy as np


class LayerDensityGrid:
    def __init__(self, width, length, cell_size, wood_density_kg_per_m3=1.0):
        if cell_size <= 0:
            raise ValueError("cell_size must be positive.")

        self.width = float(width)
        self.length = float(length)
        self.cell_size = float(cell_size)
        self.wood_density_kg_per_m3 = float(wood_density_kg_per_m3)

        self.cols = max(1, math.ceil(self.width / self.cell_size))
        self.rows = max(1, math.ceil(self.length / self.cell_size))
        self.volume_grid = np.zeros((self.rows, self.cols), dtype=float)

        self.total_volume = 0.0
        self.mapped_volume = 0.0
        self.sample_step = self.cell_size / 2.0

    @property
    def x_edges(self):
        edges = np.arange(self.cols + 1, dtype=float) * self.cell_size
        edges[-1] = self.width
        return edges

    @property
    def y_edges(self):
        edges = np.arange(self.rows + 1, dtype=float) * self.cell_size
        edges[-1] = self.length
        return edges

    def density(self):
        cell_widths = np.diff(self.x_edges)
        cell_lengths = np.diff(self.y_edges)
        cell_areas = cell_lengths[:, None] * cell_widths[None, :]
        return self.volume_grid * self.wood_density_kg_per_m3 / cell_areas

    def add_tree(self, root_node):
        self._add_node(root_node)

    def save_npz(self, path, layer_name):
        np.savez(
            path,
            layer_name=layer_name,
            density=self.density(),
            x_edges=self.x_edges,
            y_edges=self.y_edges,
            cell_size=self.cell_size,
            wood_density_kg_per_m3=self.wood_density_kg_per_m3,
            total_volume_m3=self.total_volume,
            mapped_volume_m3=self.mapped_volume,
            total_mass_kg=self.total_volume * self.wood_density_kg_per_m3,
            mapped_mass_kg=self.mapped_volume * self.wood_density_kg_per_m3,
        )

    def _add_node(self, node):
        for child in node.children:
            self._add_segment(node, child)
            self._add_node(child)

    def _add_segment(self, parent, child):
        dx = child.position.x - parent.position.x
        dy = child.position.y - parent.position.y
        dz = child.position.z - parent.position.z
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length <= 0.0:
            return

        volume = math.pi * length * (
            parent.radius * parent.radius
            + parent.radius * child.radius
            + child.radius * child.radius
        ) / 3.0
        self.total_volume += volume

        sample_count = max(1, math.ceil(length / self.sample_step))
        sample_volume = volume / sample_count
        for i in range(sample_count):
            t = (i + 0.5) / sample_count
            x = parent.position.x + dx * t
            y = parent.position.y + dy * t
            if not (0.0 <= x < self.width and 0.0 <= y < self.length):
                continue
            col = int(x / self.cell_size)
            row = int(y / self.cell_size)
            self.volume_grid[row, col] += sample_volume
            self.mapped_volume += sample_volume


UnderstoryDensityGrid = LayerDensityGrid
