"""Extend a supported shell's vertical mode without stretching taut triangles."""

from collections import OrderedDict

import numpy as np
import torch


class SupportModeExtension:
    def __init__(self, scene):
        self.faces = scene.triangles.cpu().numpy()
        self.pins = scene.fixed_particle_ids.cpu().numpy()
        self.count = scene.metadata['particle_count']
        material = scene.rest_x[:self.count].cpu().numpy()
        edges = np.stack((self.faces, np.roll(self.faces, 1, axis=-1)), axis=-1).reshape(-1, 2)
        self.edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.weight = 1. / np.linalg.norm(material[self.edges[:, 1]] - material[self.edges[:, 0]], axis=-1)
        self.solutions = OrderedDict()

    def mode(self, support, taut, template):
        supported = tuple(support.tolist())
        measured = tuple(torch.where(taut)[0].tolist())
        key = supported, measured
        if key in self.solutions:
            self.solutions.move_to_end(key)
            return self.solutions[key]
        parent = np.arange(self.count)

        def root(index):
            while index != parent[index]:
                index = parent[index]
            return index

        for a, b, c in self.faces[list(measured)]:
            owner = root(a)
            parent[root(b)] = owner
            parent[root(c)] = owner
        _, group = np.unique([root(i) for i in range(self.count)], return_inverse=True)
        fixed = np.unique(group[self.pins])
        moved = np.unique(group[list(supported)])
        if np.intersect1d(fixed, moved).size:
            return None
        count = group.max() + 1
        free = np.setdiff1d(np.arange(count), np.concatenate((fixed, moved)))
        mode = np.zeros(count)
        mode[moved] = 1.
        if len(free):
            affine = np.zeros((count, count))
            first, second = group[self.edges].T
            np.add.at(affine, (first, second), self.weight)
            np.add.at(affine, (second, first), self.weight)
            laplace = np.diag(affine.sum(axis=1)) - affine
            right = -laplace[np.ix_(free, moved)].sum(axis=1)
            mode[free] = np.linalg.solve(laplace[np.ix_(free, free)], right).clip(0., 1.)
        answer = template.new_tensor(mode[group])
        self.solutions[key] = answer
        if len(self.solutions) > 24:
            self.solutions.popitem(last=False)
        return answer
