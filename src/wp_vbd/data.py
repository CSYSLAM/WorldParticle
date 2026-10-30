"""Explicit static scene and Markov state for the contact-free pilot."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class State:
    x: torch.Tensor
    q: torch.Tensor
    v: torch.Tensor
    omega: torch.Tensor

    def detach(self):
        return State(*(value.detach() for value in (self.x, self.q, self.v, self.omega)))


class Scene:
    def __init__(self, values, metadata):
        self.values = values
        self.metadata = metadata
        self.n = len(values["rest_x"])
        self.length = float(values["reference_length"])
        if "contacts" not in metadata:
            raise ValueError("Scene must explicitly declare its contact mode")
        if metadata["contacts"]:
            raise ValueError("Pilot has no validated contact feasibility layer")
        if self.length <= 0:
            raise ValueError("Reference length must be positive")
        for key in ("mass", "kind", "movable", "object_id"):
            if len(values[key]) != self.n:
                raise ValueError(f"Invalid scene field: {key}")
        if bool((values["mass"] < 0).any()) or bool(((values["kind"] < 0) | (values["kind"] > 3)).any()):
            raise ValueError("Invalid mass or entity kind")
        for key, column in (("tet_material", 2), ("tri_material", 2), ("bend_material", 1)):
            if key in values and bool((values[key][:, column] != 0).any()):
                raise ValueError("This pilot does not implement material damping")
        self.relations, self.relation_kind, self.relation_material, self.relation_extra = self._relations()
        parents = list(range(self.n))
        def find(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i
        for row in self.relations.tolist():
            ids = [i for i in row if i >= 0]
            for i in ids[1:]:
                parents[find(i)] = find(ids[0])
        labels = [find(i) for i in range(self.n)]
        self.component = torch.tensor(labels, device=self.device)
        self.origin = torch.zeros_like(self.rest_x)
        for label in set(labels):
            mask = self.component == label
            self.origin[mask] = self.rest_x[mask].mean(0)

    def __getattr__(self, name):
        if name in self.values:
            return self.values[name]
        raise AttributeError(name)

    @property
    def device(self):
        return self.values["rest_x"].device

    def _relations(self):
        rows, tags, materials, extras = [], [], [], []
        for key, tag, matkey in (("tets", 0, "tet_material"), ("triangles", 1, "tri_material"), ("bend_edges", 2, "bend_material"), ("joints", 3, "joint_material")):
            if key not in self.values:
                continue
            for i, row in enumerate(self.values[key].tolist()):
                if min(row) < 0:
                    continue
                mat = self.values[matkey][i]
                if not bool(mat.abs().sum() > 0):
                    continue
                rows.append(row + [-1]*(4-len(row)))
                tags.append(tag)
                material = torch.zeros(4, device=self.device)
                material[:min(4, len(mat))] = mat[:4]
                materials.append(material)
                extra = torch.zeros(16, device=self.device)
                if key == "joints":
                    extra[:3] = self.anchor_p[i]/self.length
                    extra[3:6] = self.anchor_c[i]/self.length
                    extra[6:9] = self.joint_axis[i]
                    extra[9:13] = self.joint_rest_q[i]
                    extra[13] = self.joint_tag[i]
                extras.append(extra)
        return (torch.tensor(rows, device=self.device, dtype=torch.long).reshape(-1, 4), torch.tensor(tags, device=self.device), torch.stack(materials) if materials else torch.zeros(0, 4, device=self.device), torch.stack(extras) if extras else torch.zeros(0, 16, device=self.device))


def load_trajectory(path, device="cpu"):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        states = {key: torch.as_tensor(archive[key].copy(), device=device, dtype=torch.float32) for key in ("x", "q", "v", "omega")}
        static = {}
        for key in archive.files:
            if key in states or key in ("metadata", "teacher_joint_angle_history"):
                continue
            value = archive[key]
            dtype = torch.bool if value.dtype.kind == "b" else torch.long if value.dtype.kind in "iu" else torch.float32
            static[key] = torch.as_tensor(value.copy(), device=device, dtype=dtype)
    return Scene(static, metadata), states


def select_state(states, indices):
    return State(*(states[key][indices] for key in ("x", "q", "v", "omega")))
