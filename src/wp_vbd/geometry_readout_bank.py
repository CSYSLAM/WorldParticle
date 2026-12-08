"""Select small fitted readouts from rigid and volumetric rest geometry."""

from copy import deepcopy
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch


RIGID_PREFIX = 'direct_response.rigid_contact_readout.'
SCHEMA = 'geometry_conditioned_w1_readouts_v1'


def volume_compactness(rest, tets):
    """Volume divided by the square root of the volume covariance determinant."""
    corners = np.asarray(rest, dtype=np.float64)[tets]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.
    total = volume.sum()
    if not np.isfinite(total) or total <= 0.:
        raise ValueError('A nondegenerate tetrahedral volume is required')
    weights = volume / total
    mean = np.einsum('t,ti->i', weights, corners.mean(axis=1))
    centered = corners - mean
    vertex_sum = centered.sum(axis=1)
    covariance = (np.einsum('t,tvi,tvj->ij', weights, centered, centered)
                  + np.einsum('t,ti,tj->ij', weights, vertex_sum, vertex_sum)) / 20.
    determinant = float(np.linalg.det(covariance))
    if not np.isfinite(determinant) or determinant <= 0.:
        raise ValueError('Invalid volume covariance')
    return float(total / np.sqrt(determinant))


def rigid_shape(model, owner):
    indices = np.flatnonzero(model.shape_body.numpy() == owner)
    if len(indices) != 1:
        return None
    return int(model.shape_type.numpy()[indices[0]])


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def install_receiving_shell_readout(response, checkpoint):
    """Install fitted rigid coefficients used only by the loaded shell's owner."""
    head = getattr(response, 'rigid_contact_readout', None)
    if head is None or getattr(head, 'receiving_shell_readout', None) is not None:
        raise ValueError('An unmodified rigid contact readout is required')
    source = Path(checkpoint).resolve()
    fitted = torch.load(source, map_location='cpu', weights_only=True)
    receiving = deepcopy(head).requires_grad_(False)
    weights = {key.removeprefix(RIGID_PREFIX): value for key, value in fitted['model'].items()
               if key.startswith(RIGID_PREFIX)}
    receiving.load_state_dict(weights, strict=True)
    head.receiving_shell_readout = receiving
    return dict(checkpoint=str(source), sha256=digest(source), step=fitted['step'])


def configure(bank_path, checkpoint, stored, model, owner, *, root):
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    if bank.get('schema') != SCHEMA or bank['shared_sha256'] != digest(checkpoint):
        raise ValueError('The readout bank requires its fitted shared checkpoint')
    shape = rigid_shape(model, owner)
    rigid = next((entry for entry in bank['rigid'] if entry['shape'] == shape), None)
    if rigid is not None:
        weights = rigid['weights']
        base = {key: value for key, value in stored['model'].items() if key.startswith(RIGID_PREFIX)}
        if weights.keys() != base.keys() or any(weights[key].shape != value.shape for key, value in base.items()):
            raise ValueError('Rigid readout bank and shared checkpoint layout differ')
        stored['model'].update(weights)
    compactness = volume_compactness(model.particle_q.numpy(), model.tet_indices.numpy())
    material = min(bank['material'], key=lambda entry: abs(entry['compactness'] - compactness))
    momentum = root / material['momentum']
    strain = root / material['strain']
    if digest(momentum) != material['momentum_sha256'] or digest(strain) != material['strain_sha256']:
        raise ValueError('The selected material weights have changed')
    report = dict(bank_sha256=digest(bank_path), rigid_shape=shape,
                  rigid_readout=rigid['name'] if rigid is not None else 'shared',
                  volume_compactness=compactness, material_readout=material['name'])
    return momentum, strain, report
