"""Training-only material motion in a moving physical boundary frame."""
import torch
from .data import State
from . import math3d as so3


def in_tool_frame(scene,state,wrist,offset):
    arm=so3.rotate(state.q[:,wrist],state.x.new_tensor(offset)-scene.body_com[wrist])
    origin=state.x[:,wrist]+arm
    speed=state.v[:,wrist]+torch.linalg.cross(state.omega[:,wrist],arm)
    lever=state.x-origin[:,None]
    inverse=so3.conjugate(state.q[:,wrist])[:,None]
    relative_v=state.v-speed[:,None]-torch.linalg.cross(state.omega[:,wrist,None].expand_as(lever),lever)
    return State(so3.rotate(inverse,lever),so3.multiply(inverse,state.q),
        so3.rotate(inverse,relative_v),so3.rotate(inverse,state.omega-state.omega[:,wrist,None]))
