from typing import Any, List
import numpy as np
from skrobot.coordinates import Coordinates
from skrobot.model.primitives import Box, Cylinder
from skrobot.sdf import UnionSDF
from .base import TendonSceneModel


class CylinderBoxObstacleModel(TendonSceneModel):
    """Static scene combining a rotated CylinderSDF and BoxSDF via UnionSDF."""

    def __init__(self):
        self.obs_cyl = Cylinder(
            radius=0.35, height=1.5, face_colors=[100, 180, 255, 160], with_sdf=True
        )
        self.obs_cyl.translate([0.25, 0.1, 0.0])
        self.obs_cyl.rotate(np.deg2rad(15), "x")

        self.obs_box = Box(
            extents=[0.6, 0.55, 1.5], face_colors=[255, 180, 100, 160], with_sdf=True
        )
        self.obs_box.translate([-0.25, 0.15, 0.0])
        self.obs_box.rotate(np.deg2rad(25), "z")

        self._union_sdf = UnionSDF([self.obs_cyl.sdf, self.obs_box.sdf])

        self._waypoints = [
            Coordinates(pos=[1.0, 0.0, 0.0]),
            Coordinates(pos=[0.0, 1.0, 0.1]),
            Coordinates(pos=[-1.0, 0.0, 0.0]),
        ]

    def set_state(self, cyl_angle_x: float = None, box_angle_z: float = None, **kwargs) -> None:
        """Optional state update for animating primitive obstacles."""
        if cyl_angle_x is not None:
            self.obs_cyl.newcoords(Coordinates(pos=[0.25, 0.1, 0.0]))
            self.obs_cyl.rotate(cyl_angle_x, "x")
        if box_angle_z is not None:
            self.obs_box.newcoords(Coordinates(pos=[-0.25, 0.15, 0.0]))
            self.obs_box.rotate(box_angle_z, "z")

    def get_sdf(self) -> UnionSDF:
        return self._union_sdf

    def get_tendon_waypoints(self, tendon_name: str = "default") -> List[Coordinates]:
        return self._waypoints

    def get_visual_objects(self) -> List[Any]:
        return [self.obs_cyl, self.obs_box]