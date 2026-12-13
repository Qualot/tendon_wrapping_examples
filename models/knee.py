from typing import Any, Dict, List
import numpy as np
import skrobot
from skrobot.coordinates import Coordinates
from skrobot.sdf import UnionSDF
from .base import TendonSceneModel


def beta_acute(alpha: float) -> float:
    """Compute coupled four-bar linkage angle beta from flexion angle alpha."""
    return 2.0 * np.arctan(((3.0 - 2.0 * np.sqrt(2.0)) * np.sin(alpha)) / (1.0 - np.cos(alpha)))


class KneeJointModel(TendonSceneModel):
    """Two-link knee joint model with femur/tibia mesh SDFs and ligament attachments."""

    def __init__(self, urdf_dir: str = "./urdf"):
        self.robot_fk = skrobot.models.urdf.RobotModelFromURDF(
            urdf_file=f"{urdf_dir}/two_link_fk.urdf"
        )
        self.robot_ik = skrobot.models.urdf.RobotModelFromURDF(
            urdf_file=f"{urdf_dir}/two_link_ik.urdf"
        )

        # Attach IK tip marker
        self.ik_tip = skrobot.model.Box(
            extents=(0.01, 0.01, 0.01), face_colors=(0.75, 0.75, 0.75, 0.5)
        )
        self.robot_ik.ee_link.assoc(self.ik_tip, relative_coords="local")

        # Attach femur mesh with SDF
        self.femur_link = skrobot.model.MeshLink(f"{urdf_dir}/femur_sdf.stl", with_sdf=True)
        self.femur_link.set_color([0.75, 0.75, 0.75, 0.5])
        self.femur_link.translate((0.0, 0.015, 0.0))
        self.robot_ik.ee_link.assoc(self.femur_link, relative_coords="local")

        # Attach tibia mesh with SDF
        self.tibia_link = skrobot.model.MeshLink(f"{urdf_dir}/tibia_sdf.stl", with_sdf=True)
        self.tibia_link.set_color([0.75, 0.75, 0.75, 0.5])
        self.tibia_link.translate((0.0, 0.0, 0.016))
        self.robot_fk.tibia.assoc(self.tibia_link, relative_coords="local")

        # Setup attachment and via points
        self._setup_attachments()

        # Combine bone SDFs
        self._union_sdf = UnionSDF([self.femur_link._sdf, self.tibia_link._sdf])

        # Default posture
        self.set_state(alpha=np.pi / 4.0)

    def _setup_attachments(self) -> None:
        # Tibia ligament attachment points
        tibia_side = skrobot.model.Sphere(radius=0.005, color=(0, 1, 0, 0.0))
        tibia_side.translate((0.0, 0.035, 0.015))
        self.robot_fk.tibia.assoc(tibia_side, relative_coords="local")

        tibia_forward = skrobot.model.Sphere(radius=0.005, color=(0, 1, 0, 0.0))
        tibia_forward.translate((0.01, 0.02, -0.01))
        self.robot_fk.tibia.assoc(tibia_forward, relative_coords="local")

        tibia_backward = skrobot.model.Sphere(radius=0.005, color=(0, 1, 0, 0.5))
        tibia_backward.translate((-0.01, 0.02, -0.01))
        self.robot_fk.tibia.assoc(tibia_backward, relative_coords="local")

        self.attachment_tibia_list = [tibia_side, tibia_forward, tibia_backward]

        # Femur ligament attachment points
        self.attachment_femur_list = []
        circle_points = 6
        radius = 0.015
        angle_offset = np.pi / 2.0
        for i in range(circle_points):
            angle = -i * 2.0 * np.pi / circle_points + angle_offset
            att_femur = skrobot.model.Sphere(radius=0.005, color=(0, 1, 0, 0.0))
            att_femur.translate((radius * np.cos(angle), 0.035, radius * np.sin(angle)))
            self.robot_ik.ee_link.assoc(att_femur, relative_coords="local")
            self.attachment_femur_list.append(att_femur)

        att_femur_distant = skrobot.model.Sphere(radius=0.005, color=(0, 1, 0, 0.0))
        att_femur_distant.translate((0.0025, 0.035, 0.04))
        self.robot_ik.ee_link.assoc(att_femur_distant, relative_coords="local")
        self.attachment_femur_list.append(att_femur_distant)

        # Ligament via points
        self.ligament_via_femur = skrobot.model.Box(
            extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5)
        )
        self.ligament_via_femur.translate((0.0, 0.05, 0.0))
        self.robot_ik.ee_link.assoc(self.ligament_via_femur, relative_coords="local")

        self.ligament_via_tibia = skrobot.model.Box(
            extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5)
        )
        self.ligament_via_tibia.translate((0.0, 0.05, 0.0))
        self.robot_fk.tibia.assoc(self.ligament_via_tibia, relative_coords="local")

        # Named tendon routing definitions
        self.tendons: Dict[str, List[Any]] = {
            "default": [
                self.attachment_femur_list[5],
                self.ligament_via_femur,
                self.ligament_via_tibia,
                self.attachment_tibia_list[2],
            ]
        }

    def set_state(self, alpha: float = np.pi / 4.0, phi = 0.0, **kwargs) -> None:
        self.robot_fk.joint2.joint_angle(alpha - np.pi)
        self.robot_ik.joint1.joint_angle(-beta_acute(alpha))
        self.robot_ik.joint2.joint_angle(alpha - np.pi)
        self.robot_fk.joint3.joint_angle(phi)

    def get_sdf(self) -> UnionSDF:
        return self._union_sdf

    def get_tendon_waypoints(self, tendon_name: str = "default") -> List[Coordinates]:
        if tendon_name not in self.tendons:
            raise KeyError(f"Unknown tendon '{tendon_name}'. Available: {list(self.tendons.keys())}")
        return [Coordinates(pos=node.worldpos()) for node in self.tendons[tendon_name]]

    def get_visual_objects(self) -> List[Any]:
        return [self.robot_fk, self.robot_ik, self.femur_link, self.tibia_link]