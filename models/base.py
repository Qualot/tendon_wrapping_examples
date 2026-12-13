from abc import ABC, abstractmethod
from typing import Any, List
from skrobot.coordinates import Coordinates
from skrobot.sdf import UnionSDF


class TendonSceneModel(ABC):
    """Abstract base class managing SDF obstacles, tendon waypoints, and kinematic state."""

    @abstractmethod
    def get_sdf(self) -> UnionSDF:
        """Return the composite UnionSDF (or single SDF) representing obstacles."""
        pass

    @abstractmethod
    def get_tendon_waypoints(self, tendon_name: str = "default") -> List[Coordinates]:
        """Return world-frame Coordinates along the tendon (start -> via points -> end)."""
        pass

    def get_visual_objects(self) -> List[Any]:
        """Return a list of skrobot objects to be registered in ViserViewer."""
        return []

    def set_state(self, **kwargs) -> None:
        """Update kinematic state or posture parameters (e.g., joint angle alpha)."""
        pass