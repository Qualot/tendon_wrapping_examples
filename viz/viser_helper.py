from typing import Any, List, Optional, Tuple
import numpy as np
from skrobot.viewers import ViserViewer


class TendonAnimator:
    """Wrapper around ViserViewer for rendering robot/obstacle models and live tendon updates."""

    def __init__(
        self,
        visual_objects: List[Any],
        camera_pos: Tuple[float, float, float] = (0.25, 0.25, 0.20),
        camera_look_at: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        self.viewer = ViserViewer()

        @self.viewer._server.on_client_connect
        def _(client) -> None:
            client.camera.position = camera_pos
            client.camera.look_at = camera_look_at

        for obj in visual_objects:
            self.viewer.add(obj)

        self.viewer.show()

    def _update_line_segments(
        self,
        points_3d: np.ndarray,
        name: str,
        color: Tuple[int, int, int],
        line_width: float,
    ) -> None:
        pts = np.asarray(points_3d, dtype=np.float32)
        if pts.shape[0] < 2:
            return
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        self.viewer._server.scene.add_line_segments(
            name=name,
            points=segments,
            colors=color,
            line_width=line_width,
        )

    def update(
        self,
        tendon_points: np.ndarray,
        waypoints: Optional[np.ndarray] = None,
        init_points: Optional[np.ndarray] = None,
        show_nodes: bool = False,
        node_size: float = 0.003,
        waypoint_size: float = 0.004,
    ) -> None:
        """Update robot transforms, optimized tendon curve, and optional waypoint markers."""
        self.viewer.redraw()

        self._update_line_segments(
            tendon_points,
            name="/tendon_optimized",
            color=(255, 40, 40),
            line_width=5.0,
        )

        if init_points is not None:
            self._update_line_segments(
                init_points,
                name="/tendon_initial",
                color=(150, 150, 150),
                line_width=2.0,
            )

        if show_nodes:
            self.viewer._server.scene.add_point_cloud(
                name="/tendon_nodes",
                points=np.asarray(tendon_points, dtype=np.float32),
                colors=(255, 220, 0),
                point_size=node_size,
            )

        if waypoints is not None:
            self.viewer._server.scene.add_point_cloud(
                name="/waypoints",
                points=np.asarray(waypoints, dtype=np.float32),
                colors=(0, 220, 100),
                point_size=waypoint_size,
            )

    def wait_until_close(self) -> None:
        self.viewer.wait_until_close()