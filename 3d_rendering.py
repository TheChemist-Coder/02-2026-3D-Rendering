import math
import sys
from dataclasses import dataclass
from typing import List, Tuple

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QBrush, QPolygonF
from PyQt6.QtWidgets import QApplication, QWidget


# ----------------------------
# Basic linear algebra (no numpy)
# ----------------------------

@dataclass(frozen=True)
class Vector3:
    x: float
    y: float
    z: float

    def __add__(self, other: "Vector3") -> "Vector3":
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vector3") -> "Vector3":
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> "Vector3":
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)

    def dot(self, other: "Vector3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vector3") -> "Vector3":
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def length(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> "Vector3":
        length = self.length()
        if length == 0.0:
            return Vector3(0.0, 0.0, 0.0)
        return self * (1.0 / length)


@dataclass(frozen=True)
class Vector4:
    x: float
    y: float
    z: float
    w: float

    def to_vector3(self) -> Vector3:
        return Vector3(self.x, self.y, self.z)


class Matrix4:
    """
    4x4 matrix stored row-major as m[row][col].
    We treat vectors as column vectors, so:
        out = M * v
    """

    def __init__(self, rows: List[List[float]]):
        self.m = rows

    @staticmethod
    def identity() -> "Matrix4":
        return Matrix4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

    @staticmethod
    def rotation_x(radians: float) -> "Matrix4":
        c = math.cos(radians)
        s = math.sin(radians)
        return Matrix4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0,  c,  -s,  0.0],
            [0.0,  s,   c,  0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

    @staticmethod
    def rotation_y(radians: float) -> "Matrix4":
        c = math.cos(radians)
        s = math.sin(radians)
        return Matrix4([
            [ c,  0.0,  s,  0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s,  0.0,  c,  0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

    @staticmethod
    def translation(offset: Vector3) -> "Matrix4":
        return Matrix4([
            [1.0, 0.0, 0.0, offset.x],
            [0.0, 1.0, 0.0, offset.y],
            [0.0, 0.0, 1.0, offset.z],
            [0.0, 0.0, 0.0, 1.0],
        ])

    @staticmethod
    def look_at(eye: Vector3, target: Vector3, up: Vector3) -> "Matrix4":
        """
        Right-handed LookAt.
        Camera looks down -Z in view space.

        z_axis points "backward" from target to eye.
        x_axis is camera right.
        y_axis is camera up.
        """
        z_axis = (eye - target).normalized()
        x_axis = up.cross(z_axis).normalized()
        y_axis = z_axis.cross(x_axis)  # already orthogonal

        # View matrix: rotates into camera basis and translates by -eye
        return Matrix4([
            [x_axis.x, x_axis.y, x_axis.z, -x_axis.dot(eye)],
            [y_axis.x, y_axis.y, y_axis.z, -y_axis.dot(eye)],
            [z_axis.x, z_axis.y, z_axis.z, -z_axis.dot(eye)],
            [0.0,      0.0,      0.0,       1.0],
        ])

    @staticmethod
    def perspective(fov_y_degrees: float, aspect: float, near: float, far: float) -> "Matrix4":
        """
        Right-handed perspective projection (OpenGL-style NDC depth in [-1, +1]).

        f = 1 / tan(fov/2)
        """
        fov_y_radians = math.radians(fov_y_degrees)
        f = 1.0 / math.tan(fov_y_radians * 0.5)

        # Prevent divide-by-zero if aspect is weird
        if aspect == 0.0:
            aspect = 1.0

        a = f / aspect
        b = f
        c = (far + near) / (near - far)
        d = (2.0 * far * near) / (near - far)

        return Matrix4([
            [a,   0.0, 0.0,  0.0],
            [0.0, b,   0.0,  0.0],
            [0.0, 0.0, c,    d  ],
            [0.0, 0.0, -1.0, 0.0],
        ])

    def __matmul__(self, other: "Matrix4") -> "Matrix4":
        # Matrix multiplication: (A @ B)
        result = [[0.0] * 4 for _ in range(4)]
        for r in range(4):
            for c in range(4):
                result[r][c] = (
                    self.m[r][0] * other.m[0][c] +
                    self.m[r][1] * other.m[1][c] +
                    self.m[r][2] * other.m[2][c] +
                    self.m[r][3] * other.m[3][c]
                )
        return Matrix4(result)

    def transform_vec4(self, v: Vector4) -> Vector4:
        x = self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z + self.m[0][3] * v.w
        y = self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z + self.m[1][3] * v.w
        z = self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z + self.m[2][3] * v.w
        w = self.m[3][0] * v.x + self.m[3][1] * v.y + self.m[3][2] * v.z + self.m[3][3] * v.w
        return Vector4(x, y, z, w)


# ----------------------------
# Rendering helpers
# ----------------------------

@dataclass
class ProjectedVertex:
    screen_x: float
    screen_y: float
    view_z: float  # for depth sorting


@dataclass
class TriangleToDraw:
    polygon: QPolygonF
    depth_key: float
    fill_color: QColor


def project_point(
    local_position: Vector3,
    model_matrix: Matrix4,
    view_matrix: Matrix4,
    projection_matrix: Matrix4,
    viewport_width: int,
    viewport_height: int
) -> ProjectedVertex | None:
    """
    Full pipeline:
      local -> world -> view -> clip -> ndc -> screen

    Returns None if the point is behind the camera (w <= 0),
    which keeps the example simple (no near-plane clipping).
    """
    local = Vector4(local_position.x, local_position.y, local_position.z, 1.0)

    world = model_matrix.transform_vec4(local)
    view = view_matrix.transform_vec4(world)
    clip = projection_matrix.transform_vec4(view)

    # If w <= 0, the point is behind the camera in this convention
    if clip.w <= 1e-6:
        return None

    ndc_x = clip.x / clip.w
    ndc_y = clip.y / clip.w
    # ndc_z = clip.z / clip.w  # available if you want it

    # Map NDC [-1, +1] to screen pixels.
    # Qt's Y axis points down, so we flip Y.
    screen_x = (ndc_x * 0.5 + 0.5) * viewport_width
    screen_y = (1.0 - (ndc_y * 0.5 + 0.5)) * viewport_height

    return ProjectedVertex(screen_x, screen_y, view.z)


# ----------------------------
# PyQt6 widget
# ----------------------------

class CubeWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Static 3D Cube (Perspective) with PyQt6 QPainter")
        self.resize(900, 650)

        # Cube vertices in model space (centered at origin)
        s = 1.0
        self.cube_vertices: List[Vector3] = [
            Vector3(-s, -s, -s),  # 0
            Vector3( s, -s, -s),  # 1
            Vector3( s,  s, -s),  # 2
            Vector3(-s,  s, -s),  # 3
            Vector3(-s, -s,  s),  # 4
            Vector3( s, -s,  s),  # 5
            Vector3( s,  s,  s),  # 6
            Vector3(-s,  s,  s),  # 7
        ]

        # 12 triangles (2 per face). Each tuple: (i0, i1, i2, color)
        # Indices are chosen so faces are consistent (but we draw all triangles anyway).
        self.cube_triangles: List[Tuple[int, int, int, QColor]] = [
            # Back face (-Z)
            (0, 1, 2, QColor(220, 80, 80, 200)),
            (0, 2, 3, QColor(220, 80, 80, 200)),

            # Front face (+Z)
            (4, 6, 5, QColor(80, 220, 120, 200)),
            (4, 7, 6, QColor(80, 220, 120, 200)),

            # Left face (-X)
            (0, 3, 7, QColor(80, 140, 220, 200)),
            (0, 7, 4, QColor(80, 140, 220, 200)),

            # Right face (+X)
            (1, 5, 6, QColor(220, 200, 80, 200)),
            (1, 6, 2, QColor(220, 200, 80, 200)),

            # Bottom face (-Y)
            (0, 4, 5, QColor(200, 80, 220, 200)),
            (0, 5, 1, QColor(200, 80, 220, 200)),

            # Top face (+Y)
            (3, 2, 6, QColor(80, 220, 220, 200)),
            (3, 6, 7, QColor(80, 220, 220, 200)),
        ]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        width = self.width()
        height = self.height()
        painter.fillRect(0, 0, width, height, QColor(18, 18, 22))

        # --- Camera setup (full perspective) ---
        aspect_ratio = width / height if height != 0 else 1.0
        field_of_view_degrees = 60.0
        near_plane = 0.1
        far_plane = 100.0

        camera_position = Vector3(0.0, 0.0, 6.0)
        camera_target = Vector3(0.0, 0.0, 0.0)
        camera_up = Vector3(0.0, 1.0, 0.0)

        view_matrix = Matrix4.look_at(camera_position, camera_target, camera_up)
        projection_matrix = Matrix4.perspective(field_of_view_degrees, aspect_ratio, near_plane, far_plane)

        # --- Model transform (static pose) ---
        # Rotate the cube so you can see multiple faces.
        model_rotation_x = Matrix4.rotation_x(math.radians(25.0))
        model_rotation_y = Matrix4.rotation_y(math.radians(35.0))
        model_translation = Matrix4.translation(Vector3(0.0, 0.0, 0.0))

        # Apply rotation then translation: M = T * R_y * R_x
        model_matrix = model_translation @ model_rotation_y @ model_rotation_x

        # --- Project triangles and sort by depth (Painter's algorithm) ---
        triangles_to_draw: List[TriangleToDraw] = []

        for i0, i1, i2, face_color in self.cube_triangles:
            p0 = project_point(self.cube_vertices[i0], model_matrix, view_matrix, projection_matrix, width, height)
            p1 = project_point(self.cube_vertices[i1], model_matrix, view_matrix, projection_matrix, width, height)
            p2 = project_point(self.cube_vertices[i2], model_matrix, view_matrix, projection_matrix, width, height)

            # Skip if any vertex ended up behind camera (simple approach, no clipping)
            if p0 is None or p1 is None or p2 is None:
                continue

            polygon = QPolygonF([
                QPointF(p0.screen_x, p0.screen_y),
                QPointF(p1.screen_x, p1.screen_y),
                QPointF(p2.screen_x, p2.screen_y),
            ])

            # More negative view_z is farther (camera looks down -Z in view space)
            average_view_z = (p0.view_z + p1.view_z + p2.view_z) / 3.0
            triangles_to_draw.append(TriangleToDraw(polygon, average_view_z, face_color))

        # Draw far -> near (more negative first)
        triangles_to_draw.sort(key=lambda t: t.depth_key)

        outline_pen = QPen(QColor(235, 235, 245, 220))
        outline_pen.setWidth(2)

        for tri in triangles_to_draw:
            painter.setPen(outline_pen)
            painter.setBrush(QBrush(tri.fill_color))
            painter.drawPolygon(tri.polygon)

        painter.end()


def main():
    app = QApplication(sys.argv)
    widget = CubeWidget()
    widget.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
