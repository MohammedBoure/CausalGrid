"""PySide6 command interface for Causal Grid."""

from __future__ import annotations

import os
import sys
from time import perf_counter

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .constants import GRID_HEIGHT, GRID_WIDTH, MOTIVATIONS
from .entities import ControlPoint, Entity
from .world import World
from .worlds import WorldRegion


VIEW_MODES = ("composite", "charge", "capacity", "substrate", "phase", "waves", "control", "chunks")
SPEEDS = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 60.0)


class GridView(QWidget):
    def __init__(self, window: "CausalGridWindow") -> None:
        super().__init__()
        self.window = window
        self.panning = False
        self.last_pan_pos = QPointF()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(9, 11, 15))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        grid_rect = self.window.grid_rect(self.rect())
        image = self.window.grid_image()
        painter.drawImage(grid_rect, image, self.window.grid_source_rect())
        self._draw_world_overlay(painter, grid_rect)
        self._draw_entity_overlay(painter, grid_rect)
        painter.end()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if (
            event.button() == Qt.MouseButton.MiddleButton
            or (event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            self.panning = True
            self.last_pan_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        cell = self.window.point_to_cell(event.position(), self.window.grid_rect(self.rect()))
        if cell is None:
            return
        x, y = cell
        entity = self.window.selected_entity
        if entity is not None:
            index = self.window.control_index_at_cell(x, y)
            if index is not None:
                self.window.set_selected_control(index)
                return

        clicked_entity = self.window.world.entity_at(x, y)
        clicked_world = self.window.world.world_at(x, y)
        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.window.world.add_balanced_charge(x, y, 0.75, radius=0)
                self.window.world.update_structures()
                self.window.refresh_all()
            elif clicked_entity is not None and clicked_entity in self.window.world.entities:
                self.window.set_selected_entity(self.window.world.entities.index(clicked_entity))
            elif clicked_world is not None:
                self.window.set_selected_world_region(clicked_world)
            else:
                self.window.world.add_balanced_charge(x, y, 0.75, radius=0)
                self.window.world.update_structures()
                self.window.refresh_all()
        elif event.button() == Qt.MouseButton.RightButton:
            self.window.world.emit_wave(x, y, 1.0)
            self.window.refresh_all()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if not self.panning:
            return
        grid_rect = self.window.grid_rect(self.rect())
        if grid_rect.width() <= 0 or grid_rect.height() <= 0:
            return
        bounds = self.window.visible_bounds()
        visible_width = bounds[2] - bounds[0]
        visible_height = bounds[3] - bounds[1]
        delta = event.position() - self.last_pan_pos
        self.last_pan_pos = event.position()
        self.window.pan_camera(
            -delta.x() / grid_rect.width() * visible_width,
            -delta.y() / grid_rect.height() * visible_height,
        )

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            self.panning = False
            self.unsetCursor()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        factor = 1.18 if event.angleDelta().y() > 0 else 1.0 / 1.18
        self.window.zoom_at(event.position(), self.window.grid_rect(self.rect()), factor)

    def _draw_entity_overlay(self, painter: QPainter, grid_rect: QRectF) -> None:
        if self.window.show_all_entities:
            for index, entity in enumerate(self.window.world.entities[:32]):
                if entity is self.window.selected_entity:
                    continue
                self._draw_entity_box(painter, grid_rect, entity, QColor(72, 88, 104), 1, str(index + 1))

        entity = self.window.selected_entity
        if entity is None:
            return
        self._draw_entity_cells(painter, grid_rect, entity)
        self._draw_entity_box(
            painter,
            grid_rect,
            entity,
            QColor(255, 236, 117),
            3,
            f"E{self.window.selected_entity_index + 1}",
        )
        for index, point in enumerate(entity.control_points[:8]):
            self._draw_control_point(painter, grid_rect, point, index)

    def _draw_world_overlay(self, painter: QPainter, grid_rect: QRectF) -> None:
        selected = self.window.selected_world
        for index, region in enumerate(self.window.world.worlds[:24]):
            if region is selected:
                continue
            self._draw_world_box(painter, grid_rect, region, QColor(76, 165, 158, 125), 1, f"F{index + 1}")
        if selected is not None:
            self._draw_world_box(painter, grid_rect, selected, QColor(106, 236, 212, 220), 3, "FORMATION")

    def _draw_world_box(
        self,
        painter: QPainter,
        grid_rect: QRectF,
        region: WorldRegion,
        color: QColor,
        width: int,
        label: str,
    ) -> None:
        min_x, min_y, max_x, max_y = region.bounds
        top_left = self.window.cell_to_point(min_x, min_y, grid_rect)
        bottom_right = self.window.cell_to_point(max_x + 1, max_y + 1, grid_rect)
        rect = QRectF(top_left, bottom_right)
        painter.setPen(QPen(color, width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        if self.window.show_labels and rect.width() > 34 and rect.height() > 20:
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.drawText(rect.adjusted(4, 2, -2, -2), Qt.AlignmentFlag.AlignTop, label)

    def _draw_entity_box(
        self,
        painter: QPainter,
        grid_rect: QRectF,
        entity: Entity,
        color: QColor,
        width: int,
        label: str,
    ) -> None:
        xs = [x for x, _ in entity.cells]
        ys = [y for _, y in entity.cells]
        top_left = self.window.cell_to_point(min(xs), min(ys), grid_rect)
        bottom_right = self.window.cell_to_point(max(xs) + 1, max(ys) + 1, grid_rect)
        rect = QRectF(top_left, bottom_right)
        painter.setPen(QPen(color, width))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        if self.window.show_labels and rect.width() > 18 and rect.height() > 16:
            painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            painter.drawText(rect.adjusted(4, 2, -2, -2), Qt.AlignmentFlag.AlignTop, label)

    def _draw_entity_cells(self, painter: QPainter, grid_rect: QRectF, entity: Entity) -> None:
        bounds = self.window.visible_bounds()
        cell_w = grid_rect.width() / (bounds[2] - bounds[0])
        cell_h = grid_rect.height() / (bounds[3] - bounds[1])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 238, 128, 38))
        for x, y in entity.cells:
            point = self.window.cell_to_point(x, y, grid_rect)
            painter.drawRect(QRectF(point.x(), point.y(), cell_w + 0.6, cell_h + 0.6))

    def _draw_control_point(
        self,
        painter: QPainter,
        grid_rect: QRectF,
        point: ControlPoint,
        index: int,
    ) -> None:
        center = self.window.cell_to_center(point.x, point.y, grid_rect)
        bounds = self.window.visible_bounds()
        cell_size = min(grid_rect.width() / (bounds[2] - bounds[0]), grid_rect.height() / (bounds[3] - bounds[1]))
        selected = index == self.window.selected_control_index
        memory = float(self.window.world.control_memory[point.y, point.x])
        radius = max(8.0, cell_size * (0.56 + memory * 0.22))
        if selected:
            radius += 5.0
            painter.setPen(QPen(QColor(255, 255, 255), 4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius + 4, radius + 4)
        painter.setPen(QPen(QColor(6, 8, 10), 3))
        painter.setBrush(self.window.control_color(point.kind))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(QPen(QColor(255, 255, 245), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, radius, radius)
        painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        painter.setPen(QColor(6, 8, 10))
        painter.drawText(
            QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2),
            Qt.AlignmentFlag.AlignCenter,
            str(index + 1),
        )


class MinimapView(QWidget):
    def __init__(self, window: "CausalGridWindow") -> None:
        super().__init__()
        self.window = window
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(10, 12, 16))
        map_rect = self.window.map_rect(self.rect())
        painter.drawImage(map_rect, self.window.grid_image(allow_overview=False))
        painter.setPen(QPen(QColor(74, 86, 100), 1))
        painter.drawRect(map_rect)
        self._draw_worlds(painter, map_rect)
        self._draw_viewport(painter, map_rect)
        self._draw_selection(painter, map_rect)
        painter.end()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        cell = self.window.map_point_to_cell(event.position(), self.window.map_rect(self.rect()))
        if cell is None:
            return
        self.window.set_camera_center(cell[0] + 0.5, cell[1] + 0.5)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        cell = self.window.map_point_to_cell(event.position(), self.window.map_rect(self.rect()))
        if cell is not None:
            self.window.set_camera_center(cell[0] + 0.5, cell[1] + 0.5)

    def _draw_viewport(self, painter: QPainter, map_rect: QRectF) -> None:
        x0, y0, x1, y1 = self.window.visible_bounds()
        x0 = max(0.0, min(float(self.window.world.width), x0))
        y0 = max(0.0, min(float(self.window.world.height), y0))
        x1 = max(0.0, min(float(self.window.world.width), x1))
        y1 = max(0.0, min(float(self.window.world.height), y1))
        top_left = self.window.map_cell_to_point(x0, y0, map_rect)
        bottom_right = self.window.map_cell_to_point(x1, y1, map_rect)
        viewport = QRectF(top_left, bottom_right)
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.setBrush(QColor(255, 255, 255, 24))
        painter.drawRect(viewport)

    def _draw_selection(self, painter: QPainter, map_rect: QRectF) -> None:
        region = self.window.selected_world
        if region is not None:
            min_x, min_y, max_x, max_y = region.bounds
            top_left = self.window.map_cell_to_point(min_x, min_y, map_rect)
            bottom_right = self.window.map_cell_to_point(max_x + 1, max_y + 1, map_rect)
            painter.setPen(QPen(QColor(106, 236, 212), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(top_left, bottom_right))
        entity = self.window.selected_entity
        if entity is not None:
            xs = [x for x, _ in entity.cells]
            ys = [y for _, y in entity.cells]
            top_left = self.window.map_cell_to_point(min(xs), min(ys), map_rect)
            bottom_right = self.window.map_cell_to_point(max(xs) + 1, max(ys) + 1, map_rect)
            painter.setPen(QPen(QColor(255, 236, 117), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(top_left, bottom_right))
        point = self.window.selected_control_point
        if point is not None:
            center = self.window.map_cell_to_point(point.x + 0.5, point.y + 0.5, map_rect)
            painter.setPen(QPen(QColor(8, 10, 12), 2))
            painter.setBrush(self.window.control_color(point.kind))
            painter.drawEllipse(center, 4.5, 4.5)

    def _draw_worlds(self, painter: QPainter, map_rect: QRectF) -> None:
        selected = self.window.selected_world
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for region in self.window.world.worlds[:18]:
            if region is selected:
                continue
            min_x, min_y, max_x, max_y = region.bounds
            top_left = self.window.map_cell_to_point(min_x, min_y, map_rect)
            bottom_right = self.window.map_cell_to_point(max_x + 1, max_y + 1, map_rect)
            painter.setPen(QPen(QColor(76, 165, 158, 120), 1))
            painter.drawRect(QRectF(top_left, bottom_right))


class CausalGridWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Causal Grid Command Interface")
        self.world = World(GRID_WIDTH, GRID_HEIGHT)
        self.phase_palette = self._build_phase_palette(self.world.phase_count)
        self.paused = True
        self.view_mode = "composite"
        self.speed_index = 2
        self.sim_accumulator = 0.0
        self.max_steps_per_frame = 5
        self.selected_world_index = 0
        self.selected_world_anchor: tuple[float, float] | None = None
        self.selected_entity_index = 0
        self.selected_anchor: tuple[float, float] | None = None
        self.selected_control_index = 0
        self.motivation_index = 0
        self.show_all_entities = True
        self.show_labels = True
        self.side_panel_visible = True
        self.zoom = 1.0
        self.min_zoom = 0.34
        self.max_zoom = 24.0
        self.camera_center_x = self.world.width / 2.0
        self.camera_center_y = self.world.height / 2.0
        self.stream_remainder_x = 0.0
        self.stream_remainder_y = 0.0
        self._overview_cache_key: tuple[float | int, ...] | None = None
        self._overview_cache_fields: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.last_time = perf_counter()

        self.grid_view = GridView(self)
        self.minimap_view = MinimapView(self)
        self.splitter: QSplitter | None = None
        self.side_panel: QWidget | None = None
        self.status_label = QLabel()
        self.world_table = QTableWidget(0, 8)
        self.entity_table = QTableWidget(0, 7)
        self.control_table = QTableWidget(0, 9)
        self.cell_table = QTableWidget(0, 4)
        self.detail_label = QLabel()
        self.world_label = QLabel()
        self.view_combo = QComboBox()
        self.speed_combo = QComboBox()
        self.motivation_combo = QComboBox()
        self.pause_button = QPushButton()

        self._build_ui()
        self.refresh_all()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    @property
    def selected_world(self) -> WorldRegion | None:
        if not self.world.worlds:
            return None
        if self.selected_world_anchor is not None:
            ax, ay = self.selected_world_anchor
            closest_index, closest_region = min(
                enumerate(self.world.worlds),
                key=lambda item: (item[1].center[0] - ax) ** 2 + (item[1].center[1] - ay) ** 2,
            )
            self.selected_world_index = closest_index
            return closest_region
        self.selected_world_index %= len(self.world.worlds)
        return self.world.worlds[self.selected_world_index]

    @property
    def selected_entity(self) -> Entity | None:
        if not self.world.entities:
            return None
        if self.selected_anchor is not None:
            ax, ay = self.selected_anchor
            closest_index, closest_entity = min(
                enumerate(self.world.entities),
                key=lambda item: (item[1].center[0] - ax) ** 2 + (item[1].center[1] - ay) ** 2,
            )
            self.selected_entity_index = closest_index
            return closest_entity
        self.selected_entity_index %= len(self.world.entities)
        return self.world.entities[self.selected_entity_index]

    @property
    def selected_control_point(self) -> ControlPoint | None:
        entity = self.selected_entity
        if entity is None or not entity.control_points:
            return None
        self.selected_control_index %= len(entity.control_points)
        return entity.control_points[self.selected_control_index]

    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.side_panel = self._build_side_panel()
        self.splitter.addWidget(self.grid_view)
        self.splitter.addWidget(self.side_panel)
        self.splitter.setStretchFactor(0, 8)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes((1200, 430))
        root.addWidget(self.splitter)
        self.setCentralWidget(central)
        self.resize(1600, 940)

    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(390)
        panel.setMaximumWidth(540)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        layout.addWidget(self._build_controls_box())
        layout.addWidget(self._build_tabs(), 1)
        return panel

    def _build_tabs(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.addTab(self._build_overview_tab(), "Overview")
        tabs.addTab(self._build_worlds_tab(), "Formations")
        tabs.addTab(self._build_entity_tab(), "Entities")
        tabs.addTab(self._build_control_tab(), "Controls")
        tabs.addTab(self._build_metrics_tab(), "Metrics")
        return tabs

    def _build_overview_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self._build_world_box())
        layout.addWidget(self._build_map_box())
        layout.addStretch(1)
        return tab

    def _build_entity_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_entity_box())
        return tab

    def _build_worlds_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_world_regions_box())
        return tab

    def _build_control_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_control_box())
        return tab

    def _build_metrics_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_cell_box())
        return tab

    def _build_controls_box(self) -> QGroupBox:
        box = QGroupBox("Command")
        grid = QGridLayout(box)
        self.pause_button.setText("Run")
        self.pause_button.clicked.connect(self.toggle_pause)
        step_button = QPushButton("Step")
        step_button.clicked.connect(self.step_once)
        reseed_button = QPushButton("Reseed")
        reseed_button.clicked.connect(self.reseed)
        shortcuts_button = QPushButton("Shortcuts")
        shortcuts_button.clicked.connect(self.show_shortcuts_dialog)
        panel_button = QPushButton("Panel")
        panel_button.clicked.connect(self.toggle_side_panel)
        zoom_in_button = QPushButton("Zoom +")
        zoom_in_button.clicked.connect(lambda: self.set_zoom(self.zoom * 1.25))
        zoom_out_button = QPushButton("Zoom -")
        zoom_out_button.clicked.connect(lambda: self.set_zoom(self.zoom / 1.25))
        reset_view_button = QPushButton("Reset View")
        reset_view_button.clicked.connect(self.reset_view)
        focus_button = QPushButton("Focus")
        focus_button.clicked.connect(self.focus_selected_entity)

        self.view_combo.addItems(VIEW_MODES)
        self.view_combo.currentTextChanged.connect(self.set_view_mode)
        self.speed_combo.addItems([f"{speed:g} t/s" for speed in SPEEDS])
        self.speed_combo.setCurrentIndex(self.speed_index)
        self.speed_combo.currentIndexChanged.connect(self.set_speed_index)
        self.motivation_combo.addItems(MOTIVATIONS)
        self.motivation_combo.currentIndexChanged.connect(self.set_motivation_index)

        wave_button = QPushButton("Wave")
        wave_button.clicked.connect(self.emit_selected_wave)
        accel_button = QPushButton("Accelerate")
        accel_button.clicked.connect(self.accelerate_selected)
        decel_button = QPushButton("Decelerate")
        decel_button.clicked.connect(self.decelerate_selected)
        phase_minus = QPushButton("Phase -")
        phase_minus.clicked.connect(lambda: self.rotate_selected(-1))
        phase_plus = QPushButton("Phase +")
        phase_plus.clicked.connect(lambda: self.rotate_selected(1))
        balance_button = QPushButton("Balance")
        balance_button.clicked.connect(lambda: self.world.balance_entity(self.selected_entity) or self.refresh_all())
        motivate_button = QPushButton("Apply Motivation")
        motivate_button.clicked.connect(self.apply_motivation)

        grid.addWidget(self.pause_button, 0, 0)
        grid.addWidget(step_button, 0, 1)
        grid.addWidget(reseed_button, 0, 2)
        grid.addWidget(shortcuts_button, 0, 3)
        grid.addWidget(panel_button, 0, 4)
        grid.addWidget(QLabel("View"), 1, 0)
        grid.addWidget(self.view_combo, 1, 1, 1, 4)
        grid.addWidget(QLabel("Speed"), 2, 0)
        grid.addWidget(self.speed_combo, 2, 1, 1, 4)
        grid.addWidget(zoom_in_button, 3, 0)
        grid.addWidget(zoom_out_button, 3, 1)
        grid.addWidget(reset_view_button, 3, 2)
        grid.addWidget(focus_button, 3, 3)
        grid.addWidget(wave_button, 4, 0)
        grid.addWidget(accel_button, 4, 1)
        grid.addWidget(decel_button, 4, 2)
        grid.addWidget(phase_minus, 5, 0)
        grid.addWidget(phase_plus, 5, 1)
        grid.addWidget(balance_button, 5, 2)
        grid.addWidget(QLabel("Motivation"), 6, 0)
        grid.addWidget(self.motivation_combo, 6, 1, 1, 2)
        grid.addWidget(motivate_button, 6, 3, 1, 2)
        return box

    def _build_world_box(self) -> QGroupBox:
        box = QGroupBox("World-Space State")
        layout = QVBoxLayout(box)
        self.status_label.setText("")
        self.world_label.setText("")
        self.world_label.setFont(QFont("Consolas", 10))
        layout.addWidget(self.status_label)
        layout.addWidget(self.world_label)
        return box

    def _build_map_box(self) -> QGroupBox:
        box = QGroupBox("World-Space Map")
        layout = QVBoxLayout(box)
        layout.addWidget(self.minimap_view)
        layout.setContentsMargins(8, 8, 8, 8)
        return box

    def _build_entity_box(self) -> QGroupBox:
        box = QGroupBox("Entities")
        layout = QVBoxLayout(box)
        self.entity_table.setHorizontalHeaderLabels(("Sel", "ID", "Kind", "Cells", "Stab", "Coh", "Plas"))
        self.entity_table.verticalHeader().setVisible(False)
        self.entity_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.entity_table.cellClicked.connect(lambda row, _col: self.set_selected_entity(row))
        layout.addWidget(self.entity_table)
        return box

    def _build_world_regions_box(self) -> QGroupBox:
        box = QGroupBox("Formations")
        layout = QVBoxLayout(box)
        self.world_table.setHorizontalHeaderLabels(("Sel", "ID", "Kind", "Cells", "Order", "Leak", "Activity", "Space"))
        self.world_table.verticalHeader().setVisible(False)
        self.world_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.world_table.cellClicked.connect(lambda row, _col: self.set_selected_world(row))
        layout.addWidget(self.world_table)
        return box

    def _build_control_box(self) -> QGroupBox:
        box = QGroupBox("Control Points")
        layout = QVBoxLayout(box)
        self.control_table.setHorizontalHeaderLabels(("Sel", "#", "Kind", "X", "Y", "S", "C", "P", "Memory"))
        self.control_table.verticalHeader().setVisible(False)
        self.control_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.control_table.cellClicked.connect(lambda row, _col: self.set_selected_control(row))
        layout.addWidget(self.control_table)
        self.detail_label.setFont(QFont("Consolas", 10))
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)
        return box

    def _build_cell_box(self) -> QGroupBox:
        box = QGroupBox("Selected Entity Cells")
        layout = QVBoxLayout(box)
        self.cell_table.setHorizontalHeaderLabels(("Metric", "Mean", "Min", "Max"))
        self.cell_table.verticalHeader().setVisible(False)
        layout.addWidget(self.cell_table)
        return box

    def tick(self) -> None:
        now = perf_counter()
        dt = now - self.last_time
        self.last_time = now
        if not self.paused:
            self.sim_accumulator += dt * SPEEDS[self.speed_index]
            steps = min(int(self.sim_accumulator), self.max_steps_per_frame)
            if steps:
                self.world.step(steps)
                self.sim_accumulator -= steps
                if steps == self.max_steps_per_frame and self.sim_accumulator > 1.0:
                    self.sim_accumulator = 1.0
                self._remember_selection()
        self.refresh_all()

    def refresh_all(self) -> None:
        self._clamp_selected_control()
        self._update_status()
        self._update_world_table()
        self._update_entity_table()
        self._update_control_table()
        self._update_cell_table()
        self.grid_view.update()
        self.minimap_view.update()

    def _update_status(self) -> None:
        state = "paused" if self.paused else "running"
        self.pause_button.setText("Run" if self.paused else "Pause")
        self.status_label.setText(
            f"{state} | {self.world.region_label} | tick {self.world.tick} | speed {SPEEDS[self.speed_index]:g} t/s | "
            f"formations {len(self.world.worlds)} | entities {len(self.world.entities)} | "
            f"chunks {self.world.simulated_chunk_count}/{self.world.total_chunks} | "
            f"waves {len(self.world.waves)} | zoom {self.zoom:.2f}x"
        )
        region = self.selected_world
        entity = self.selected_entity
        point = self.selected_control_point
        world_text = "none"
        if region is not None:
            world_text = (
                f"#{region.id} {region.kind} cells={region.size} "
                f"O={region.order:.2f} leak={region.leakage:.2f} "
                f"activity={region.activity:.2f} space={region.space_ratio:.2f}"
            )
        entity_text = "none"
        if entity is not None:
            entity_text = (
                f"#{entity.id} {entity.kind} cells={entity.size} "
                f"S={entity.stability:.2f} K={entity.coherence:.2f} P={entity.plasticity:.2f}"
            )
        point_text = "none"
        if point is not None:
            point_text = (
                f"#{self.selected_control_index + 1} {point.kind} "
                f"({point.x},{point.y}) S={self.world.s[point.y, point.x]:+.3f} "
                f"C={self.world.c[point.y, point.x]:.3f} P={int(self.world.p[point.y, point.x])} "
                f"M={self.world.control_memory[point.y, point.x]:.2f}"
            )
        self.world_label.setText(
            "Genesis: chaotic field -> formations -> entities. No seeded entities.\n"
            f"Global origin: ({self.world.origin_x},{self.world.origin_y}) cells\n"
            f"K error: {self.world.conservation_error():+.2e}\n"
            f"Chunks: active {self.world.active_chunk_count} | simulated {self.world.simulated_chunk_count} | "
            f"sleeping {self.world.sleeping_chunks}\n"
            f"Selected formation: {world_text}\n"
            f"Selected entity: {entity_text}\n"
            f"Selected control: {point_text}\n"
            f"Queued signals: {len(self.world.signals)} | Messages: "
            f"{' '.join(f'{value:02x}' for value in self.world.messages[-6:]) or 'none'}"
        )

    def _update_world_table(self) -> None:
        regions = self.world.worlds[:24]
        selected_region = self.selected_world
        self.world_table.setRowCount(len(regions))
        for row, region in enumerate(regions):
            selected = region is selected_region
            values = (
                "*" if selected else "",
                str(region.id),
                region.kind,
                str(region.size),
                f"{region.order:.3f}",
                f"{region.leakage:.3f}",
                f"{region.activity:.3f}",
                f"{region.space_ratio:.3f}",
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if selected:
                    item.setBackground(QColor(106, 236, 212, 70))
                self.world_table.setItem(row, col, item)
        self.world_table.resizeColumnsToContents()

    def _update_entity_table(self) -> None:
        entities = self.world.entities[:24]
        self.entity_table.setRowCount(len(entities))
        for row, entity in enumerate(entities):
            selected = row == self.selected_entity_index
            values = (
                "*" if selected else "",
                str(entity.id),
                entity.kind,
                str(entity.size),
                f"{entity.stability:.3f}",
                f"{entity.coherence:.3f}",
                f"{entity.plasticity:.3f}",
            )
            for col, value in enumerate(values):
                self.entity_table.setItem(row, col, QTableWidgetItem(value))
        self.entity_table.resizeColumnsToContents()

    def _update_control_table(self) -> None:
        entity = self.selected_entity
        points = entity.control_points[:8] if entity is not None else []
        self.control_table.setRowCount(len(points))
        for row, point in enumerate(points):
            selected = row == self.selected_control_index
            values = (
                "*" if selected else "",
                str(row + 1),
                point.kind,
                str(point.x),
                str(point.y),
                f"{self.world.s[point.y, point.x]:+.3f}",
                f"{self.world.c[point.y, point.x]:.3f}",
                str(int(self.world.p[point.y, point.x])),
                f"{self.world.control_memory[point.y, point.x]:.3f}",
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if selected:
                    item.setBackground(QColor(255, 238, 128, 80))
                self.control_table.setItem(row, col, item)
        self.control_table.resizeColumnsToContents()
        point = self.selected_control_point
        if point is None:
            self.detail_label.setText("No control point selected.")
        else:
            self.detail_label.setText(
                f"Score: {point.score:.3f} | Kind: {point.kind}\n"
                f"Cell: ({point.x},{point.y}) | "
                f"S={self.world.s[point.y, point.x]:+.3f} | "
                f"C={self.world.c[point.y, point.x]:.3f} | "
                f"P={int(self.world.p[point.y, point.x])}\n"
                f"Flow boost: {self.world.flow_boost[point.y, point.x]:.3f} | "
                f"Wave magnitude: {self.world.wave_magnitude[point.y, point.x]:.3f}"
            )

    def _update_cell_table(self) -> None:
        entity = self.selected_entity
        if entity is None or not entity.cells:
            self.cell_table.setRowCount(0)
            return
        xs = np.array([x for x, _ in entity.cells], dtype=np.intp)
        ys = np.array([y for _, y in entity.cells], dtype=np.intp)
        metrics = (
            ("S charge", self.world.s[ys, xs]),
            ("C capacity", self.world.c[ys, xs]),
            ("P phase", self.world.p[ys, xs].astype(float)),
            ("Memory", self.world.control_memory[ys, xs]),
            ("Wave", self.world.wave_magnitude[ys, xs]),
        )
        self.cell_table.setRowCount(len(metrics))
        for row, (label, values) in enumerate(metrics):
            row_values = (label, f"{np.mean(values):.3f}", f"{np.min(values):.3f}", f"{np.max(values):.3f}")
            for col, value in enumerate(row_values):
                self.cell_table.setItem(row, col, QTableWidgetItem(value))
        self.cell_table.resizeColumnsToContents()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        key = event.key()
        entity = self.selected_entity
        if key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_F11:
            self.setWindowState(self.windowState() ^ Qt.WindowState.WindowFullScreen)
        elif key == Qt.Key.Key_Space:
            self.toggle_pause()
        elif key in (Qt.Key.Key_N, Qt.Key.Key_Period):
            self.step_once()
        elif key == Qt.Key.Key_R:
            self.reseed()
        elif key == Qt.Key.Key_Tab:
            if self.world.entities:
                self.set_selected_entity((self.selected_entity_index + 1) % len(self.world.entities))
        elif Qt.Key.Key_1 <= key <= Qt.Key.Key_8:
            self.set_selected_control(key - Qt.Key.Key_1)
        elif key == Qt.Key.Key_BracketLeft:
            self.set_selected_control(self.selected_control_index - 1)
        elif key == Qt.Key.Key_BracketRight:
            self.set_selected_control(self.selected_control_index + 1)
        elif key == Qt.Key.Key_V:
            self.view_combo.setCurrentIndex((self.view_combo.currentIndex() + 1) % self.view_combo.count())
        elif key == Qt.Key.Key_F:
            self.show_all_entities = not self.show_all_entities
        elif key == Qt.Key.Key_L:
            self.show_labels = not self.show_labels
        elif key == Qt.Key.Key_F9:
            self.toggle_side_panel()
        elif key == Qt.Key.Key_M:
            self.motivation_combo.setCurrentIndex((self.motivation_combo.currentIndex() + 1) % self.motivation_combo.count())
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.set_zoom(self.zoom * 1.25)
            else:
                self.set_speed_index(min(len(SPEEDS) - 1, self.speed_index + 1))
        elif key == Qt.Key.Key_Minus:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.set_zoom(self.zoom / 1.25)
            else:
                self.set_speed_index(max(0, self.speed_index - 1))
        elif key == Qt.Key.Key_0 and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.reset_view()
        elif key == Qt.Key.Key_H:
            self.focus_selected_entity()
        elif key == Qt.Key.Key_W:
            self.emit_selected_wave()
        elif key == Qt.Key.Key_A:
            self.accelerate_selected()
        elif key == Qt.Key.Key_D:
            self.decelerate_selected()
        elif key == Qt.Key.Key_Q:
            self.rotate_selected(-1)
        elif key == Qt.Key.Key_E:
            self.rotate_selected(1)
        elif key == Qt.Key.Key_B:
            self.world.balance_entity(entity)
            self.refresh_all()
        elif key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
            self.apply_motivation()
        elif key == Qt.Key.Key_Left:
            self.world.apply_direct_push(entity, -1, 0)
            self.refresh_all()
        elif key == Qt.Key.Key_Right:
            self.world.apply_direct_push(entity, 1, 0)
            self.refresh_all()
        elif key == Qt.Key.Key_Up:
            self.world.apply_direct_push(entity, 0, -1)
            self.refresh_all()
        elif key == Qt.Key.Key_Down:
            self.world.apply_direct_push(entity, 0, 1)
            self.refresh_all()

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.last_time = perf_counter()
        self.refresh_all()

    def show_shortcuts_dialog(self) -> None:
        text = (
            "Navigation\n"
            "Tab: select next entity\n"
            "1-8: select active control point\n"
            "[ / ]: previous / next control point\n"
            "Left click: select formation, entity, or control point; empty space pulses\n"
            "Ctrl+Left click: add balanced charge pulse\n"
            "Right click: emit wave at cell\n\n"
            "Simulation\n"
            "Space: run / pause\n"
            "N or .: advance one tick\n"
            "+ / -: change simulation speed\n"
            "Mouse wheel or Ctrl +/-: zoom in / out\n"
            "Middle drag or Shift+Left drag: pan across the continuous map\n"
            "Ctrl+0: reset the active space view\n"
            "H or Focus button: center selected entity or formation\n"
            "World-space map click/drag: jump camera inside the active window\n"
            "R: reseed world\n"
            "F11: fullscreen\n"
            "F9 or Panel button: show / hide side panel\n"
            "Esc: close\n\n"
            "Selected Control Point\n"
            "W: emit wave\n"
            "A: accelerate\n"
            "D: decelerate\n"
            "Q / E: rotate phase\n\n"
            "Selected Entity\n"
            "Arrow keys: push entity\n"
            "B: balance entity\n"
            "Enter: apply selected motivation\n"
            "V: cycle view mode\n"
            "L: show / hide labels"
        )
        QMessageBox.information(self, "Causal Grid Shortcuts", text)

    def toggle_side_panel(self) -> None:
        if self.side_panel is None:
            return
        self.side_panel_visible = not self.side_panel_visible
        self.side_panel.setVisible(self.side_panel_visible)
        if self.side_panel_visible and self.splitter is not None:
            self.splitter.setSizes((1200, 430))
        self.grid_view.update()

    def step_once(self) -> None:
        self.world.step(1)
        self._remember_selection()
        self.refresh_all()

    def reseed(self) -> None:
        self.world.reseed()
        self._clear_selection()
        self.sim_accumulator = 0.0
        self.stream_remainder_x = 0.0
        self.stream_remainder_y = 0.0
        self.reset_view(refresh=False)
        self.refresh_all()

    def load_neighbor_region(self, chunk_dx: int, chunk_dy: int) -> None:
        self.world.load_region(chunk_dx, chunk_dy)
        self._clear_selection()
        self.sim_accumulator = 0.0
        self.reset_view(refresh=False)
        self.refresh_all()

    def _clear_selection(self) -> None:
        self.selected_world_index = 0
        self.selected_world_anchor = None
        self.selected_entity_index = 0
        self.selected_anchor = None
        self.selected_control_index = 0

    def set_selected_world(self, index: int) -> None:
        if not self.world.worlds:
            return
        self.selected_world_index = max(0, min(index, len(self.world.worlds) - 1))
        self.selected_world_anchor = self.world.worlds[self.selected_world_index].center
        self.refresh_all()

    def set_selected_world_region(self, region: WorldRegion) -> None:
        for index, candidate in enumerate(self.world.worlds):
            if candidate is region:
                self.set_selected_world(index)
                return

    def set_selected_entity(self, index: int) -> None:
        if not self.world.entities:
            return
        self.selected_entity_index = max(0, min(index, len(self.world.entities) - 1))
        self.selected_anchor = self.world.entities[self.selected_entity_index].center
        self.selected_control_index = 0
        self.refresh_all()

    def set_selected_control(self, index: int) -> None:
        entity = self.selected_entity
        if entity is None or not entity.control_points:
            return
        self.selected_control_index = index % len(entity.control_points[:8])
        self.refresh_all()

    def set_view_mode(self, mode: str) -> None:
        if mode in VIEW_MODES:
            self.view_mode = mode
            self.refresh_all()

    def set_speed_index(self, index: int) -> None:
        self.speed_index = max(0, min(index, len(SPEEDS) - 1))
        self.speed_combo.setCurrentIndex(self.speed_index)
        self.refresh_all()

    def set_motivation_index(self, index: int) -> None:
        self.motivation_index = max(0, min(index, len(MOTIVATIONS) - 1))

    def emit_selected_wave(self) -> None:
        point = self.selected_control_point
        if point is not None:
            self.world.emit_wave(point.x, point.y, 1.0)
            self.refresh_all()

    def accelerate_selected(self) -> None:
        point = self.selected_control_point
        if point is not None:
            self.world.accelerate_control_point(point.x, point.y, 1.0, delay=2)
            self.refresh_all()

    def decelerate_selected(self) -> None:
        point = self.selected_control_point
        if point is not None:
            self.world.decelerate_control_point(point.x, point.y, 0.8, delay=2)
            self.refresh_all()

    def rotate_selected(self, amount: int) -> None:
        point = self.selected_control_point
        if point is not None:
            self.world.rotate_control_point(point.x, point.y, amount)
            self.refresh_all()

    def apply_motivation(self) -> None:
        self.world.apply_motivation(self.selected_entity, MOTIVATIONS[self.motivation_index])
        self.refresh_all()

    def reset_view(self, refresh: bool = True) -> None:
        self.zoom = 1.0
        self.camera_center_x = self.world.width / 2.0
        self.camera_center_y = self.world.height / 2.0
        self.stream_remainder_x = 0.0
        self.stream_remainder_y = 0.0
        self._clamp_camera()
        if refresh:
            self.refresh_all()

    def focus_selected_entity(self) -> None:
        entity = self.selected_entity
        if entity is None:
            self.focus_selected_world()
            return
        xs = [x for x, _ in entity.cells]
        ys = [y for _, y in entity.cells]
        span_x = max(xs) - min(xs) + 1
        span_y = max(ys) - min(ys) + 1
        target_zoom = min(
            self.max_zoom,
            max(
                2.0,
                min(self.world.width / max(10, span_x + 8), self.world.height / max(8, span_y + 8)),
            ),
        )
        self.zoom = target_zoom
        self.camera_center_x = entity.center[0]
        self.camera_center_y = entity.center[1]
        self._clamp_camera()
        self.refresh_all()

    def focus_selected_world(self) -> None:
        region = self.selected_world
        if region is None:
            return
        min_x, min_y, max_x, max_y = region.bounds
        span_x = max_x - min_x + 1
        span_y = max_y - min_y + 1
        self.zoom = min(
            self.max_zoom,
            max(
                1.4,
                min(self.world.width / max(12, span_x + 10), self.world.height / max(10, span_y + 10)),
            ),
        )
        self.camera_center_x = region.center[0]
        self.camera_center_y = region.center[1]
        self._clamp_camera()
        self.refresh_all()

    def set_zoom(self, zoom: float, refresh: bool = True) -> None:
        self.zoom = max(self.min_zoom, min(self.max_zoom, zoom))
        self._clamp_camera()
        if refresh:
            self.refresh_all()

    def zoom_at(self, point: QPointF, grid_rect: QRectF, factor: float) -> None:
        if not grid_rect.contains(point):
            self.set_zoom(self.zoom * factor)
            return
        x0, y0, x1, y1 = self.visible_bounds()
        norm_x = (point.x() - grid_rect.x()) / grid_rect.width()
        norm_y = (point.y() - grid_rect.y()) / grid_rect.height()
        anchor_x = x0 + norm_x * (x1 - x0)
        anchor_y = y0 + norm_y * (y1 - y0)
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * factor))
        visible_width = self.world.width / new_zoom
        visible_height = self.world.height / new_zoom
        self.zoom = new_zoom
        self.camera_center_x = anchor_x - (norm_x - 0.5) * visible_width
        self.camera_center_y = anchor_y - (norm_y - 0.5) * visible_height
        self._clamp_camera()
        self.refresh_all()

    def pan_camera(self, dx: float, dy: float) -> None:
        if 0.98 <= self.zoom <= 1.05:
            self.stream_remainder_x += dx
            self.stream_remainder_y += dy
            shifted = False
            while self.stream_remainder_x >= self.world.chunk_size:
                self.world.shift_window(1, 0)
                self.stream_remainder_x -= self.world.chunk_size
                shifted = True
            while self.stream_remainder_x <= -self.world.chunk_size:
                self.world.shift_window(-1, 0)
                self.stream_remainder_x += self.world.chunk_size
                shifted = True
            while self.stream_remainder_y >= self.world.chunk_size:
                self.world.shift_window(0, 1)
                self.stream_remainder_y -= self.world.chunk_size
                shifted = True
            while self.stream_remainder_y <= -self.world.chunk_size:
                self.world.shift_window(0, -1)
                self.stream_remainder_y += self.world.chunk_size
                shifted = True
            if shifted:
                self._clear_selection()
            self.camera_center_x = self.world.width / 2.0
            self.camera_center_y = self.world.height / 2.0
            self.refresh_all()
            return
        self.camera_center_x += dx
        self.camera_center_y += dy
        self._clamp_camera()
        self.refresh_all()

    def set_camera_center(self, x: float, y: float) -> None:
        self.camera_center_x = x
        self.camera_center_y = y
        self._clamp_camera()
        self.refresh_all()

    def _clamp_camera(self) -> None:
        visible_width = self.world.width / self.zoom
        visible_height = self.world.height / self.zoom
        shifted = self._stream_world_window(visible_width, visible_height)
        if shifted:
            self._clear_selection()
        if visible_width < self.world.width:
            half = visible_width / 2.0
            self.camera_center_x = max(half, min(self.world.width - half, self.camera_center_x))
        if visible_height < self.world.height:
            half = visible_height / 2.0
            self.camera_center_y = max(half, min(self.world.height - half, self.camera_center_y))

    def _stream_world_window(self, visible_width: float, visible_height: float) -> bool:
        shifted = False
        if visible_width >= self.world.width:
            center_x = self.world.width / 2.0
            while self.camera_center_x < center_x - self.world.chunk_size:
                self.world.shift_window(-1, 0)
                self.camera_center_x += self.world.chunk_size
                shifted = True
            while self.camera_center_x > center_x + self.world.chunk_size:
                self.world.shift_window(1, 0)
                self.camera_center_x -= self.world.chunk_size
                shifted = True
        else:
            margin_x = max(visible_width * 0.5, self.world.chunk_size * 2.0)
            while self.camera_center_x < margin_x:
                self.world.shift_window(-1, 0)
                self.camera_center_x += self.world.chunk_size
                shifted = True
            while self.camera_center_x > self.world.width - margin_x:
                self.world.shift_window(1, 0)
                self.camera_center_x -= self.world.chunk_size
                shifted = True

        if visible_height >= self.world.height:
            center_y = self.world.height / 2.0
            while self.camera_center_y < center_y - self.world.chunk_size:
                self.world.shift_window(0, -1)
                self.camera_center_y += self.world.chunk_size
                shifted = True
            while self.camera_center_y > center_y + self.world.chunk_size:
                self.world.shift_window(0, 1)
                self.camera_center_y -= self.world.chunk_size
                shifted = True
        else:
            margin_y = max(visible_height * 0.5, self.world.chunk_size * 2.0)
            while self.camera_center_y < margin_y:
                self.world.shift_window(0, -1)
                self.camera_center_y += self.world.chunk_size
                shifted = True
            while self.camera_center_y > self.world.height - margin_y:
                self.world.shift_window(0, 1)
                self.camera_center_y -= self.world.chunk_size
                shifted = True
        return shifted

    def visible_bounds(self) -> tuple[float, float, float, float]:
        visible_width = self.world.width / self.zoom
        visible_height = self.world.height / self.zoom
        x0 = self.camera_center_x - visible_width / 2.0
        y0 = self.camera_center_y - visible_height / 2.0
        x1 = x0 + visible_width
        y1 = y0 + visible_height
        return x0, y0, x1, y1

    def _remember_selection(self) -> None:
        entity = self.selected_entity
        if entity is not None:
            self.selected_anchor = entity.center
        region = self.selected_world
        if region is not None:
            self.selected_world_anchor = region.center
        self._clamp_selected_control()

    def _clamp_selected_control(self) -> None:
        entity = self.selected_entity
        if entity is None or not entity.control_points:
            self.selected_control_index = 0
            return
        self.selected_control_index %= min(8, len(entity.control_points))

    def control_index_at_cell(self, x: int, y: int) -> int | None:
        entity = self.selected_entity
        if entity is None:
            return None
        best_index: int | None = None
        best_distance = 10**9
        for index, point in enumerate(entity.control_points[:8]):
            distance = (point.x - x) ** 2 + (point.y - y) ** 2
            if distance <= 4 and distance < best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def grid_rect(self, outer) -> QRectF:
        outer_rect = QRectF(outer)
        aspect = self.world.width / self.world.height
        width = outer_rect.width()
        height = width / aspect
        if height > outer_rect.height():
            height = outer_rect.height()
            width = height * aspect
        x = outer_rect.x() + (outer_rect.width() - width) / 2.0
        y = outer_rect.y() + (outer_rect.height() - height) / 2.0
        return QRectF(x, y, width, height)

    def grid_source_rect(self) -> QRectF:
        if self.zoom < 1.0:
            return QRectF(0.0, 0.0, float(self.world.width), float(self.world.height))
        x0, y0, x1, y1 = self.visible_bounds()
        return QRectF(x0, y0, x1 - x0, y1 - y0)

    def point_to_cell(self, point: QPointF, grid_rect: QRectF) -> tuple[int, int] | None:
        if not grid_rect.contains(point):
            return None
        x0, y0, x1, y1 = self.visible_bounds()
        x = int(x0 + (point.x() - grid_rect.x()) / grid_rect.width() * (x1 - x0))
        y = int(y0 + (point.y() - grid_rect.y()) / grid_rect.height() * (y1 - y0))
        if 0 <= x < self.world.width and 0 <= y < self.world.height:
            return x, y
        return None

    def cell_to_point(self, x: int, y: int, grid_rect: QRectF) -> QPointF:
        x0, y0, x1, y1 = self.visible_bounds()
        return QPointF(
            grid_rect.x() + ((x - x0) / (x1 - x0)) * grid_rect.width(),
            grid_rect.y() + ((y - y0) / (y1 - y0)) * grid_rect.height(),
        )

    def cell_to_center(self, x: int, y: int, grid_rect: QRectF) -> QPointF:
        return self.cell_to_point(x + 0.5, y + 0.5, grid_rect)

    def map_rect(self, outer) -> QRectF:
        outer_rect = QRectF(outer).adjusted(8, 8, -8, -8)
        aspect = self.world.width / self.world.height
        width = outer_rect.width()
        height = width / aspect
        if height > outer_rect.height():
            height = outer_rect.height()
            width = height * aspect
        x = outer_rect.x() + (outer_rect.width() - width) / 2.0
        y = outer_rect.y() + (outer_rect.height() - height) / 2.0
        return QRectF(x, y, width, height)

    def map_point_to_cell(self, point: QPointF, map_rect: QRectF) -> tuple[int, int] | None:
        if not map_rect.contains(point):
            return None
        x = int((point.x() - map_rect.x()) / map_rect.width() * self.world.width)
        y = int((point.y() - map_rect.y()) / map_rect.height() * self.world.height)
        if 0 <= x < self.world.width and 0 <= y < self.world.height:
            return x, y
        return None

    def map_cell_to_point(self, x: float, y: float, map_rect: QRectF) -> QPointF:
        return QPointF(
            map_rect.x() + (x / self.world.width) * map_rect.width(),
            map_rect.y() + (y / self.world.height) * map_rect.height(),
        )

    def grid_image(self, allow_overview: bool = True) -> QImage:
        rgb = self.grid_rgb(allow_overview=allow_overview)
        rgb = np.ascontiguousarray(rgb)
        height, width, _channels = rgb.shape
        return QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()

    def grid_rgb(self, allow_overview: bool = True) -> np.ndarray:
        if allow_overview and self.zoom < 1.0:
            return self._overview_rgb()
        return self._local_grid_rgb()

    def _local_grid_rgb(self) -> np.ndarray:
        charge = self.world.s
        capacity = self.world.c
        phase = self.world.p % self.world.phase_count
        dim = (0.34 + 0.66 * np.clip(capacity / 10.0, 0.0, 1.0))[..., None]

        if self.view_mode == "capacity":
            rgb = self._capacity_rgb(capacity)
        elif self.view_mode == "substrate":
            rgb = self._capacity_rgb(self.world.substrate)
        elif self.view_mode == "phase":
            rgb = self.phase_palette[phase] * dim
        elif self.view_mode == "waves":
            rgb = self._waves_rgb()
        elif self.view_mode == "control":
            rgb = self._control_memory_rgb()
        elif self.view_mode == "chunks":
            rgb = self._chunks_rgb()
        else:
            charge_rgb = self._charge_rgb(charge, dim)
            if self.view_mode == "charge":
                rgb = charge_rgb
            else:
                phase_rgb = self.phase_palette[phase] * dim
                rgb = charge_rgb * 0.72 + phase_rgb * 0.28
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def _overview_rgb(self) -> np.ndarray:
        x0, y0, x1, y1 = self.visible_bounds()
        step_x = (x1 - x0) / self.world.width
        step_y = (y1 - y0) / self.world.height
        substrate, capacity, charge, phase = self._aggregate_global_overview(x0, y0, x1, y1)
        rgb = self._fields_rgb(charge, capacity, phase, substrate)
        local_fields = self._aggregate_local_overview(x0, y0, x1, y1)
        if local_fields is not None:
            local_rgb = self._fields_rgb(
                local_fields["charge"],
                local_fields["capacity"],
                local_fields["phase"],
                local_fields["substrate"],
                local_fields["waves"],
                local_fields["control"],
            )
            rgb = rgb * (1.0 - local_fields["coverage"][..., None]) + local_rgb * local_fields["coverage"][..., None]
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def _aggregate_global_overview(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (
            int(self.world.world_seed),
            int(self.world.phase_count),
            int(self.world.width),
            int(self.world.height),
            round(self.world.origin_x + x0, 3),
            round(self.world.origin_y + y0, 3),
            round(self.world.origin_x + x1, 3),
            round(self.world.origin_y + y1, 3),
        )
        if key == self._overview_cache_key and self._overview_cache_fields is not None:
            return self._overview_cache_fields

        step_x = (x1 - x0) / self.world.width
        step_y = (y1 - y0) / self.world.height
        samples = max(1, min(2, int(np.ceil(max(step_x, step_y)))))
        xs = np.linspace(x0, x1, self.world.width, endpoint=False) + step_x * 0.5
        ys = np.linspace(y0, y1, self.world.height, endpoint=False) + step_y * 0.5
        local_x, local_y = np.meshgrid(xs, ys)

        substrate_sum = np.zeros((self.world.height, self.world.width), dtype=np.float64)
        capacity_sum = np.zeros_like(substrate_sum)
        charge_sum = np.zeros_like(substrate_sum)
        phase_real = np.zeros_like(substrate_sum)
        phase_imag = np.zeros_like(substrate_sum)
        sample_count = float(samples * samples)

        offsets = (np.arange(samples, dtype=np.float64) + 0.5) / samples - 0.5
        feature_sample_used = False
        for oy in offsets:
            for ox in offsets:
                gx = self.world.origin_x + local_x + ox * step_x
                gy = self.world.origin_y + local_y + oy * step_y
                substrate, capacity, charge, phase = self.world.sample_global_fields(
                    gx,
                    gy,
                    include_features=not feature_sample_used,
                )
                feature_sample_used = True
                substrate_sum += substrate
                capacity_sum += capacity
                charge_sum += charge
                angle = 2.0 * np.pi * (phase % self.world.phase_count) / self.world.phase_count
                phase_real += np.cos(angle)
                phase_imag += np.sin(angle)

        phase_angle = np.mod(np.arctan2(phase_imag, phase_real), 2.0 * np.pi)
        phase = np.rint(phase_angle / (2.0 * np.pi) * self.world.phase_count).astype(np.int16)
        self._overview_cache_key = key
        self._overview_cache_fields = (
            substrate_sum / sample_count,
            capacity_sum / sample_count,
            charge_sum / sample_count,
            phase % self.world.phase_count,
        )
        return self._overview_cache_fields

    def _aggregate_local_overview(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
    ) -> dict[str, np.ndarray] | None:
        x_edges = np.linspace(x0, x1, self.world.width + 1)
        y_edges = np.linspace(y0, y1, self.world.height + 1)
        x_start = np.floor(x_edges[:-1]).astype(np.intp)
        x_end = np.ceil(x_edges[1:]).astype(np.intp)
        y_start = np.floor(y_edges[:-1]).astype(np.intp)
        y_end = np.ceil(y_edges[1:]).astype(np.intp)

        x_start = np.clip(x_start, 0, self.world.width)
        x_end = np.clip(x_end, 0, self.world.width)
        y_start = np.clip(y_start, 0, self.world.height)
        y_end = np.clip(y_end, 0, self.world.height)
        count_x = np.maximum(0, x_end - x_start)
        count_y = np.maximum(0, y_end - y_start)
        counts = count_y[:, None] * count_x[None, :]
        if not np.any(counts):
            return None

        expected = max(1.0, ((x1 - x0) / self.world.width) * ((y1 - y0) / self.world.height))
        coverage = np.clip(counts.astype(np.float64) / expected, 0.0, 1.0)
        return {
            "charge": self._rect_mean(self.world.s, x_start, x_end, y_start, y_end, counts),
            "capacity": self._rect_mean(self.world.c, x_start, x_end, y_start, y_end, counts),
            "substrate": self._rect_mean(self.world.substrate, x_start, x_end, y_start, y_end, counts),
            "waves": self._rect_mean(self.world.wave_magnitude, x_start, x_end, y_start, y_end, counts),
            "control": self._rect_mean(self.world.control_memory, x_start, x_end, y_start, y_end, counts),
            "phase": self._rect_phase(x_start, x_end, y_start, y_end, counts),
            "coverage": coverage,
        }

    def _rect_mean(
        self,
        values: np.ndarray,
        x_start: np.ndarray,
        x_end: np.ndarray,
        y_start: np.ndarray,
        y_end: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        integral = np.pad(np.cumsum(np.cumsum(values, axis=0), axis=1), ((1, 0), (1, 0)))
        total = (
            integral[y_end[:, None], x_end[None, :]]
            - integral[y_start[:, None], x_end[None, :]]
            - integral[y_end[:, None], x_start[None, :]]
            + integral[y_start[:, None], x_start[None, :]]
        )
        return np.divide(total, counts, out=np.zeros_like(total, dtype=np.float64), where=counts > 0)

    def _rect_phase(
        self,
        x_start: np.ndarray,
        x_end: np.ndarray,
        y_start: np.ndarray,
        y_end: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        angle = 2.0 * np.pi * (self.world.p % self.world.phase_count) / self.world.phase_count
        real = self._rect_mean(np.cos(angle), x_start, x_end, y_start, y_end, counts)
        imag = self._rect_mean(np.sin(angle), x_start, x_end, y_start, y_end, counts)
        phase_angle = np.mod(np.arctan2(imag, real), 2.0 * np.pi)
        return np.rint(phase_angle / (2.0 * np.pi) * self.world.phase_count).astype(np.int16) % self.world.phase_count

    def _fields_rgb(
        self,
        charge: np.ndarray,
        capacity: np.ndarray,
        phase: np.ndarray,
        substrate: np.ndarray,
        wave_magnitude: np.ndarray | None = None,
        control_memory: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.view_mode == "capacity":
            rgb = self._capacity_rgb(capacity)
        elif self.view_mode == "substrate":
            rgb = self._capacity_rgb(substrate)
        elif self.view_mode == "phase":
            dim = (0.30 + 0.70 * np.clip(capacity / 10.0, 0.0, 1.0))[..., None]
            rgb = self.phase_palette[phase % self.world.phase_count] * dim
        elif self.view_mode == "waves":
            rgb = self._waves_rgb(wave_magnitude) if wave_magnitude is not None else self._capacity_rgb(substrate)
        elif self.view_mode == "control":
            rgb = self._control_memory_rgb(control_memory) if control_memory is not None else self._capacity_rgb(substrate)
        elif self.view_mode == "chunks":
            rgb = self._capacity_rgb(substrate)
        else:
            dim = (0.30 + 0.70 * np.clip(capacity / 10.0, 0.0, 1.0))[..., None]
            charge_rgb = self._charge_rgb(charge, dim)
            if self.view_mode == "charge":
                rgb = charge_rgb
            else:
                phase_rgb = self.phase_palette[phase % self.world.phase_count] * dim
                rgb = charge_rgb * 0.58 + phase_rgb * 0.24 + self._capacity_rgb(substrate) * 0.18
        return rgb

    def _charge_rgb(self, charge: np.ndarray, dim: np.ndarray) -> np.ndarray:
        neutral = np.array((21.0, 25.0, 31.0))
        positive = np.array((252.0, 113.0, 76.0))
        negative = np.array((68.0, 157.0, 255.0))
        t = np.clip(np.abs(charge) / 3.0, 0.0, 1.0)[..., None]
        target = np.where((charge >= 0.0)[..., None], positive, negative)
        return (neutral + (target - neutral) * t) * dim

    def _capacity_rgb(self, capacity: np.ndarray) -> np.ndarray:
        low = np.array((20.0, 22.0, 27.0))
        mid = np.array((58.0, 194.0, 154.0))
        high = np.array((244.0, 209.0, 93.0))
        t = np.clip(capacity / 10.0, 0.0, 1.0)
        rgb = np.empty((*capacity.shape, 3), dtype=np.float64)
        lower = t < 0.72
        lower_t = np.divide(t, 0.72, out=np.zeros_like(t), where=lower)
        upper_t = np.clip((t - 0.72) / 0.28, 0.0, 1.0)
        rgb[lower] = low + (mid - low) * lower_t[lower, None]
        rgb[~lower] = mid + (high - mid) * upper_t[~lower, None]
        return rgb

    def _waves_rgb(self, wave_magnitude: np.ndarray | None = None) -> np.ndarray:
        values = self.world.wave_magnitude if wave_magnitude is None else wave_magnitude
        base = np.zeros((*values.shape, 3), dtype=np.float64)
        mag = np.clip(values / 1.2, 0.0, 1.0)
        base[..., 0] = 30.0 + 225.0 * mag
        base[..., 1] = 34.0 + 202.0 * mag
        base[..., 2] = 44.0 + 110.0 * mag
        return base

    def _control_memory_rgb(self, control_memory: np.ndarray | None = None) -> np.ndarray:
        values = self.world.control_memory if control_memory is None else control_memory
        base = np.zeros((*values.shape, 3), dtype=np.float64)
        memory = np.clip(values, 0.0, 1.0)
        base[..., 0] = 24.0 + 190.0 * memory
        base[..., 1] = 28.0 + 220.0 * memory
        base[..., 2] = 34.0 + 90.0 * memory
        return base

    def _chunks_rgb(self) -> np.ndarray:
        base = np.zeros((*self.world.c.shape, 3), dtype=np.float64)
        base[..., :] = np.array((13.0, 16.0, 21.0))
        for cy in range(self.world.chunk_rows):
            y0 = cy * self.world.chunk_size
            y1 = min(self.world.height, y0 + self.world.chunk_size)
            for cx in range(self.world.chunk_cols):
                x0 = cx * self.world.chunk_size
                x1 = min(self.world.width, x0 + self.world.chunk_size)
                activity = min(1.0, float(self.world.chunk_activity[cy, cx]))
                if self.world.simulated_chunks[cy, cx]:
                    color = np.array((44.0 + 170.0 * activity, 86.0 + 138.0 * activity, 95.0))
                else:
                    color = np.array((22.0, 25.0, 31.0))
                base[y0:y1, x0:x1] = color
        return base

    def _build_phase_palette(self, phase_count: int) -> np.ndarray:
        colors = []
        for phase in range(phase_count):
            hue = phase / phase_count
            sector = int(hue * 6.0)
            fraction = hue * 6.0 - sector
            value = 242.0
            chroma = value * 0.62
            x_val = chroma * (1.0 - abs(fraction % 2.0 - 1.0))
            if sector == 0:
                color = (chroma, x_val, 0.0)
            elif sector == 1:
                color = (x_val, chroma, 0.0)
            elif sector == 2:
                color = (0.0, chroma, x_val)
            elif sector == 3:
                color = (0.0, x_val, chroma)
            elif sector == 4:
                color = (x_val, 0.0, chroma)
            else:
                color = (chroma, 0.0, x_val)
            offset = value - chroma
            colors.append(tuple(channel + offset for channel in color))
        return np.array(colors, dtype=np.float64)

    def control_color(self, kind: str) -> QColor:
        if kind == "sensor":
            return QColor(118, 202, 255)
        if kind == "driver":
            return QColor(255, 126, 86)
        if kind == "anchor":
            return QColor(255, 226, 108)
        if kind == "stable":
            return QColor(124, 224, 171)
        return QColor(208, 176, 255)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = CausalGridWindow()
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        window.show()
    else:
        window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
