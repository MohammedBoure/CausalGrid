"""PySide6 command interface for Causal Grid."""

from __future__ import annotations

import os
import sys
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QLineEdit,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .constants import GRID_HEIGHT, GRID_WIDTH, MOTIVATIONS
from .entities import ControlPoint, Entity
from .agent_control import AgentControlPlane
from .ai.gemini_adapter import GeminiAgentAdapter, GeminiConfig, GeminiHttpTransport
from .multiplayer import MultiplayerSession
from .world import World
from .worlds import WorldRegion


VIEW_MODES = ("composite", "charge", "capacity", "substrate", "phase", "waves", "control", "chunks")
SPEEDS = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 60.0)
AI_DEFINITIONS_FILE = "ai_players.local.json"
AI_TRACE_DIR = Path("analysis_outputs")
AI_TRACE_LAST_FILE = AI_TRACE_DIR / "ai_monitor_last.txt"
AI_TRACE_LOG_FILE = AI_TRACE_DIR / "ai_monitor_log.jsonl"
AI_TRACE_MEMORY_LIMIT = 80


@dataclass
class AgentRuntimeConfig:
    provider: str = "Local"
    model: str = "gemini-2.5-flash"
    api_key: str = ""
    goal: str = "Study the world, protect stable entities, and make cautious progress."
    auto_remote: bool = False
    remote_interval_seconds: float = 300.0


@dataclass
class AIDecisionTrace:
    tick: int = 0
    player_id: str = ""
    player_name: str = ""
    provider: str = ""
    model: str = ""
    goal: str = ""
    action_kind: str = ""
    control_id: str = ""
    target_label: str = ""
    target_type: str = ""
    target_position: str = ""
    target_local_x: int | None = None
    target_local_y: int | None = None
    rationale: str = ""
    expected_effect: str = ""
    result_ok: bool = False
    result_message: str = ""
    result_data: dict[str, object] = field(default_factory=dict)
    observation_summary: dict[str, object] = field(default_factory=dict)
    action_payload: dict[str, object] = field(default_factory=dict)
    model_output: str = ""
    events_before: tuple[str, ...] = ()
    events_after: tuple[str, ...] = ()


class GeminiRequestWorker(QObject):
    finished = Signal(str, object, object, str)

    def __init__(
        self,
        player_id: str,
        api_key: str,
        request_payload: dict[str, object],
        max_attempts: int = 3,
    ) -> None:
        super().__init__()
        self.player_id = player_id
        self.api_key = api_key
        self.request_payload = request_payload
        self.max_attempts = max(1, int(max_attempts))

    def run(self) -> None:
        errors: list[str] = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                output = GeminiHttpTransport(self.api_key).generate_action(self.request_payload)
                if errors:
                    if isinstance(output, str):
                        output = f"{output}\n\n_retry_note: succeeded after {attempt} attempts"
                self.finished.emit(self.player_id, self.request_payload, output, "")
                return
            except Exception as exc:  # pragma: no cover - depends on network/provider
                message = str(exc)
                errors.append(f"attempt {attempt}: {message}")
                if attempt >= self.max_attempts or not self._is_retryable(message):
                    self.finished.emit(self.player_id, self.request_payload, "", "\n".join(errors))
                    return
                sleep(self._retry_sleep_seconds(message, attempt))

    @staticmethod
    def _is_retryable(message: str) -> bool:
        text = message.lower()
        return (
            "http 503" in text
            or "unavailable" in text
            or "high demand" in text
            or "temporarily" in text
            or "http 429" in text and "please retry" in text
            or "timed out" in text
            or "timeout" in text
        )

    @staticmethod
    def _retry_sleep_seconds(message: str, attempt: int) -> float:
        delay = CausalGridWindow.retry_delay_seconds(message)
        if delay is not None:
            return min(45.0, max(1.0, delay))
        return min(12.0, 1.6 * attempt * attempt)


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
        if self.window.zoom < 1.0:
            self._draw_active_window_frame(painter, grid_rect)
        if self.window.show_flow_arrows:
            self._draw_flow_overlay(painter, grid_rect)
        self._draw_world_overlay(painter, grid_rect)
        self._draw_entity_overlay(painter, grid_rect)
        self._draw_probe_marker(painter, grid_rect)
        self._draw_ai_trace_overlay(painter, grid_rect)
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
        if event.button() == Qt.MouseButton.LeftButton and (
            self.window.probe_mode or event.modifiers() & Qt.KeyboardModifier.AltModifier
        ):
            self.window.set_probe_cell(x, y)
            return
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

    def _draw_flow_overlay(self, painter: QPainter, grid_rect: QRectF) -> None:
        x0, y0, x1, y1 = self.window.visible_bounds()
        sx0 = max(0, int(np.floor(x0)))
        sy0 = max(0, int(np.floor(y0)))
        sx1 = min(self.window.world.width, int(np.ceil(x1)))
        sy1 = min(self.window.world.height, int(np.ceil(y1)))
        if sx0 >= sx1 or sy0 >= sy1:
            return
        spacing = max(3, int(max(x1 - x0, y1 - y0) / 30.0))
        cell_w = grid_rect.width() / max(1.0, x1 - x0)
        cell_h = grid_rect.height() / max(1.0, y1 - y0)
        arrow_len = max(5.0, min(cell_w, cell_h) * min(3.2, spacing * 0.7))
        painter.setPen(QPen(QColor(255, 255, 245, 125), 1))
        for y in range(sy0, sy1, spacing):
            for x in range(sx0, sx1, spacing):
                vx = float(self.window.world.flow_x[y, x])
                vy = float(self.window.world.flow_y[y, x])
                mag = float(np.hypot(vx, vy))
                if mag < 0.004:
                    continue
                center = self.window.cell_to_center(x, y, grid_rect)
                dx = vx / mag * arrow_len
                dy = vy / mag * arrow_len
                end = QPointF(center.x() + dx, center.y() + dy)
                painter.drawLine(center, end)
                painter.drawEllipse(end, 1.6, 1.6)

    def _draw_probe_marker(self, painter: QPainter, grid_rect: QRectF) -> None:
        if self.window.probe_cell is None:
            return
        x, y = self.window.probe_cell
        top_left = self.window.cell_to_point(x, y, grid_rect)
        bottom_right = self.window.cell_to_point(x + 1, y + 1, grid_rect)
        rect = QRectF(top_left, bottom_right).adjusted(-2, -2, 2, 2)
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)

    def _draw_ai_trace_overlay(self, painter: QPainter, grid_rect: QRectF) -> None:
        player = self.window.session.players.get(self.window.active_session_player_id)
        if player is not None:
            local_x, local_y = self.window.session.local_cell(player)
            center = self.window.cell_to_center(local_x, local_y, grid_rect)
            painter.setBrush(QColor(255, 255, 255, 215))
            painter.setPen(QPen(QColor(8, 10, 14), 2))
            painter.drawEllipse(center, 7, 7)
            if self.window.show_labels:
                painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(QRectF(center.x() + 9, center.y() - 10, 90, 20), Qt.AlignmentFlag.AlignLeft, player.player_id)

        trace = self.window._selected_ai_trace()
        if (
            trace is None
            or trace.player_id != self.window.active_session_player_id
            or trace.target_local_x is None
            or trace.target_local_y is None
        ):
            return
        center = self.window.cell_to_center(trace.target_local_x, trace.target_local_y, grid_rect)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 238, 128, 235), 3))
        painter.drawEllipse(center, 13, 13)
        painter.drawLine(QPointF(center.x() - 18, center.y()), QPointF(center.x() - 7, center.y()))
        painter.drawLine(QPointF(center.x() + 7, center.y()), QPointF(center.x() + 18, center.y()))
        painter.drawLine(QPointF(center.x(), center.y() - 18), QPointF(center.x(), center.y() - 7))
        painter.drawLine(QPointF(center.x(), center.y() + 7), QPointF(center.x(), center.y() + 18))
        if self.window.show_labels:
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.drawText(QRectF(center.x() + 16, center.y() + 4, 120, 20), Qt.AlignmentFlag.AlignLeft, trace.action_kind)

    def _draw_active_window_frame(self, painter: QPainter, grid_rect: QRectF) -> None:
        x0, y0, x1, y1 = self.window.visible_bounds()
        left = grid_rect.x() + ((0.0 - x0) / (x1 - x0)) * grid_rect.width()
        top = grid_rect.y() + ((0.0 - y0) / (y1 - y0)) * grid_rect.height()
        right = grid_rect.x() + ((self.window.world.width - x0) / (x1 - x0)) * grid_rect.width()
        bottom = grid_rect.y() + ((self.window.world.height - y0) / (y1 - y0)) * grid_rect.height()
        rect = QRectF(QPointF(left, top), QPointF(right, bottom)).intersected(grid_rect)
        if rect.width() <= 2.0 or rect.height() <= 2.0:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 238, 128, 190), 2))
        painter.drawRect(rect)
        painter.setPen(QPen(QColor(9, 11, 15, 170), 1))
        painter.drawRect(rect.adjusted(2, 2, -2, -2))

    def _draw_entity_overlay(self, painter: QPainter, grid_rect: QRectF) -> None:
        if self.window.show_all_entities:
            for index, entity in enumerate(self.window.world.entities[:32]):
                if entity is self.window.selected_entity:
                    continue
                self._draw_entity_box(painter, grid_rect, entity, QColor(*entity.accent, 150), 1, str(index + 1))

        entity = self.window.selected_entity
        if entity is None:
            return
        self._draw_entity_cells(painter, grid_rect, entity)
        self._draw_entity_box(
            painter,
            grid_rect,
            entity,
            QColor(*entity.accent),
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
        painter.setBrush(QColor(*entity.accent, 38))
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
            painter.setPen(QPen(QColor(*entity.accent), 2))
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
        self.session = MultiplayerSession(seed=self._new_seed(), width=GRID_WIDTH, height=GRID_HEIGHT)
        self.session.add_player("human", "Human", GRID_WIDTH // 2, GRID_HEIGHT // 2)
        self.agent_control = AgentControlPlane(self.session)
        self.agent_ids: list[str] = []
        self.agent_configs: dict[str, AgentRuntimeConfig] = {}
        self.agent_last_results: dict[str, str] = {}
        self.ai_decision_traces: list[AIDecisionTrace] = []
        self.visible_ai_trace_indices: list[int] = []
        self.selected_ai_trace_index: int | None = None
        self.ai_trace_dropped_count = 0
        self.ai_trace_detail_key: tuple[int | None, int] | None = None
        self.ai_trace_detail_text = ""
        self.ai_pending_requests: set[str] = set()
        self.ai_pending_contexts: dict[str, dict[str, object]] = {}
        self.gemini_threads: dict[str, QThread] = {}
        self.gemini_workers: dict[str, GeminiRequestWorker] = {}
        self.ai_remote_cooldowns: dict[str, float] = {}
        self.ai_remote_last_start: dict[str, float] = {}
        self.ai_definition_status = ""
        self.active_session_player_id = "human"
        self.ai_auto_enabled = False
        self._last_ai_tick = -1
        self.world = self._session_world_for("human")
        self.phase_palette = self._build_phase_palette(self.world.phase_count)
        self.paused = True
        self.view_mode = "composite"
        self.speed_index = len(SPEEDS) - 1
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
        self.show_flow_arrows = False
        self.show_emergence_glow = False
        self.probe_mode = False
        self.probe_cell: tuple[int, int] | None = None
        self.probe_history: list[dict[str, float | int | str]] = []
        self._last_probe_tick = -1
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
        self.entity_table = QTableWidget(0, 8)
        self.control_table = QTableWidget(0, 9)
        self.cell_table = QTableWidget(0, 4)
        self.goal_table = QTableWidget(0, 5)
        self.event_table = QTableWidget(0, 5)
        self.agent_table = QTableWidget(0, 12)
        self.ai_trace_table = QTableWidget(0, 8)
        self.detail_label = QLabel()
        self.world_label = QLabel()
        self.probe_label = QLabel()
        self.session_label = QLabel()
        self.ai_log_label = QLabel()
        self.ai_trace_detail = QPlainTextEdit()
        self.view_combo = QComboBox()
        self.speed_combo = QComboBox()
        self.motivation_combo = QComboBox()
        self.space_width_spin = QSpinBox()
        self.space_height_spin = QSpinBox()
        self.space_seed_spin = QSpinBox()
        self.ai_name_input = QLineEdit()
        self.ai_provider_combo = QComboBox()
        self.ai_trace_filter_combo = QComboBox()
        self.ai_trace_limit_spin = QSpinBox()
        self.ai_model_input = QLineEdit()
        self.ai_key_input = QLineEdit()
        self.ai_goal_input = QLineEdit()
        self.ai_x_spin = QSpinBox()
        self.ai_y_spin = QSpinBox()
        self.pause_button = QPushButton()
        self.probe_button = QPushButton()
        self.flow_button = QPushButton()
        self.glow_button = QPushButton()
        self.ai_auto_button = QPushButton()

        self._build_ui()
        self._enable_copyable_ui_text()
        self._install_table_copy_support()
        self.load_predefined_ai_players()
        self.refresh_all()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    def _new_seed(self) -> int:
        return int(np.random.default_rng().integers(0, 2**31 - 1))

    def _session_world_for(self, player_id: str) -> World:
        player = self.session.players[player_id]
        return self.session._ensure_window(player.window_origin).world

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

    def _enable_copyable_ui_text(self) -> None:
        flags = Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        for label in self.findChildren(QLabel):
            label.setTextInteractionFlags(flags)
            label.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.ai_trace_detail.setTextInteractionFlags(flags)

    def _install_table_copy_support(self) -> None:
        for table in (
            self.world_table,
            self.entity_table,
            self.control_table,
            self.cell_table,
            self.goal_table,
            self.event_table,
            self.agent_table,
            self.ai_trace_table,
        ):
            table.installEventFilter(self)

    def eventFilter(self, source, event) -> bool:  # type: ignore[override]
        if isinstance(source, QTableWidget) and isinstance(event, QKeyEvent):
            if event.type() == QEvent.Type.KeyPress and event.matches(QKeySequence.StandardKey.Copy):
                self._copy_table_selection(source)
                return True
        return super().eventFilter(source, event)

    @staticmethod
    def _copy_table_selection(table: QTableWidget) -> None:
        indexes = table.selectedIndexes()
        if not indexes:
            return
        selected = {(index.row(), index.column()) for index in indexes}
        rows = sorted({row for row, _col in selected})
        cols = sorted({col for _row, col in selected})
        lines: list[str] = []
        for row in rows:
            values: list[str] = []
            for col in cols:
                if (row, col) not in selected:
                    values.append("")
                    continue
                item = table.item(row, col)
                values.append(item.text() if item is not None else "")
            lines.append("\t".join(values))
        QApplication.clipboard().setText("\n".join(lines))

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
        tabs.addTab(self._build_goals_tab(), "Goals")
        tabs.addTab(self._build_events_tab(), "Events")
        tabs.addTab(self._build_probe_tab(), "Probe")
        tabs.addTab(self._build_metrics_tab(), "Metrics")
        tabs.addTab(self._build_session_tab(), "Session")
        tabs.addTab(self._build_ai_monitor_tab(), "AI Monitor")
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

    def _build_goals_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_goal_box())
        return tab

    def _build_events_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_event_box())
        return tab

    def _build_probe_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_probe_box())
        return tab

    def _build_metrics_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._build_cell_box())
        return tab

    def _build_session_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self._build_runtime_box())
        layout.addWidget(self._build_agent_box(), 1)
        return tab

    def _build_ai_monitor_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        filter_row = QHBoxLayout()
        self.ai_trace_filter_combo.addItems(("All", "Errors", "Success", "Selected AI"))
        self.ai_trace_filter_combo.currentIndexChanged.connect(self._update_ai_trace_panel)
        self.ai_trace_limit_spin.setRange(10, 200)
        self.ai_trace_limit_spin.setValue(40)
        self.ai_trace_limit_spin.setSingleStep(10)
        self.ai_trace_limit_spin.valueChanged.connect(self._update_ai_trace_panel)
        filter_row.addWidget(QLabel("Show"))
        filter_row.addWidget(self.ai_trace_filter_combo, 1)
        filter_row.addWidget(QLabel("Rows"))
        filter_row.addWidget(self.ai_trace_limit_spin)
        layout.addLayout(filter_row)

        button_row = QHBoxLayout()
        view_actor_button = QPushButton("View Actor")
        view_actor_button.clicked.connect(self.view_selected_ai_trace_actor)
        focus_target_button = QPushButton("Focus Target")
        focus_target_button.clicked.connect(self.focus_selected_ai_trace_target)
        copy_detail_button = QPushButton("Copy Detail")
        copy_detail_button.clicked.connect(self.copy_selected_ai_trace_detail)
        copy_response_button = QPushButton("Copy Response")
        copy_response_button.clicked.connect(self.copy_selected_ai_model_output)
        copy_row_button = QPushButton("Copy Row")
        copy_row_button.clicked.connect(self.copy_selected_ai_trace_row)
        clear_button = QPushButton("Clear Trace")
        clear_button.clicked.connect(self.clear_ai_trace)
        button_row.addWidget(view_actor_button)
        button_row.addWidget(focus_target_button)
        button_row.addWidget(copy_detail_button)
        button_row.addWidget(copy_response_button)
        button_row.addWidget(copy_row_button)
        button_row.addWidget(clear_button)
        layout.addLayout(button_row)

        self.ai_trace_table.setHorizontalHeaderLabels(
            ("Tick", "AI", "Provider", "Action", "Target", "Result", "Goal", "Reason")
        )
        self.ai_trace_table.verticalHeader().setVisible(False)
        self.ai_trace_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.ai_trace_table.cellClicked.connect(lambda row, _col: self.select_ai_trace(row))
        layout.addWidget(self.ai_trace_table, 1)

        self.ai_trace_detail.setReadOnly(True)
        self.ai_trace_detail.setFont(QFont("Consolas", 9))
        self.ai_trace_detail.setMinimumHeight(220)
        layout.addWidget(self.ai_trace_detail, 1)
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
        self.probe_button.setText("Probe")
        self.probe_button.clicked.connect(self.toggle_probe_mode)
        self.flow_button.setText("Flows")
        self.flow_button.clicked.connect(self.toggle_flow_arrows)
        self.glow_button.setText("Glow")
        self.glow_button.clicked.connect(self.toggle_emergence_glow)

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
        grid.addWidget(self.glow_button, 3, 4)
        grid.addWidget(wave_button, 4, 0)
        grid.addWidget(accel_button, 4, 1)
        grid.addWidget(decel_button, 4, 2)
        grid.addWidget(self.probe_button, 4, 3)
        grid.addWidget(self.flow_button, 4, 4)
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
        self.entity_table.setColumnCount(10)
        self.entity_table.setHorizontalHeaderLabels(
            ("Sel", "ID", "Name", "State", "Kind", "Cells", "Stab", "Coh", "Plas", "Mem")
        )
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

    def _build_goal_box(self) -> QGroupBox:
        box = QGroupBox("Local Goals")
        layout = QVBoxLayout(box)
        self.goal_table.setHorizontalHeaderLabels(("Kind", "Goal", "Progress", "Target", "Status"))
        self.goal_table.verticalHeader().setVisible(False)
        self.goal_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.goal_table.cellClicked.connect(lambda row, _col: self.focus_goal(row))
        layout.addWidget(self.goal_table)
        return box

    def _build_event_box(self) -> QGroupBox:
        box = QGroupBox("Event Log")
        layout = QVBoxLayout(box)
        self.event_table.setHorizontalHeaderLabels(("Tick", "Kind", "Event", "Detail", "Place"))
        self.event_table.verticalHeader().setVisible(False)
        self.event_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.event_table.cellClicked.connect(lambda row, _col: self.focus_event(row))
        layout.addWidget(self.event_table)
        return box

    def _build_probe_box(self) -> QGroupBox:
        box = QGroupBox("Probe")
        layout = QVBoxLayout(box)
        self.probe_label.setFont(QFont("Consolas", 10))
        self.probe_label.setWordWrap(True)
        layout.addWidget(self.probe_label)
        return box

    def _build_cell_box(self) -> QGroupBox:
        box = QGroupBox("Selected Entity Cells")
        layout = QVBoxLayout(box)
        self.cell_table.setHorizontalHeaderLabels(("Metric", "Mean", "Min", "Max"))
        self.cell_table.verticalHeader().setVisible(False)
        layout.addWidget(self.cell_table)
        return box

    def _build_runtime_box(self) -> QGroupBox:
        box = QGroupBox("Runtime Space")
        grid = QGridLayout(box)
        self.space_width_spin.setRange(32, 2048)
        self.space_width_spin.setSingleStep(32)
        self.space_width_spin.setValue(self.world.width)
        self.space_height_spin.setRange(24, 1536)
        self.space_height_spin.setSingleStep(32)
        self.space_height_spin.setValue(self.world.height)
        self.space_seed_spin.setRange(0, 2**31 - 1)
        self.space_seed_spin.setValue(int(self.session.seed))
        apply_button = QPushButton("Apply Space")
        apply_button.clicked.connect(self.apply_runtime_space)
        human_button = QPushButton("View Human")
        human_button.clicked.connect(lambda: self.attach_session_player("human"))
        grid.addWidget(QLabel("Width"), 0, 0)
        grid.addWidget(self.space_width_spin, 0, 1)
        grid.addWidget(QLabel("Height"), 0, 2)
        grid.addWidget(self.space_height_spin, 0, 3)
        grid.addWidget(QLabel("Seed"), 1, 0)
        grid.addWidget(self.space_seed_spin, 1, 1, 1, 2)
        grid.addWidget(apply_button, 1, 3)
        grid.addWidget(human_button, 2, 0)
        self.session_label.setWordWrap(True)
        self.session_label.setFont(QFont("Consolas", 9))
        grid.addWidget(self.session_label, 2, 1, 1, 3)
        return box

    def _build_agent_box(self) -> QGroupBox:
        box = QGroupBox("AI Players")
        layout = QVBoxLayout(box)
        form = QGridLayout()
        self.ai_name_input.setPlaceholderText("AI name")
        self.ai_provider_combo.addItems(("Local", "Gemini"))
        self.ai_model_input.setPlaceholderText("Gemini model")
        self.ai_model_input.setText("gemini-2.5-flash")
        self.ai_key_input.setPlaceholderText("Gemini API key")
        self.ai_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.ai_goal_input.setPlaceholderText("Goal for this AI")
        self.ai_goal_input.setText("Study the world, protect stable entities, and make cautious progress.")
        self.ai_x_spin.setRange(-1_000_000, 1_000_000)
        self.ai_y_spin.setRange(-1_000_000, 1_000_000)
        self.ai_x_spin.setValue(self.world.width // 2)
        self.ai_y_spin.setValue(self.world.height // 2)
        add_button = QPushButton("Add AI")
        add_button.clicked.connect(self.add_ai_player)
        remove_button = QPushButton("Remove")
        remove_button.clicked.connect(self.remove_selected_ai)
        view_button = QPushButton("View")
        view_button.clicked.connect(self.view_selected_ai)
        step_button = QPushButton("Step AI")
        step_button.clicked.connect(lambda: self.run_ai_turns(force=True))
        self.ai_auto_button.setText("Auto AI")
        self.ai_auto_button.clicked.connect(self.toggle_ai_auto)
        load_file_button = QPushButton("Load AI File")
        load_file_button.clicked.connect(lambda: self.load_predefined_ai_players(refresh=True))
        form.addWidget(QLabel("Name"), 0, 0)
        form.addWidget(self.ai_name_input, 0, 1, 1, 3)
        form.addWidget(QLabel("Provider"), 1, 0)
        form.addWidget(self.ai_provider_combo, 1, 1)
        form.addWidget(QLabel("Model"), 1, 2)
        form.addWidget(self.ai_model_input, 1, 3)
        form.addWidget(QLabel("API key"), 2, 0)
        form.addWidget(self.ai_key_input, 2, 1, 1, 3)
        form.addWidget(QLabel("Goal"), 3, 0)
        form.addWidget(self.ai_goal_input, 3, 1, 1, 3)
        form.addWidget(QLabel("X"), 4, 0)
        form.addWidget(self.ai_x_spin, 4, 1)
        form.addWidget(QLabel("Y"), 4, 2)
        form.addWidget(self.ai_y_spin, 4, 3)
        form.addWidget(add_button, 5, 0)
        form.addWidget(remove_button, 5, 1)
        form.addWidget(view_button, 5, 2)
        form.addWidget(step_button, 5, 3)
        form.addWidget(self.ai_auto_button, 6, 0)
        form.addWidget(load_file_button, 6, 1, 1, 3)
        layout.addLayout(form)
        self.agent_table.setHorizontalHeaderLabels(
            ("Sel", "ID", "Name", "Provider", "Model", "Goal", "X", "Y", "Window", "Stage", "Controls", "Last")
        )
        self.agent_table.verticalHeader().setVisible(False)
        self.agent_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.agent_table, 1)
        self.ai_log_label.setWordWrap(True)
        self.ai_log_label.setFont(QFont("Consolas", 9))
        layout.addWidget(self.ai_log_label)
        return box

    def tick(self) -> None:
        now = perf_counter()
        dt = now - self.last_time
        self.last_time = now
        if not self.paused:
            self.sim_accumulator += dt * SPEEDS[self.speed_index]
            steps = min(int(self.sim_accumulator), self.max_steps_per_frame)
            if steps:
                self.session.step(steps)
                self.sim_accumulator -= steps
                if steps == self.max_steps_per_frame and self.sim_accumulator > 1.0:
                    self.sim_accumulator = 1.0
                self._remember_selection()
                self._record_probe_sample()
                self.run_ai_turns()
        self.refresh_all()

    def refresh_all(self) -> None:
        self._clamp_selected_control()
        self._update_status()
        self._update_world_table()
        self._update_entity_table()
        self._update_control_table()
        self._update_goal_table()
        self._update_event_table()
        self._update_probe_panel()
        self._update_cell_table()
        self._update_session_panel()
        self._update_agent_table()
        self._update_ai_trace_panel()
        self.grid_view.update()
        self.minimap_view.update()

    def _update_status(self) -> None:
        state = "paused" if self.paused else "running"
        metrics = self.world.genesis_metrics()
        self.pause_button.setText("Run" if self.paused else "Pause")
        self.status_label.setText(
            f"{state} | {self.world.region_label} | tick {self.world.tick} | speed {SPEEDS[self.speed_index]:g} t/s | "
            f"stage {metrics['stage']} | viability {float(metrics['viability']) * 100.0:.0f}% | "
            f"formations {len(self.world.worlds)} | entities {len(self.world.entities)} | "
            f"chunks {self.world.simulated_chunk_count}/{self.world.total_chunks} | "
            f"waves {len(self.world.waves)} | zoom {self.zoom:.2f}x | "
            f"probe {'on' if self.probe_mode else 'off'} | flows {'on' if self.show_flow_arrows else 'off'} | "
            f"glow {'on' if self.show_emergence_glow else 'off'}"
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
                f"#{entity.id} {entity.name or entity.kind} [{entity.state}] cells={entity.size} age={entity.age} "
                f"S={entity.stability:.2f} K={entity.coherence:.2f} P={entity.plasticity:.2f} M={entity.memory:.2f}"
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
            "Genesis: chaotic field -> formations -> entities. No seeded formations or entities.\n"
            f"Stage: {metrics['stage']} | viability {float(metrics['viability']) * 100.0:.1f}% | "
            f"max memory {float(metrics['max_memory']):.2f}\n"
            f"Global origin: ({self.world.origin_x},{self.world.origin_y}) cells\n"
            f"Runtime: active player {self.active_session_player_id} | agents {len(self.agent_ids)} | "
            f"windows {self.session.active_window_count}/{len(self.session.windows)}\n"
            f"K error: {self.world.conservation_error():+.2e}\n"
            f"Chunks: active {self.world.active_chunk_count} | simulated {self.world.simulated_chunk_count} | "
            f"sleeping {self.world.sleeping_chunks}\n"
            f"Selected formation: {world_text}\n"
            f"Selected entity: {entity_text}\n"
            f"Selected control: {point_text}\n"
            f"Queued signals: {len(self.world.signals)} | Messages: "
            f"{' '.join(f'{value:02x}' for value in self.world.messages[-6:]) or 'none'}\n"
            f"Recent events: {len(self.world.event_log)}"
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
                entity.name or "-",
                entity.state,
                entity.kind,
                str(entity.size),
                f"{entity.stability:.3f}",
                f"{entity.coherence:.3f}",
                f"{entity.plasticity:.3f}",
                f"{entity.memory:.3f}",
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if selected:
                    item.setBackground(QColor(*entity.accent, 80))
                elif col == 2:
                    item.setBackground(QColor(*entity.accent, 42))
                self.entity_table.setItem(row, col, item)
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
            risks = self._control_risk_text(point)
            self.detail_label.setText(
                f"Score: {point.score:.3f} | Kind: {point.kind}\n"
                f"Cell: ({point.x},{point.y}) | "
                f"S={self.world.s[point.y, point.x]:+.3f} | "
                f"C={self.world.c[point.y, point.x]:.3f} | "
                f"P={int(self.world.p[point.y, point.x])}\n"
                f"Flow boost: {self.world.flow_boost[point.y, point.x]:.3f} | "
                f"Wave magnitude: {self.world.wave_magnitude[point.y, point.x]:.3f}\n"
                f"{risks}"
            )

    def _update_goal_table(self) -> None:
        goals = self.world.goals
        self.goal_table.setRowCount(len(goals))
        for row, goal in enumerate(goals):
            values = (
                goal.kind,
                goal.title,
                f"{goal.progress * 100.0:5.1f}%",
                goal.target,
                goal.status,
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if goal.status == "stable" or goal.progress >= 0.92:
                    item.setBackground(QColor(124, 224, 171, 65))
                elif goal.kind in ("leak", "recover"):
                    item.setBackground(QColor(255, 190, 96, 45))
                self.goal_table.setItem(row, col, item)
        self.goal_table.resizeColumnsToContents()

    def _update_event_table(self) -> None:
        events = list(reversed(self.world.event_log[-80:]))
        self.event_table.setRowCount(len(events))
        for row, event in enumerate(events):
            place = "-"
            if event.anchor is not None:
                place = f"{event.anchor[0]},{event.anchor[1]}"
            values = (
                str(event.tick),
                event.kind,
                event.title,
                event.detail,
                place,
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if event.importance >= 0.82:
                    item.setBackground(QColor(255, 222, 118, 75))
                elif event.kind == "entity":
                    item.setBackground(QColor(106, 236, 212, 45))
                elif event.kind == "memory":
                    item.setBackground(QColor(208, 176, 255, 45))
                elif event.kind == "intervention":
                    item.setBackground(QColor(255, 190, 96, 45))
                self.event_table.setItem(row, col, item)
        self.event_table.resizeColumnsToContents()

    def _update_probe_panel(self) -> None:
        if self.probe_cell is None:
            self.probe_label.setText(
                "Probe mode is off.\n"
                "Press P or click Probe, then Alt+Left click or Left click in probe mode."
            )
            return
        x, y = self.probe_cell
        diagnostics = self.world.cell_diagnostics(x, y)
        cause = str(diagnostics.get("cause", "unknown"))
        risk = float(diagnostics.get("risk", 0.0))
        lines = [
            f"Cell ({x},{y}) | main cause: {cause} | risk {self._risk_label(risk)}",
            (
                f"S={float(diagnostics['s']):+.3f} C={float(diagnostics['c']):.3f} "
                f"P={int(diagnostics['p'])} substrate={float(diagnostics['substrate']):.3f}"
            ),
            (
                f"memory={float(diagnostics['memory']):.3f} wave={float(diagnostics['wave']):.3f} "
                f"flow={float(diagnostics['flow_strength']):.4f}"
            ),
            (
                f"phase coherence={float(diagnostics['phase_coherence']):.3f} "
                f"neighbor C={float(diagnostics['neighbor_capacity']):.3f}"
            ),
            "",
            "History",
            f"S {self._sparkline('s', -3.0, 3.0)}",
            f"C {self._sparkline('c', 0.0, 10.0)}",
            f"M {self._sparkline('memory', 0.0, 1.0)}",
            f"W {self._sparkline('wave', 0.0, 1.2)}",
        ]
        self.probe_label.setText("\n".join(lines))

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

    def _update_session_panel(self) -> None:
        snapshot = self.session.session_snapshot()
        self.session_label.setText(
            f"active={snapshot['active_windows']} loaded={snapshot['loaded_windows']} "
            f"cached_chunks={snapshot['cached_chunks']} memory={int(snapshot['estimated_live_memory_bytes']) // 1024} KiB"
        )
        self.ai_auto_button.setText("Auto AI ON" if self.ai_auto_enabled else "Auto AI")

    def _update_agent_table(self) -> None:
        ids = ["human", *self.agent_ids]
        self.agent_table.setRowCount(len(ids))
        for row, player_id in enumerate(ids):
            player = self.session.players.get(player_id)
            if player is None:
                continue
            snapshot = self.session.snapshot_for_player(player_id)
            observation = self.agent_control.observe(player_id, max_controls=16)
            config = self.agent_configs.get(player_id, AgentRuntimeConfig(provider="Human", model="", goal="Manual player"))
            selected = player_id == self.active_session_player_id
            values = (
                "*" if selected else "",
                player_id,
                player.name,
                config.provider,
                config.model,
                config.goal[:48],
                str(player.global_x),
                str(player.global_y),
                f"{player.window_origin[0]},{player.window_origin[1]}",
                snapshot.stage,
                str(len(observation["controls"])),
                self.agent_last_results.get(player_id, ""),
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if selected:
                    item.setBackground(QColor(106, 236, 212, 55))
                self.agent_table.setItem(row, col, item)
        self.agent_table.resizeColumnsToContents()
        ai_log_lines = [
            "Local AI uses built-in heuristics. Gemini AI uses the API key only in memory. See AI Monitor for decisions."
        ]
        trace_status = (
            f"AI monitor keeps {len(self.ai_decision_traces)} recent decisions in memory"
            f" ({self.ai_trace_dropped_count} archived to {AI_TRACE_LOG_FILE})."
        )
        ai_log_lines.append(trace_status)
        if self.ai_definition_status:
            ai_log_lines.append(self.ai_definition_status)
        self.ai_log_label.setText("\n".join(ai_log_lines))

    def _update_ai_trace_panel(self) -> None:
        self.visible_ai_trace_indices = self._filtered_ai_trace_indices()
        self.ai_trace_table.setRowCount(len(self.visible_ai_trace_indices))
        selected_row = -1
        for row, trace_index in enumerate(self.visible_ai_trace_indices):
            trace = self.ai_decision_traces[trace_index]
            if trace_index == self.selected_ai_trace_index:
                selected_row = row
            values = (
                str(trace.tick),
                trace.player_name or trace.player_id,
                trace.provider,
                trace.action_kind,
                trace.target_label or trace.control_id or "-",
                "ok" if trace.result_ok else "error",
                trace.goal[:44],
                trace.rationale[:64],
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if trace_index == self.selected_ai_trace_index:
                    item.setBackground(QColor(106, 236, 212, 70))
                elif trace.result_ok:
                    item.setBackground(QColor(124, 224, 171, 38))
                else:
                    item.setBackground(QColor(255, 112, 112, 55))
                self.ai_trace_table.setItem(row, col, item)
        if selected_row >= 0 and self.ai_trace_table.currentRow() != selected_row:
            self.ai_trace_table.setCurrentCell(selected_row, 0)
        self.ai_trace_table.resizeColumnsToContents()

        trace = self._selected_ai_trace()
        if trace is None and self.ai_decision_traces:
            self.selected_ai_trace_index = len(self.ai_decision_traces) - 1
            trace = self._selected_ai_trace()
        self._sync_ai_trace_detail(trace)

    def _filtered_ai_trace_indices(self) -> list[int]:
        mode = self.ai_trace_filter_combo.currentText() if self.ai_trace_filter_combo.count() else "All"
        limit = self.ai_trace_limit_spin.value() if self.ai_trace_limit_spin.value() else 40
        indices: list[int] = []
        for trace_index in range(len(self.ai_decision_traces) - 1, -1, -1):
            trace = self.ai_decision_traces[trace_index]
            if mode == "Errors" and trace.result_ok:
                continue
            if mode == "Success" and not trace.result_ok:
                continue
            if mode == "Selected AI" and trace.player_id != self.active_session_player_id:
                continue
            indices.append(trace_index)
            if len(indices) >= limit:
                break
        return indices

    def _sync_ai_trace_detail(self, trace: AIDecisionTrace | None, force: bool = False) -> None:
        if trace is None:
            key = (None, 0)
            text = "No AI decisions recorded yet."
        else:
            key = (self.selected_ai_trace_index, hash(self._trace_identity_text(trace)))
            text = self._format_ai_trace_detail(trace)
        if not force and key == self.ai_trace_detail_key and text == self.ai_trace_detail_text:
            return
        scrollbar = self.ai_trace_detail.verticalScrollBar()
        old_scroll = scrollbar.value()
        self.ai_trace_detail.setPlainText(text)
        if not force:
            scrollbar.setValue(min(old_scroll, scrollbar.maximum()))
        self.ai_trace_detail_key = key
        self.ai_trace_detail_text = text

    @staticmethod
    def _trace_identity_text(trace: AIDecisionTrace) -> str:
        return "|".join(
            (
                str(trace.tick),
                trace.player_id,
                trace.provider,
                trace.model,
                trace.action_kind,
                trace.control_id,
                trace.result_message,
                trace.rationale,
                trace.expected_effect,
                trace.model_output,
            )
        )

    def select_ai_trace(self, row: int) -> None:
        if 0 <= row < len(self.visible_ai_trace_indices):
            self.selected_ai_trace_index = self.visible_ai_trace_indices[row]
            self._update_ai_trace_panel()

    def clear_ai_trace(self) -> None:
        self.ai_decision_traces.clear()
        self.visible_ai_trace_indices.clear()
        self.selected_ai_trace_index = None
        self.ai_trace_dropped_count = 0
        self.ai_trace_detail_key = None
        self.ai_trace_detail_text = ""
        self.refresh_all()

    def copy_selected_ai_trace_detail(self) -> None:
        trace = self._selected_ai_trace()
        if trace is None:
            return
        text = self._format_ai_trace_detail(trace)
        QApplication.clipboard().setText(text)
        self._write_text_file(AI_TRACE_LAST_FILE, text)
        self.ai_definition_status = f"Copied detail. Saved latest AI text to {AI_TRACE_LAST_FILE}."

    def copy_selected_ai_model_output(self) -> None:
        trace = self._selected_ai_trace()
        if trace is None:
            return
        text = trace.model_output or trace.result_message or self._format_ai_trace_detail(trace)
        QApplication.clipboard().setText(text)
        self._write_text_file(AI_TRACE_LAST_FILE, text)
        self.ai_definition_status = f"Copied response/error. Saved latest AI text to {AI_TRACE_LAST_FILE}."

    def copy_selected_ai_trace_row(self) -> None:
        row = self.ai_trace_table.currentRow()
        if 0 <= row < self.ai_trace_table.rowCount():
            self.ai_trace_table.selectRow(row)
            self._copy_table_selection(self.ai_trace_table)
            trace = self._selected_ai_trace()
            if trace is not None:
                self.ai_definition_status = "Copied selected AI table row to clipboard."

    @staticmethod
    def _write_text_file(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def view_selected_ai_trace_actor(self) -> None:
        trace = self._selected_ai_trace()
        if trace is not None and trace.player_id in self.session.players:
            self.attach_session_player(trace.player_id)

    def focus_selected_ai_trace_target(self) -> None:
        trace = self._selected_ai_trace()
        if trace is None or trace.player_id not in self.session.players:
            return
        self.attach_session_player(trace.player_id)
        if trace.target_local_x is not None and trace.target_local_y is not None:
            self.camera_center_x = float(trace.target_local_x)
            self.camera_center_y = float(trace.target_local_y)
            self._clamp_camera()
            self.refresh_all()

    def _selected_ai_trace(self) -> AIDecisionTrace | None:
        if self.selected_ai_trace_index is None:
            return None
        if 0 <= self.selected_ai_trace_index < len(self.ai_decision_traces):
            return self.ai_decision_traces[self.selected_ai_trace_index]
        self.selected_ai_trace_index = None
        return None

    def _format_ai_trace_detail(self, trace: AIDecisionTrace) -> str:
        lines = [
            f"AI: {trace.player_name or trace.player_id} ({trace.player_id})",
            f"Tick: {trace.tick} | Provider: {trace.provider} | Model: {trace.model or '-'}",
            f"Goal: {trace.goal or '-'}",
            "",
            "Decision",
            f"Action: {trace.action_kind or '-'}",
            f"Control: {trace.control_id or '-'}",
            f"Target: {trace.target_label or '-'} [{trace.target_type or '-'}] {trace.target_position or ''}".rstrip(),
            f"Reason: {trace.rationale or '-'}",
            f"Expected effect: {trace.expected_effect or '-'}",
            "",
            "Result",
            f"OK: {trace.result_ok}",
            f"Message: {trace.result_message or '-'}",
            self._pretty_json(trace.result_data),
            "",
            "Observation summary",
            self._pretty_json(trace.observation_summary),
            "",
            "Action payload",
            self._pretty_json(trace.action_payload),
        ]
        if trace.events_before or trace.events_after:
            lines.extend(
                [
                    "",
                    "Recent events before",
                    "\n".join(trace.events_before) or "-",
                    "",
                    "Recent events after",
                    "\n".join(trace.events_after) or "-",
                ]
            )
        if trace.model_output:
            lines.extend(["", "Model output", trace.model_output[:2400]])
        return "\n".join(lines)

    @staticmethod
    def _pretty_json(value: object) -> str:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)

    def _control_risk_text(self, point: ControlPoint) -> str:
        diagnostics = self.world.cell_diagnostics(point.x, point.y)
        c = float(diagnostics.get("c", 0.0))
        charge = abs(float(diagnostics.get("s", 0.0)))
        flow = float(diagnostics.get("flow_strength", 0.0))
        wave = float(diagnostics.get("wave", 0.0))
        phase_coherence = float(diagnostics.get("phase_coherence", 1.0))
        accelerate = self._risk_label(min(1.0, c / 10.0 * 0.45 + charge / 3.0 * 0.35 + flow * 6.0))
        wave_risk = self._risk_label(min(1.0, wave * 0.55 + (1.0 - phase_coherence) * 0.45))
        phase = self._risk_label(min(1.0, (1.0 - phase_coherence) * 0.62 + flow * 4.0))
        balance = self._risk_label(max(0.05, 0.45 - float(diagnostics.get("memory", 0.0)) * 0.25))
        role = {
            "sensor": "best for reading boundary changes",
            "driver": "strong but can destabilize flow",
            "anchor": "best for coherence and recovery",
            "stable": "reliable slow intervention point",
            "relay": "best for waves and delayed signals",
        }.get(point.kind, "general intervention point")
        return (
            f"Role: {role}\n"
            f"Risk: accelerate {accelerate} | wave {wave_risk} | phase {phase} | balance {balance}"
        )

    def _risk_label(self, value: float) -> str:
        if value >= 0.68:
            return "high"
        if value >= 0.36:
            return "medium"
        return "low"

    def _record_probe_sample(self) -> None:
        if self.probe_cell is None or self._last_probe_tick == self.world.tick:
            return
        x, y = self.probe_cell
        diagnostics = self.world.cell_diagnostics(x, y)
        diagnostics["tick"] = self.world.tick
        self.probe_history.append(diagnostics)
        self.probe_history = self.probe_history[-160:]
        self._last_probe_tick = self.world.tick

    def _sparkline(self, key: str, low: float, high: float) -> str:
        if not self.probe_history:
            return "(no samples)"
        chars = " .:-=+*#%@"
        values = [float(sample.get(key, 0.0)) for sample in self.probe_history[-48:]]
        span = max(0.0001, high - low)
        result = []
        for value in values:
            t = max(0.0, min(1.0, (value - low) / span))
            result.append(chars[min(len(chars) - 1, int(round(t * (len(chars) - 1))))])
        return "".join(result)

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
        elif key == Qt.Key.Key_P:
            self.toggle_probe_mode()
        elif key == Qt.Key.Key_X:
            self.toggle_flow_arrows()
        elif key == Qt.Key.Key_G:
            self.toggle_emergence_glow()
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
            "P or Probe button: toggle probe mode\n"
            "Alt+Left click: probe a cell without perturbing it\n"
            "X or Flows button: show / hide flow arrows\n"
            "G or Glow button: show / hide emergence-memory glow\n"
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

    def toggle_probe_mode(self) -> None:
        self.probe_mode = not self.probe_mode
        self.probe_button.setText("Probe ON" if self.probe_mode else "Probe")
        self.refresh_all()

    def toggle_flow_arrows(self) -> None:
        self.show_flow_arrows = not self.show_flow_arrows
        self.flow_button.setText("Flows ON" if self.show_flow_arrows else "Flows")
        self.refresh_all()

    def toggle_emergence_glow(self) -> None:
        self.show_emergence_glow = not self.show_emergence_glow
        self.glow_button.setText("Glow ON" if self.show_emergence_glow else "Glow")
        self.refresh_all()

    def set_probe_cell(self, x: int, y: int) -> None:
        if not (0 <= x < self.world.width and 0 <= y < self.world.height):
            return
        if self.probe_cell != (x, y):
            self.probe_history.clear()
            self._last_probe_tick = -1
        self.probe_cell = (x, y)
        self._record_probe_sample()
        self.refresh_all()

    def focus_goal(self, row: int) -> None:
        if not (0 <= row < len(self.world.goals)):
            return
        goal = self.world.goals[row]
        if goal.anchor is None:
            return
        self.camera_center_x = float(goal.anchor[0])
        self.camera_center_y = float(goal.anchor[1])
        self.zoom = max(self.zoom, 2.0)
        self._clamp_camera()
        self.refresh_all()

    def focus_event(self, row: int) -> None:
        events = list(reversed(self.world.event_log[-80:]))
        if not (0 <= row < len(events)):
            return
        event = events[row]
        if event.anchor is None:
            return
        self.camera_center_x = float(event.anchor[0])
        self.camera_center_y = float(event.anchor[1])
        self.zoom = max(self.zoom, 2.0)
        self._clamp_camera()
        self.refresh_all()

    def step_once(self) -> None:
        self.session.step(1)
        self._remember_selection()
        self._record_probe_sample()
        self.refresh_all()

    def reseed(self) -> None:
        self.reset_runtime_space(self.world.width, self.world.height, self._new_seed())

    def load_neighbor_region(self, chunk_dx: int, chunk_dy: int) -> None:
        self.world.load_region(chunk_dx, chunk_dy)
        self._clear_selection()
        self.sim_accumulator = 0.0
        self.probe_cell = None
        self.probe_history.clear()
        self._last_probe_tick = -1
        self.reset_view(refresh=False)
        self.refresh_all()

    def apply_runtime_space(self) -> None:
        self.reset_runtime_space(
            self.space_width_spin.value(),
            self.space_height_spin.value(),
            self.space_seed_spin.value(),
        )

    def reset_runtime_space(self, width: int, height: int, seed: int) -> None:
        was_paused = self.paused
        self.paused = True
        self.session = MultiplayerSession(seed=seed, width=width, height=height)
        self.session.add_player("human", "Human", self.session.width // 2, self.session.height // 2)
        self.agent_control = AgentControlPlane(self.session)
        self.agent_ids.clear()
        self.agent_configs.clear()
        self.agent_last_results.clear()
        self.ai_decision_traces.clear()
        self.visible_ai_trace_indices.clear()
        self.selected_ai_trace_index = None
        self.ai_trace_dropped_count = 0
        self.ai_trace_detail_key = None
        self.ai_trace_detail_text = ""
        self.ai_pending_requests.clear()
        self.ai_pending_contexts.clear()
        self.ai_remote_cooldowns.clear()
        self.ai_remote_last_start.clear()
        self.ai_definition_status = ""
        self.active_session_player_id = "human"
        self.world = self._session_world_for("human")
        self.phase_palette = self._build_phase_palette(self.world.phase_count)
        self.space_width_spin.setValue(self.session.width)
        self.space_height_spin.setValue(self.session.height)
        self.space_seed_spin.setValue(int(self.session.seed))
        self._clear_selection()
        self.sim_accumulator = 0.0
        self.stream_remainder_x = 0.0
        self.stream_remainder_y = 0.0
        self.probe_cell = None
        self.probe_history.clear()
        self._last_probe_tick = -1
        self.ai_x_spin.setValue(self.session.width // 2)
        self.ai_y_spin.setValue(self.session.height // 2)
        self.load_predefined_ai_players(refresh=False)
        self.reset_view(refresh=False)
        self.paused = was_paused
        self.refresh_all()

    def attach_session_player(self, player_id: str) -> None:
        if player_id not in self.session.players:
            return
        self.active_session_player_id = player_id
        self.world = self._session_world_for(player_id)
        self.phase_palette = self._build_phase_palette(self.world.phase_count)
        self._clear_selection()
        player = self.session.players[player_id]
        local_x, local_y = self.session.local_cell(player)
        self.camera_center_x = float(local_x)
        self.camera_center_y = float(local_y)
        self._clamp_camera()
        self.refresh_all()

    def add_ai_player(self) -> None:
        agent_index = len(self.agent_ids) + 1
        player_id = f"ai-{agent_index}"
        while player_id in self.session.players:
            agent_index += 1
            player_id = f"ai-{agent_index}"
        name = self.ai_name_input.text().strip() or f"AI {agent_index}"
        self.session.add_player(player_id, name, self.ai_x_spin.value(), self.ai_y_spin.value())
        self.agent_ids.append(player_id)
        self.agent_configs[player_id] = AgentRuntimeConfig(
            provider=self.ai_provider_combo.currentText(),
            model=self.ai_model_input.text().strip() or "gemini-2.5-flash",
            api_key=self.ai_key_input.text().strip(),
            goal=self.ai_goal_input.text().strip()
            or "Study the world, protect stable entities, and make cautious progress.",
        )
        self.agent_last_results[player_id] = "added"
        self.ai_name_input.clear()
        self.refresh_all()

    def ai_definitions_path(self) -> Path:
        configured = os.environ.get("CAUSAL_GRID_AI_FILE", "").strip()
        if configured:
            return Path(configured)
        return Path.cwd() / AI_DEFINITIONS_FILE

    def load_predefined_ai_players(self, refresh: bool = False) -> None:
        path = self.ai_definitions_path()
        if not path.exists():
            self.ai_definition_status = f"No predefined AI file found: {path.name}"
            if refresh:
                self.refresh_all()
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            definitions = payload.get("ais", payload) if isinstance(payload, dict) else payload
            if not isinstance(definitions, list):
                raise ValueError("expected a JSON object with an 'ais' list or a raw list")
            loaded = 0
            for index, entry in enumerate(definitions, start=1):
                if not isinstance(entry, dict):
                    continue
                player_id = str(entry.get("id") or entry.get("player_id") or f"ai-{index}").strip()
                if not player_id or player_id == "human":
                    continue
                name = str(entry.get("name") or player_id).strip()
                provider = str(entry.get("provider") or "Local").strip()
                if provider.lower() == "gemini":
                    provider = "Gemini"
                elif provider.lower() == "local":
                    provider = "Local"
                x = int(entry.get("x", entry.get("global_x", self.session.width // 2)))
                y = int(entry.get("y", entry.get("global_y", self.session.height // 2)))
                self.session.add_player(player_id, name, x, y)
                if player_id not in self.agent_ids:
                    self.agent_ids.append(player_id)
                self.agent_configs[player_id] = AgentRuntimeConfig(
                    provider=provider,
                    model=str(entry.get("model") or "gemini-2.5-flash").strip(),
                    api_key=str(entry.get("api_key") or "").strip(),
                    goal=str(entry.get("goal") or "Study the world, protect stable entities, and make cautious progress.").strip(),
                    auto_remote=bool(entry.get("auto_remote", False)),
                    remote_interval_seconds=float(entry.get("remote_interval_seconds", 300.0)),
                )
                self.agent_last_results[player_id] = f"loaded from {path.name}"
                loaded += 1
            self.ai_definition_status = f"Loaded {loaded} predefined AI(s) from {path.name}"
        except Exception as exc:
            self.ai_definition_status = f"Could not load {path.name}: {exc}"
        if refresh:
            self.refresh_all()

    def selected_session_player_id(self) -> str | None:
        row = self.agent_table.currentRow()
        ids = ["human", *self.agent_ids]
        if 0 <= row < len(ids):
            return ids[row]
        return self.active_session_player_id if self.active_session_player_id in ids else None

    def remove_selected_ai(self) -> None:
        player_id = self.selected_session_player_id()
        if player_id is None or player_id == "human":
            return
        self.session.remove_player(player_id)
        if player_id in self.agent_ids:
            self.agent_ids.remove(player_id)
        self.agent_configs.pop(player_id, None)
        self.agent_last_results.pop(player_id, None)
        self.ai_pending_requests.discard(player_id)
        self.ai_pending_contexts.pop(player_id, None)
        self.ai_remote_cooldowns.pop(player_id, None)
        self.ai_remote_last_start.pop(player_id, None)
        if self.active_session_player_id == player_id:
            self.attach_session_player("human")
        self.refresh_all()

    def view_selected_ai(self) -> None:
        player_id = self.selected_session_player_id()
        if player_id is not None:
            self.attach_session_player(player_id)

    def toggle_ai_auto(self) -> None:
        self.ai_auto_enabled = not self.ai_auto_enabled
        self.refresh_all()

    def run_ai_turns(self, force: bool = False) -> None:
        if not self.agent_ids:
            return
        current_tick = max((self.session._ensure_window(self.session.players[player_id].window_origin).world.tick for player_id in self.agent_ids if player_id in self.session.players), default=0)
        if not force and (not self.ai_auto_enabled or current_tick == self._last_ai_tick or current_tick % 24 != 0):
            return
        self._last_ai_tick = current_tick
        for player_id in list(self.agent_ids):
            if player_id not in self.session.players:
                continue
            try:
                config = self.agent_configs.get(player_id, AgentRuntimeConfig())
                if config.provider == "Gemini":
                    self.start_gemini_ai_turn(player_id, config, force=force)
                    continue
                result, label, trace = self.run_single_ai_turn(player_id)
                self.agent_last_results[player_id] = f"{label} {result['message']}"
                self._append_ai_trace(trace)
            except Exception as exc:  # pragma: no cover - UI resilience
                self.agent_last_results[player_id] = f"error: {exc}"
                self._append_ai_trace(self._build_ai_error_trace(player_id, exc))
        if force:
            self.refresh_all()

    def run_single_ai_turn(self, player_id: str) -> tuple[dict[str, object], str, AIDecisionTrace]:
        config = self.agent_configs.get(player_id, AgentRuntimeConfig())
        window = self.session._ensure_window(self.session.players[player_id].window_origin)
        events_before = self._recent_ai_event_lines(window.world)
        if config.provider == "Gemini":
            raise RuntimeError("Gemini AI turns run asynchronously; use start_gemini_ai_turn")
        observation = self.agent_control.observe(player_id, max_controls=80)
        action = self.choose_ai_action(player_id, config.goal, observation)
        result = self.agent_control.act(player_id, action)
        trace = self._build_ai_trace(player_id, config, observation, action, result, events_before, "")
        return result, str(action["kind"]), trace

    def start_gemini_ai_turn(
        self,
        player_id: str,
        config: AgentRuntimeConfig | None = None,
        force: bool = False,
    ) -> None:
        if player_id in self.ai_pending_requests:
            self.agent_last_results[player_id] = "gemini thinking..."
            return
        config = config or self.agent_configs.get(player_id, AgentRuntimeConfig())
        window = self.session._ensure_window(self.session.players[player_id].window_origin)
        events_before = self._recent_ai_event_lines(window.world)
        if not force and not config.auto_remote:
            self._append_gemini_fallback_trace(
                player_id,
                config,
                "Gemini auto calls are disabled for this AI. Press Step AI for a real Gemini request.",
                events_before,
            )
            self.agent_last_results[player_id] = "local fallback (Gemini step-only)"
            return
        now = perf_counter()
        cooldown_until = self.ai_remote_cooldowns.get(player_id, 0.0)
        if cooldown_until > now:
            remaining = max(1, int(round(cooldown_until - now)))
            self._append_gemini_fallback_trace(
                player_id,
                config,
                f"Gemini cooldown active for {remaining}s after quota/load/timeout.",
                events_before,
            )
            self.agent_last_results[player_id] = f"local fallback (Gemini cooldown {remaining}s)"
            return
        last_start = self.ai_remote_last_start.get(player_id, 0.0)
        interval = max(0.0, float(config.remote_interval_seconds))
        if not force and interval and now - last_start < interval:
            remaining = max(1, int(round(interval - (now - last_start))))
            self._append_gemini_fallback_trace(
                player_id,
                config,
                f"Waiting {remaining}s before the next Gemini request to protect quota.",
                events_before,
            )
            self.agent_last_results[player_id] = f"local fallback (Gemini interval {remaining}s)"
            return
        if not config.api_key:
            raise ValueError("Gemini API key is required for this AI")
        adapter = GeminiAgentAdapter(
            self.agent_control,
            player_id,
            config=GeminiConfig(
                api_key_value=config.api_key,
                model_value=config.model or "gemini-2.5-flash",
                max_controls=80,
            ),
            goal=config.goal,
        )
        request_payload = adapter.build_request()
        self.ai_pending_requests.add(player_id)
        self.ai_pending_contexts[player_id] = {
            "config": config,
            "events_before": events_before,
            "request_payload": request_payload,
        }
        self.ai_remote_last_start[player_id] = now
        self.agent_last_results[player_id] = "gemini thinking... retry enabled"

        thread = QThread(self)
        worker = GeminiRequestWorker(player_id, config.api_key, request_payload, max_attempts=3)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self.finish_gemini_ai_turn)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda pid=player_id: self.gemini_threads.pop(pid, None))
        thread.finished.connect(lambda pid=player_id: self.gemini_workers.pop(pid, None))
        self.gemini_threads[player_id] = thread
        self.gemini_workers[player_id] = worker
        thread.start()

    def finish_gemini_ai_turn(
        self,
        player_id: str,
        request_payload: object,
        model_output: object,
        error: str,
    ) -> None:
        self.ai_pending_requests.discard(player_id)
        context = self.ai_pending_contexts.pop(player_id, {})
        if not context:
            return
        config = context.get("config")
        if not isinstance(config, AgentRuntimeConfig):
            config = self.agent_configs.get(player_id, AgentRuntimeConfig(provider="Gemini"))
        events_before = context.get("events_before", ())
        if not isinstance(events_before, tuple):
            events_before = ()
        if player_id not in self.session.players:
            return
        if error:
            cooldown = self.retry_delay_seconds(error)
            if cooldown is not None:
                self.ai_remote_cooldowns[player_id] = perf_counter() + cooldown
            self.agent_last_results[player_id] = "local fallback after Gemini error"
            self._append_gemini_fallback_trace(player_id, config, error, events_before)
            self.refresh_all()
            return

        try:
            adapter = GeminiAgentAdapter(
                self.agent_control,
                player_id,
                config=GeminiConfig(
                    api_key_value=config.api_key,
                    model_value=config.model or "gemini-2.5-flash",
                    max_controls=80,
                ),
                goal=config.goal,
            )
            action = adapter.parse_action(model_output) if isinstance(model_output, str) else dict(model_output)
            result = adapter.apply_action(action)
            observation = request_payload.get("observation", {}) if isinstance(request_payload, dict) else {}
            trace = self._build_ai_trace(
                player_id,
                config,
                observation,
                action,
                result,
                events_before,
                str(model_output) if isinstance(model_output, str) else self._pretty_json(model_output),
            )
            self.agent_last_results[player_id] = f"gemini {result['message']}"
            self._append_ai_trace(trace)
        except Exception as exc:  # pragma: no cover - model output dependent
            self.agent_last_results[player_id] = f"error: {exc}"
            trace = self._build_ai_error_trace(player_id, exc)
            trace.events_before = events_before
            trace.model_output = str(model_output)
            self._append_ai_trace(trace)
        self.refresh_all()

    def _append_gemini_fallback_trace(
        self,
        player_id: str,
        config: AgentRuntimeConfig,
        reason: str,
        events_before: tuple[str, ...],
    ) -> None:
        observation = self.agent_control.observe(player_id, max_controls=80)
        action = self.choose_ai_action(player_id, config.goal, observation)
        action = dict(action)
        action["rationale"] = f"Local fallback: {action.get('rationale', '')}".strip()
        action["expected_effect"] = str(action.get("expected_effect", "Keep the player acting while Gemini is unavailable."))
        result = self.agent_control.act(player_id, action)
        data = result.get("data", {})
        if not isinstance(data, dict):
            data = {"value": data}
        data = dict(data)
        data["gemini_unavailable"] = reason[:1200]
        result = dict(result)
        result["data"] = data
        if result.get("ok"):
            result["message"] = f"{result.get('message', '')} | Gemini fallback"
        fallback_config = AgentRuntimeConfig(
            provider="Gemini fallback",
            model=config.model,
            api_key=config.api_key,
            goal=config.goal,
            auto_remote=config.auto_remote,
            remote_interval_seconds=config.remote_interval_seconds,
        )
        trace = self._build_ai_trace(
            player_id,
            fallback_config,
            observation,
            action,
            result,
            events_before,
            reason,
        )
        self._append_ai_trace(trace)

    @staticmethod
    def retry_delay_seconds(message: str) -> float | None:
        retry_info = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', message)
        if retry_info:
            return max(1.0, float(retry_info.group(1)))
        retry_text = re.search(r"retry in\s+([0-9.]+)s", message, flags=re.IGNORECASE)
        if retry_text:
            return max(1.0, float(retry_text.group(1)))
        text = message.lower()
        if "http 429" in text or "resource_exhausted" in text:
            return 60.0
        if "http 503" in text or "unavailable" in text or "high demand" in text:
            return 20.0
        if "timed out" in text or "timeout" in text:
            return 12.0
        return None

    def choose_ai_action(
        self,
        player_id: str,
        goal: str = "",
        observation: dict[str, object] | None = None,
    ) -> dict[str, object]:
        if observation is None:
            observation = self.agent_control.observe(player_id, max_controls=80)
        controls = observation["controls"]
        if not controls:
            return {
                "kind": "probe",
                "control_id": f"player:{player_id}",
                "rationale": "No nearby controls are visible, so the player position is probed first.",
                "expected_effect": "Collect diagnostics before choosing an intervention.",
            }
        goal_text = goal.lower()
        player = observation.get("player", {})
        tick = int(player.get("tick", 0)) if isinstance(player, dict) else 0
        world_goals = observation.get("goals", [])
        if not isinstance(world_goals, list):
            world_goals = []
        active_world_goals = [
            goal_item
            for goal_item in world_goals
            if isinstance(goal_item, dict)
            and str(goal_item.get("status", "active")) == "active"
            and self._control_float(goal_item, "progress", 0.0) < 0.98
        ]

        entities = [control for control in controls if control["type"] == "entity"]
        points = [control for control in controls if control["type"] == "control_point"]
        formations = [control for control in controls if control["type"] == "formation"]
        goals = [control for control in controls if control["type"] == "goal"]
        player_controls = [control for control in controls if control["type"] == "player"]

        active_goal_kinds = {str(goal_item.get("kind", "")).lower() for goal_item in active_world_goals}
        recover_goal = self._first_goal(active_world_goals, "recover")
        leak_goal = self._first_goal(active_world_goals, "leak")
        stabilize_goal = self._first_goal(active_world_goals, "stabilize")
        communicate_goal = self._first_goal(active_world_goals, "communicate")
        lineage_goal = self._first_goal(world_goals, "lineage")
        communicate_goal_any = self._first_goal(world_goals, "communicate")

        urgent_entities = [
            control
            for control in entities
            if str(control.get("state", "")).lower() in {"fragile", "unstable", "recovering", "forming"}
            or self._control_float(control, "score", 1.0) < 0.52
        ]
        urgent_entities.sort(key=lambda control: self._control_float(control, "score", 1.0))
        recover_target = self._target_entity_for_goal(recover_goal, entities) if recover_goal else None
        if recover_goal is not None and recover_target is not None:
            direction = self._direction_to_goal(recover_target, recover_goal, tick)
            if tick % 72 == 0 and direction != (0, 0):
                return {
                    "kind": "push",
                    "control_id": recover_target["id"],
                    "direction": direction,
                    "rationale": "Recovery goal has a spatial anchor, so the local bot physically nudges the target entity toward it.",
                    "expected_effect": "Make the entity visibly move while keeping the intervention local.",
                }
            return {
                "kind": "balance",
                "control_id": recover_target["id"],
                "rationale": "A recovery goal is active, so the local bot balances the target entity closest to that goal.",
                "expected_effect": "Improve stability and coherence near the recovery target.",
            }

        if urgent_entities and (
            "protect" in goal_text
            or "save" in goal_text
            or "recover" in goal_text
            or "stabil" in goal_text
            or "حماية" in goal_text
        ):
            target = urgent_entities[0]
            if tick % 72 == 0:
                direction = self._fallback_push_direction(target, tick)
                return {
                    "kind": "push",
                    "control_id": target["id"],
                    "direction": direction,
                    "rationale": "The local bot periodically nudges weak entities so its interventions are visibly active.",
                    "expected_effect": "Move the entity one step and perturb its internal charge gradient.",
                }
            return {
                "kind": "balance",
                "control_id": target["id"],
                "rationale": "Local utility bot found a weak entity that matches the protection/recovery goal.",
                "expected_effect": "Reduce imbalance around the threatened entity without spending API quota.",
            }

        motion_goal = recover_goal or lineage_goal or communicate_goal_any
        motion_target = self._target_entity_for_goal(motion_goal, entities) if motion_goal else None
        if motion_target is None and entities:
            motion_target = max(entities, key=lambda item: self._control_float(item, "score", 0.0))
        wants_body_control = (
            "move" in goal_text
            or "push" in goal_text
            or "explor" in goal_text
            or "keep acting" in goal_text
            or "body" in goal_text
            or "تحريك" in goal_text
            or "جسم" in goal_text
        )
        if motion_target is not None and tick % 72 == 0 and (wants_body_control or active_world_goals):
            direction = self._direction_to_goal(motion_target, motion_goal, tick)
            return {
                "kind": "push",
                "control_id": motion_target["id"],
                "direction": direction,
                "rationale": "The local bot performs a bodily control step, nudging an entity instead of only changing local metrics.",
                "expected_effect": "Create visible movement by advancing the entity edge through the same simulation fields.",
            }

        safe_points = sorted(
            points,
            key=lambda item: (
                self._control_float(item, "risk", 0.5),
                -self._control_float(item, "score", 0.0),
                -self._control_float(item, "memory", 0.0),
            ),
        )
        if safe_points:
            point = safe_points[0]
            wants_communication = (
                "communicat" in goal_text
                or "تواصل" in goal_text
                or communicate_goal is not None
            )
            wants_growth = "grow" in goal_text or "نمو" in goal_text
            if leak_goal is not None:
                leak_point = self._nearest_control_to_goal(leak_goal, safe_points) or point
                return {
                    "kind": "decelerate",
                    "control_id": leak_point["id"],
                    "strength": 0.7,
                    "rationale": "A leakage goal is active, so the local bot dampens the nearest safe control point.",
                    "expected_effect": "Reduce local turbulence near the leaking formation.",
                }
            if stabilize_goal is not None and tick % 96 == 0:
                stable_point = self._nearest_control_to_goal(stabilize_goal, safe_points) or point
                return {
                    "kind": "pulse",
                    "control_id": stable_point["id"],
                    "strength": 0.28,
                    "radius": 1,
                    "rationale": "A stabilization goal is active, so the local bot applies a small balanced pulse near it.",
                    "expected_effect": "Nudge the formation without overwhelming its current structure.",
                }
            if wants_communication:
                comm_point = self._nearest_control_to_goal(communicate_goal, safe_points) if communicate_goal else None
                point = comm_point or point
                return {
                    "kind": "wave",
                    "control_id": point["id"],
                    "strength": 0.75,
                    "rationale": "A communication goal is active, so the local bot emits a wave from the safest control point.",
                    "expected_effect": "Send a signal through existing structure without using a remote model.",
                }
            if wants_growth:
                return {
                    "kind": "accelerate",
                    "control_id": point["id"],
                    "strength": 0.65,
                    "rationale": "A growth goal is active, so the local bot accelerates the lowest-risk point.",
                    "expected_effect": "Increase local activity while keeping intervention risk modest.",
                }
            if tick % 96 == 0:
                return {
                    "kind": "wave",
                    "control_id": point["id"],
                    "strength": 0.75,
                    "rationale": "Periodic local utility action: send a wave from a low-risk point.",
                    "expected_effect": "Test communication and delayed response in the nearby pattern.",
                }
            if tick % 72 == 0:
                return {
                    "kind": "accelerate",
                    "control_id": point["id"],
                    "strength": 0.65,
                    "rationale": "Periodic local utility action: nudge the safest actuator.",
                    "expected_effect": "Encourage activity while keeping the intervention bounded.",
                }
            return {
                "kind": "probe",
                "control_id": point["id"],
                "rationale": "The local bot samples the safest visible control point before stronger actions.",
                "expected_effect": "Improve situational knowledge before applying force.",
            }

        if urgent_entities:
            return {
                "kind": "motivation",
                "control_id": urgent_entities[0]["id"],
                "motivation": "HARMONY",
                "rationale": "A weak entity is visible but no control point is available, so the local bot applies HARMONY.",
                "expected_effect": "Bias the entity toward coherence and stability.",
            }

        if goals:
            return {
                "kind": "probe",
                "control_id": goals[0]["id"],
                "rationale": "A world goal is visible but no actuator is available, so the local bot reads it first.",
                "expected_effect": "Read the goal area before intervening.",
            }

        if formations:
            formations.sort(key=lambda item: -self._control_float(item, "leakage", 0.0))
            return {
                "kind": "pulse",
                "control_id": formations[0]["id"],
                "strength": 0.35,
                "radius": 1,
                "rationale": "Only a formation-level target is available, so the local bot uses a small balanced pulse.",
                "expected_effect": "Gently test the formation response.",
            }

        if player_controls:
            player_control = player_controls[0]
            if tick % 96 == 0:
                return {
                    "kind": "wave",
                    "control_id": player_control["id"],
                    "strength": 0.5,
                    "rationale": "No structures are controllable yet, so the local bot emits a small exploratory wave.",
                    "expected_effect": "Seed a visible signal without requiring a remote model.",
                }
            if tick % 72 == 0:
                return {
                    "kind": "pulse",
                    "control_id": player_control["id"],
                    "strength": 0.22,
                    "radius": 1,
                    "rationale": "No structures are controllable yet, so the local bot adds a tiny balanced pulse.",
                    "expected_effect": "Probe whether a local perturbation can help recurrence form.",
                }

        return {
            "kind": "probe",
            "control_id": controls[0]["id"],
            "rationale": "Fallback decision from the no-API local utility bot.",
            "expected_effect": "Collect diagnostics.",
        }

    @staticmethod
    def _first_goal(goals: list[object], kind: str) -> dict[str, object] | None:
        for goal in goals:
            if isinstance(goal, dict) and str(goal.get("kind", "")).lower() == kind:
                return goal
        return None

    def _target_entity_for_goal(
        self,
        goal: dict[str, object] | None,
        entities: list[dict[str, object]],
    ) -> dict[str, object] | None:
        if goal is None or not entities:
            return None
        title = str(goal.get("title", ""))
        match = re.search(r"#(\d+)", title)
        if match:
            wanted_id = match.group(1)
            direct = next((entity for entity in entities if str(entity.get("entity_id")) == wanted_id), None)
            if direct is not None:
                return direct
        return self._nearest_control_to_goal(goal, entities)

    def _nearest_control_to_goal(
        self,
        goal: dict[str, object] | None,
        controls: list[dict[str, object]],
    ) -> dict[str, object] | None:
        if goal is None or not controls:
            return None
        anchor = goal.get("anchor")
        if not isinstance(anchor, (list, tuple)) or len(anchor) < 2:
            return None
        ax, ay = float(anchor[0]), float(anchor[1])
        return min(
            controls,
            key=lambda control: (
                (self._control_float(control, "global_x", ax) - ax) ** 2
                + (self._control_float(control, "global_y", ay) - ay) ** 2
            ),
        )

    def _direction_to_goal(
        self,
        control: dict[str, object],
        goal: dict[str, object] | None,
        tick: int,
    ) -> tuple[int, int]:
        if goal is None:
            return self._fallback_push_direction(control, tick)
        anchor = goal.get("anchor")
        if not isinstance(anchor, (list, tuple)) or len(anchor) < 2:
            return self._fallback_push_direction(control, tick)
        dx = self._sign(float(anchor[0]) - self._control_float(control, "global_x", float(anchor[0])))
        dy = self._sign(float(anchor[1]) - self._control_float(control, "global_y", float(anchor[1])))
        if dx == 0 and dy == 0:
            return self._fallback_push_direction(control, tick)
        return dx, dy

    @staticmethod
    def _fallback_push_direction(control: dict[str, object], tick: int) -> tuple[int, int]:
        options = ((1, 0), (0, 1), (-1, 0), (0, -1))
        seed = int(control.get("entity_id", tick)) if str(control.get("entity_id", "")).isdigit() else tick
        return options[(seed + tick // 24) % len(options)]

    @staticmethod
    def _sign(value: float) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0

    @staticmethod
    def _control_float(control: dict[str, object], key: str, default: float) -> float:
        value = control.get(key, default)
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _append_ai_trace(self, trace: AIDecisionTrace) -> None:
        was_following_latest = (
            self.selected_ai_trace_index is None
            or self.selected_ai_trace_index >= len(self.ai_decision_traces) - 1
        )
        self._write_ai_trace_files(trace)
        self.ai_decision_traces.append(trace)
        overflow = max(0, len(self.ai_decision_traces) - AI_TRACE_MEMORY_LIMIT)
        if overflow:
            del self.ai_decision_traces[:overflow]
            self.ai_trace_dropped_count += overflow
            if self.selected_ai_trace_index is not None:
                self.selected_ai_trace_index -= overflow
                if self.selected_ai_trace_index < 0:
                    self.selected_ai_trace_index = None
                    self.ai_trace_detail_key = None
                    self.ai_trace_detail_text = ""
        if was_following_latest:
            self.selected_ai_trace_index = len(self.ai_decision_traces) - 1

    def _write_ai_trace_files(self, trace: AIDecisionTrace) -> None:
        try:
            AI_TRACE_DIR.mkdir(parents=True, exist_ok=True)
            detail = self._format_ai_trace_detail(trace)
            AI_TRACE_LAST_FILE.write_text(detail, encoding="utf-8")
            record = {
                "tick": trace.tick,
                "player_id": trace.player_id,
                "player_name": trace.player_name,
                "provider": trace.provider,
                "model": trace.model,
                "goal": trace.goal,
                "action_kind": trace.action_kind,
                "control_id": trace.control_id,
                "target_label": trace.target_label,
                "target_type": trace.target_type,
                "target_position": trace.target_position,
                "rationale": trace.rationale,
                "expected_effect": trace.expected_effect,
                "result_ok": trace.result_ok,
                "result_message": trace.result_message,
                "result_data": trace.result_data,
                "observation_summary": trace.observation_summary,
                "action_payload": trace.action_payload,
                "model_output": trace.model_output,
                "events_before": trace.events_before,
                "events_after": trace.events_after,
            }
            with AI_TRACE_LOG_FILE.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:  # pragma: no cover - diagnostics should never block play
            self.ai_definition_status = f"Could not write AI trace file: {exc}"

    def _build_ai_trace(
        self,
        player_id: str,
        config: AgentRuntimeConfig,
        observation: object,
        action: dict[str, object],
        result: dict[str, object],
        events_before: tuple[str, ...],
        model_output: str,
    ) -> AIDecisionTrace:
        player = self.session.players[player_id]
        result_data = result.get("data", {})
        if not isinstance(result_data, dict):
            result_data = {"value": result_data}
        action_payload = dict(action)
        control_id = str(action_payload.get("control_id") or "")
        target = self.session.resolve_control(player_id, control_id) if control_id else None
        target_label = ""
        target_type = ""
        target_position = ""
        target_local_x: int | None = None
        target_local_y: int | None = None
        if target is not None:
            target_label = str(target.get("label", ""))
            target_type = str(target.get("type", ""))
            target_position = f"global {target.get('global_x')},{target.get('global_y')} | local {target.get('local_x')},{target.get('local_y')}"
            target_local_x = int(target["local_x"])
            target_local_y = int(target["local_y"])
        elif str(action_payload.get("kind", "")).lower() == "move":
            target_label = "Requested player destination"
            target_type = "move"
            target_position = f"global {action_payload.get('global_x')},{action_payload.get('global_y')}"
        window = self.session._ensure_window(player.window_origin)
        tick = int(self._observation_player_value(observation, "tick", window.world.tick))
        return AIDecisionTrace(
            tick=tick,
            player_id=player_id,
            player_name=player.name,
            provider=config.provider,
            model=config.model,
            goal=config.goal,
            action_kind=str(action_payload.get("kind", "")),
            control_id=control_id,
            target_label=target_label,
            target_type=target_type,
            target_position=target_position,
            target_local_x=target_local_x,
            target_local_y=target_local_y,
            rationale=str(action_payload.get("rationale", "")),
            expected_effect=str(action_payload.get("expected_effect", "")),
            result_ok=bool(result.get("ok", False)),
            result_message=str(result.get("message", "")),
            result_data=result_data,
            observation_summary=self._summarize_ai_observation(observation),
            action_payload=action_payload,
            model_output=model_output,
            events_before=events_before,
            events_after=self._recent_ai_event_lines(window.world),
        )

    def _build_ai_error_trace(self, player_id: str, exc: Exception) -> AIDecisionTrace:
        player = self.session.players.get(player_id)
        config = self.agent_configs.get(player_id, AgentRuntimeConfig())
        if player is None:
            return AIDecisionTrace(player_id=player_id, provider=config.provider, result_message=str(exc))
        window = self.session._ensure_window(player.window_origin)
        try:
            observation = self.agent_control.observe(player_id, max_controls=24)
        except Exception:  # pragma: no cover - best effort diagnostics
            observation = {}
        return AIDecisionTrace(
            tick=window.world.tick,
            player_id=player_id,
            player_name=player.name,
            provider=config.provider,
            model=config.model,
            goal=config.goal,
            action_kind="error",
            result_ok=False,
            result_message=str(exc),
            observation_summary=self._summarize_ai_observation(observation),
            events_before=self._recent_ai_event_lines(window.world),
            events_after=self._recent_ai_event_lines(window.world),
        )

    def _summarize_ai_observation(self, observation: object) -> dict[str, object]:
        if not isinstance(observation, dict):
            return {}
        player = observation.get("player", {})
        metrics = observation.get("metrics", {})
        controls = observation.get("controls", [])
        goals = observation.get("goals", [])
        events = observation.get("events", [])
        if not isinstance(player, dict):
            player = {}
        if not isinstance(metrics, dict):
            metrics = {}
        if not isinstance(controls, list):
            controls = []
        if not isinstance(goals, list):
            goals = []
        if not isinstance(events, list):
            events = []
        counts: dict[str, int] = {}
        top_controls: list[dict[str, object]] = []
        for control in controls:
            if not isinstance(control, dict):
                continue
            control_type = str(control.get("type", "unknown"))
            counts[control_type] = counts.get(control_type, 0) + 1
            if len(top_controls) < 10:
                top_controls.append(
                    {
                        "id": control.get("id"),
                        "label": control.get("label"),
                        "type": control_type,
                        "actions": control.get("actions"),
                        "state": control.get("state") or control.get("entity_state"),
                        "risk": control.get("risk"),
                        "score": control.get("score"),
                    }
                )
        return {
            "player": {
                "tick": player.get("tick"),
                "position": (player.get("global_x"), player.get("global_y")),
                "stage": player.get("stage"),
                "viability": player.get("viability"),
                "formations": player.get("formations"),
                "entities": player.get("entities"),
            },
            "metrics": {
                "stage": metrics.get("stage"),
                "viability": metrics.get("viability"),
                "order": metrics.get("order"),
                "activity": metrics.get("activity"),
                "max_memory": metrics.get("max_memory"),
            },
            "control_count": len(controls),
            "control_types": counts,
            "top_controls": top_controls,
            "goals": goals[:5],
            "events": events[-5:],
        }

    @staticmethod
    def _observation_player_value(observation: object, key: str, default: object) -> object:
        if isinstance(observation, dict):
            player = observation.get("player", {})
            if isinstance(player, dict):
                return player.get(key, default)
        return default

    @staticmethod
    def _recent_ai_event_lines(world: World, count: int = 8) -> tuple[str, ...]:
        return tuple(
            f"{event.tick} | {event.kind} | {event.title}"
            + (f" | {event.detail}" if event.detail else "")
            for event in world.event_log[-count:]
        )

    def _clear_selection(self) -> None:
        self.selected_world_index = 0
        self.selected_world_anchor = None
        self.selected_entity_index = 0
        self.selected_anchor = None
        self.selected_control_index = 0
        self.probe_cell = None
        self.probe_history.clear()
        self._last_probe_tick = -1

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
                rgb = charge_rgb * 0.56 + phase_rgb * 0.22 + self._capacity_rgb(capacity) * 0.22
                if self.show_emergence_glow:
                    rgb = self._emergence_rgb(rgb, self.world.control_memory, capacity)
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
            int(self.world.tick // 16),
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
                substrate, capacity, charge, phase, _memory = self.world.sample_ambient_fields(
                    gx,
                    gy,
                    self.world.tick,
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
                rgb = charge_rgb * 0.50 + phase_rgb * 0.20 + self._capacity_rgb(capacity) * 0.30
                if self.show_emergence_glow and control_memory is not None:
                    rgb = self._emergence_rgb(rgb, control_memory, capacity)
        return rgb

    def _emergence_rgb(self, rgb: np.ndarray, control_memory: np.ndarray, capacity: np.ndarray) -> np.ndarray:
        memory = np.clip(control_memory, 0.0, 1.0)[..., None]
        organized = np.clip((capacity - 4.2) / 5.0, 0.0, 1.0)[..., None]
        glow = np.clip(memory * 0.78 + memory * organized * 0.55, 0.0, 1.0)
        target = np.empty_like(rgb, dtype=np.float64)
        target[..., 0] = 255.0
        target[..., 1] = 218.0
        target[..., 2] = 92.0
        return rgb * (1.0 - glow * 0.68) + target * (glow * 0.68)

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
