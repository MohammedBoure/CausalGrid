"""Pygame user interface for Causal Grid."""

from __future__ import annotations

import sys
import colorsys
from dataclasses import dataclass

import numpy as np
import pygame

from .constants import GRID_HEIGHT, GRID_WIDTH, MOTIVATIONS
from .entities import Entity
from .world import World


@dataclass
class Layout:
    cell: int = 6
    panel_width: int = 320
    grid_left: int = 0
    grid_top: int = 0

    @property
    def grid_width_px(self) -> int:
        return GRID_WIDTH * self.cell

    @property
    def grid_height_px(self) -> int:
        return GRID_HEIGHT * self.cell

    @property
    def width(self) -> int:
        return self.grid_width_px + self.panel_width

    @property
    def height(self) -> int:
        return max(720, self.grid_height_px)


class CausalGridApp:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Causal Grid")
        self.layout = Layout()
        self.screen = pygame.display.set_mode((self.layout.width, self.layout.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 16)
        self.small_font = pygame.font.SysFont("consolas", 13)
        self.title_font = pygame.font.SysFont("consolas", 24, bold=True)
        self.world = World(GRID_WIDTH, GRID_HEIGHT)
        self.phase_palette = self._build_phase_palette(self.world.phase_count)
        self.running = True
        self.paused = True
        self.speed_options = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 60.0)
        self.speed_index = len(self.speed_options) - 1
        self.sim_accumulator = 0.0
        self.max_steps_per_frame = 4
        self.view_mode = "composite"
        self.selected_index = 0
        self.selected_anchor: tuple[float, float] | None = None
        self.motivation_index = 0
        self.hover_cell: tuple[int, int] | None = None
        self.show_focus = True
        self.show_labels = True
        self.show_all_entities = True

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
            self.selected_index = closest_index
            return closest_entity
        self.selected_index %= len(self.world.entities)
        return self.world.entities[self.selected_index]

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            self._handle_events()
            if not self.paused:
                self._advance_simulation(dt)
            self._draw()
            pygame.display.flip()
        pygame.quit()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self._handle_key(event.key)
            elif event.type == pygame.MOUSEMOTION:
                self.hover_cell = self._screen_to_cell(event.pos)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse(event)

    def _handle_key(self, key: int) -> None:
        entity = self.selected_entity
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_r:
            self.world.reseed()
            self.selected_index = 0
            self.selected_anchor = None
            self.sim_accumulator = 0.0
        elif key == pygame.K_TAB:
            if self.world.entities:
                self.selected_index = (self.selected_index + 1) % len(self.world.entities)
                self.selected_anchor = self.world.entities[self.selected_index].center
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_v):
            self._cycle_view(key)
        elif key == pygame.K_f:
            self.show_focus = not self.show_focus
        elif key == pygame.K_l:
            self.show_labels = not self.show_labels
        elif key == pygame.K_o:
            self.show_all_entities = not self.show_all_entities
        elif key in (pygame.K_EQUALS, pygame.K_PLUS):
            self.speed_index = min(len(self.speed_options) - 1, self.speed_index + 1)
        elif key == pygame.K_MINUS:
            self.speed_index = max(0, self.speed_index - 1)
        elif key in (pygame.K_PERIOD, pygame.K_n):
            self.world.step(1)
            self._remember_selection()
        elif key == pygame.K_LEFT:
            self.world.apply_direct_push(entity, -1, 0)
        elif key == pygame.K_RIGHT:
            self.world.apply_direct_push(entity, 1, 0)
        elif key == pygame.K_UP:
            self.world.apply_direct_push(entity, 0, -1)
        elif key == pygame.K_DOWN:
            self.world.apply_direct_push(entity, 0, 1)
        elif key == pygame.K_q:
            self.world.rotate_entity_phase(entity, -1)
        elif key == pygame.K_e:
            self.world.rotate_entity_phase(entity, 1)
        elif key == pygame.K_w:
            self.world.emit_entity_wave(entity, 1.0)
        elif key == pygame.K_a and entity is not None:
            point = self._primary_point(entity)
            self.world.queue_signal(point[0], point[1], "accelerate", 1.0, delay=2)
        elif key == pygame.K_d and entity is not None:
            point = self._primary_point(entity)
            self.world.queue_signal(point[0], point[1], "decelerate", 0.8, delay=2)
        elif key == pygame.K_b:
            self.world.balance_entity(entity)
        elif key == pygame.K_m:
            self.motivation_index = (self.motivation_index + 1) % len(MOTIVATIONS)
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.world.apply_motivation(entity, MOTIVATIONS[self.motivation_index])

    def _cycle_view(self, key: int) -> None:
        modes = ("composite", "charge", "capacity", "phase", "waves")
        if key == pygame.K_1:
            self.view_mode = "composite"
        elif key == pygame.K_2:
            self.view_mode = "charge"
        elif key == pygame.K_3:
            self.view_mode = "capacity"
        elif key == pygame.K_4:
            self.view_mode = "phase"
        elif key == pygame.K_5:
            self.view_mode = "waves"
        else:
            self.view_mode = modes[(modes.index(self.view_mode) + 1) % len(modes)]

    def _handle_mouse(self, event: pygame.event.Event) -> None:
        cell = self._screen_to_cell(event.pos)
        if cell is None:
            return
        x, y = cell
        entity = self.world.entity_at(x, y)
        if event.button == 1:
            if entity is not None and entity in self.world.entities:
                self.selected_index = self.world.entities.index(entity)
                self.selected_anchor = entity.center
            else:
                self.world.add_balanced_charge(x, y, 0.75, radius=0)
        elif event.button == 3:
            self.world.emit_wave(x, y, 1.0)
        elif event.button == 4:
            self.speed_index = min(len(self.speed_options) - 1, self.speed_index + 1)
        elif event.button == 5:
            self.speed_index = max(0, self.speed_index - 1)

    def _advance_simulation(self, dt: float) -> None:
        self.sim_accumulator += dt * self.speed_options[self.speed_index]
        steps = min(int(self.sim_accumulator), self.max_steps_per_frame)
        if steps <= 0:
            return
        self.world.step(steps)
        self.sim_accumulator -= steps
        if steps == self.max_steps_per_frame and self.sim_accumulator > 1.0:
            self.sim_accumulator = 1.0
        self._remember_selection()

    def _remember_selection(self) -> None:
        entity = self.selected_entity
        if entity is not None:
            self.selected_anchor = entity.center

    def _screen_to_cell(self, pos: tuple[int, int]) -> tuple[int, int] | None:
        mx, my = pos
        lx = mx - self.layout.grid_left
        ly = my - self.layout.grid_top
        if lx < 0 or ly < 0:
            return None
        if lx >= self.layout.grid_width_px or ly >= self.layout.grid_height_px:
            return None
        return lx // self.layout.cell, ly // self.layout.cell

    def _draw(self) -> None:
        self.screen.fill((13, 15, 19))
        self._draw_grid()
        self._draw_entity_overlay()
        self._draw_legend()
        self._draw_panel()

    def _draw_grid(self) -> None:
        cell = self.layout.cell
        rgb = self._grid_rgb()
        surface_array = np.ascontiguousarray(np.swapaxes(rgb, 0, 1))
        surface = pygame.surfarray.make_surface(surface_array)
        if cell != 1:
            surface = pygame.transform.scale(
                surface,
                (self.layout.grid_width_px, self.layout.grid_height_px),
            )
        self.screen.blit(surface, (self.layout.grid_left, self.layout.grid_top))

        border = pygame.Rect(
            self.layout.grid_left,
            self.layout.grid_top,
            self.layout.grid_width_px,
            self.layout.grid_height_px,
        )
        pygame.draw.rect(self.screen, (46, 53, 62), border, 1)
        if self.hover_cell:
            hx, hy = self.hover_cell
            rect = pygame.Rect(
                self.layout.grid_left + hx * cell,
                self.layout.grid_top + hy * cell,
                cell,
                cell,
            )
            pygame.draw.rect(self.screen, (245, 245, 230), rect, 1)

    def _grid_rgb(self) -> np.ndarray:
        charge = self.world.s
        capacity = self.world.c
        phase = self.world.p % self.world.phase_count
        dim = (0.34 + 0.66 * np.clip(capacity / 10.0, 0.0, 1.0))[..., None]

        if self.view_mode == "capacity":
            rgb = self._capacity_rgb(capacity)
        elif self.view_mode == "phase":
            rgb = self.phase_palette[phase] * dim
        elif self.view_mode == "waves":
            rgb = self._waves_rgb()
        else:
            charge_rgb = self._charge_rgb(charge, dim)
            if self.view_mode == "charge":
                rgb = charge_rgb
            else:
                phase_rgb = self.phase_palette[phase] * dim
                rgb = charge_rgb * 0.72 + phase_rgb * 0.28
        return np.clip(rgb, 0, 255).astype(np.uint8)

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

    def _waves_rgb(self) -> np.ndarray:
        base = np.zeros((*self.world.wave_magnitude.shape, 3), dtype=np.float64)
        mag = np.clip(self.world.wave_magnitude / 1.2, 0.0, 1.0)
        base[..., 0] = 30.0 + 225.0 * mag
        base[..., 1] = 34.0 + 202.0 * mag
        base[..., 2] = 44.0 + 110.0 * mag
        return base

    def _draw_entity_overlay(self) -> None:
        entity = self.selected_entity
        cell = self.layout.cell
        for index, region in enumerate(self.world.worlds[:12], start=1):
            min_x, min_y, max_x, max_y = region.bounds
            rect = pygame.Rect(
                self.layout.grid_left + min_x * cell,
                self.layout.grid_top + min_y * cell,
                (max_x - min_x + 1) * cell,
                (max_y - min_y + 1) * cell,
            )
            pygame.draw.rect(self.screen, (76, 165, 158), rect, 1)
            if self.show_labels and rect.width >= 34 and rect.height >= 20:
                label = self.small_font.render(f"F{index}", True, (106, 236, 212))
                self.screen.blit(label, (rect.x + 3, rect.y + 2))

        if self.show_all_entities:
            for index, other in enumerate(self.world.entities[:18]):
                if other is entity:
                    continue
                self._draw_entity_outline(other, other.accent, 1, show_index=index + 1)

        if entity is None:
            return
        self._draw_entity_outline(entity, entity.accent, 2, show_index=self.selected_index + 1)

        highlight = pygame.Surface((cell, cell), pygame.SRCALPHA)
        highlight.fill((*entity.accent, 34))
        for x, y in entity.cells:
            self.screen.blit(
                highlight,
                (self.layout.grid_left + x * cell, self.layout.grid_top + y * cell),
            )

        for index, point in enumerate(entity.control_points[:8], start=1):
            self._draw_control_point(point, index, cell)
        if self.paused and entity.control_points:
            point = entity.control_points[0]
            px = self.layout.grid_left + point.x * cell + cell // 2
            py = self.layout.grid_top + point.y * cell + cell // 2
            pulse = 9 + int((pygame.time.get_ticks() // 180) % 4)
            pygame.draw.circle(self.screen, (255, 255, 245), (px, py), pulse, 2)

    def _draw_entity_outline(
        self,
        entity: Entity,
        color: tuple[int, int, int],
        width: int,
        show_index: int,
    ) -> None:
        cell = self.layout.cell
        xs = [x for x, _ in entity.cells]
        ys = [y for _, y in entity.cells]
        rect = pygame.Rect(
            self.layout.grid_left + min(xs) * cell,
            self.layout.grid_top + min(ys) * cell,
            (max(xs) - min(xs) + 1) * cell,
            (max(ys) - min(ys) + 1) * cell,
        )
        pygame.draw.rect(self.screen, color, rect, width)
        if self.show_labels and rect.width >= 22 and rect.height >= 18:
            label = self.small_font.render(str(show_index), True, color)
            self.screen.blit(label, (rect.x + 3, rect.y + 2))

    def _draw_control_point(self, point, index: int, cell: int) -> None:
        px = self.layout.grid_left + point.x * cell + cell // 2
        py = self.layout.grid_top + point.y * cell + cell // 2
        memory = float(self.world.control_memory[point.y, point.x])
        radius = max(5, int(cell * (0.46 + memory * 0.22)))
        color = self._control_color(point.kind)
        pygame.draw.circle(self.screen, (8, 10, 12), (px, py), radius + 3)
        pygame.draw.circle(self.screen, color, (px, py), radius)
        pygame.draw.circle(self.screen, (255, 255, 245), (px, py), radius + 1, 1)
        if self.show_labels:
            label = self.small_font.render(str(index), True, (8, 10, 12))
            label_rect = label.get_rect(center=(px, py))
            self.screen.blit(label, label_rect)

    def _draw_legend(self) -> None:
        x = self.layout.grid_left + 10
        y = self.layout.grid_top + 10
        panel = pygame.Surface((236, 86), pygame.SRCALPHA)
        panel.fill((9, 12, 16, 178))
        self.screen.blit(panel, (x, y))
        self._text("S charge: blue - / red +", x + 10, y + 8, self.small_font, (221, 226, 231))
        self._text("C capacity: dark to bright", x + 10, y + 28, self.small_font, (221, 226, 231))
        self._text("Control points: numbered", x + 10, y + 48, self.small_font, (255, 238, 128))
        self._text("Selected entity: yellow", x + 10, y + 66, self.small_font, (255, 238, 128))

    def _control_color(self, kind: str) -> tuple[int, int, int]:
        if kind == "sensor":
            return (118, 202, 255)
        if kind == "driver":
            return (255, 126, 86)
        if kind == "anchor":
            return (255, 226, 108)
        if kind == "stable":
            return (124, 224, 171)
        return (208, 176, 255)

    def _draw_panel(self) -> None:
        panel_x = self.layout.grid_width_px
        rect = pygame.Rect(panel_x, 0, self.layout.panel_width, self.layout.height)
        pygame.draw.rect(self.screen, (18, 21, 27), rect)
        pygame.draw.line(self.screen, (45, 52, 62), (panel_x, 0), (panel_x, self.layout.height), 1)

        x = panel_x + 22
        y = 22
        self._text("Causal Grid", x, y, self.title_font, (240, 242, 232))
        y += 42
        status = "paused" if self.paused else "running"
        self._text(f"state       {status}", x, y)
        y += 22
        self._text(f"tick        {self.world.tick}", x, y)
        y += 22
        metrics = self.world.genesis_metrics()
        self._text(f"stage       {metrics['stage']}", x, y)
        y += 22
        self._text(f"viability   {float(metrics['viability']) * 100.0:4.0f}%", x, y)
        y += 22
        self._text(f"view        {self.view_mode}", x, y)
        y += 22
        self._text(f"speed       {self.speed_options[self.speed_index]:.1f} t/s", x, y)
        y += 22
        self._text(f"signals     {len(self.world.signals)}", x, y)
        y += 22
        self._text(f"waves       {len(self.world.waves)}", x, y)
        y += 22
        self._text(f"formations  {len(self.world.worlds)}", x, y)
        y += 22
        self._text(f"chunks      {self.world.simulated_chunk_count}/{self.world.total_chunks}", x, y)
        y += 22
        self._text(f"K error     {self.world.conservation_error(): .2e}", x, y)
        y += 34

        self._text("Entities", x, y, self.font, (230, 232, 220))
        y += 24
        self._text(f"detected    {len(self.world.entities)}", x, y)
        y += 28

        entity = self.selected_entity
        if entity is None:
            self._text("selected    none", x, y)
            return

        self._text(f"selected    #{entity.id} {entity.name[:18]}", x, y)
        y += 22
        self._text(f"{entity.state} / {entity.kind}"[:28], x, y, self.font, (247, 236, 154))
        y += 24
        self._text(f"age/trend   {entity.age} / {entity.trend:+.2f}", x, y)
        y += 22
        self._text(f"cells       {entity.size}", x, y)
        y += 22
        self._text(f"points      {len(entity.control_points)}", x, y)
        y += 22
        self._text(f"motivation  {MOTIVATIONS[self.motivation_index]}", x, y)
        y += 32

        y = self._bar(x, y, "stability", entity.stability, (252, 113, 76))
        y = self._bar(x, y, "coherence", entity.coherence, (94, 177, 255))
        y = self._bar(x, y, "plasticity", entity.plasticity, (91, 210, 165))
        y = self._bar(x, y, "memory", entity.memory, (255, 220, 112))
        y += 14

        if entity.control_points:
            self._text("Control Points", x, y, self.font, (230, 232, 220))
            y += 24
            for point in entity.control_points[:6]:
                self._text(
                    f"{point.kind:<7} ({point.x:02d},{point.y:02d})",
                    x,
                    y,
                    self.small_font,
                    (190, 197, 205),
                )
                y += 18

        if self.world.messages:
            y += 14
            recent = " ".join(f"{value:02x}" for value in self.world.messages[-4:])
            self._text(f"message     {recent}", x, y, self.small_font, (190, 197, 205))
            y += 18

        if self.world.event_log:
            event = self.world.event_log[-1]
            y += 14
            self._text("Last Event", x, y, self.font, (230, 232, 220))
            y += 22
            self._text(f"{event.tick:>5} {event.kind[:10]}", x, y, self.small_font, (190, 197, 205))
            y += 18
            self._text(event.title[:32], x, y, self.small_font, (190, 197, 205))

        if self.show_focus:
            self._draw_focus_panel(panel_x + 22, self.layout.height - 238, 276, 206, entity)

    def _draw_focus_panel(self, x: int, y: int, width: int, height: int, entity: Entity) -> None:
        panel = pygame.Rect(x, y, width, height)
        pygame.draw.rect(self.screen, (12, 15, 20), panel)
        pygame.draw.rect(self.screen, (72, 83, 96), panel, 1)
        self._text("Focus", x + 10, y + 8, self.font, (240, 242, 232))

        cx = int(round(entity.center[0]))
        cy = int(round(entity.center[1]))
        radius = max(8, min(14, max(self._entity_span(entity) // 2 + 4, 8)))
        x0 = max(0, cx - radius)
        y0 = max(0, cy - radius)
        x1 = min(self.world.width, cx + radius + 1)
        y1 = min(self.world.height, cy + radius + 1)
        crop_rgb = self._grid_rgb()[y0:y1, x0:x1]
        if crop_rgb.size == 0:
            return
        surface_array = np.ascontiguousarray(np.swapaxes(crop_rgb, 0, 1))
        surface = pygame.surfarray.make_surface(surface_array)
        focus_rect = pygame.Rect(x + 10, y + 34, width - 20, height - 44)
        surface = pygame.transform.scale(surface, (focus_rect.width, focus_rect.height))
        self.screen.blit(surface, focus_rect)
        pygame.draw.rect(self.screen, (48, 55, 65), focus_rect, 1)

        scale_x = focus_rect.width / max(1, x1 - x0)
        scale_y = focus_rect.height / max(1, y1 - y0)
        entity_fill = pygame.Surface((1, 1), pygame.SRCALPHA)
        entity_fill.fill((255, 238, 128, 80))
        for cell_x, cell_y in entity.cells:
            if not (x0 <= cell_x < x1 and y0 <= cell_y < y1):
                continue
            rect = pygame.Rect(
                int(focus_rect.x + (cell_x - x0) * scale_x),
                int(focus_rect.y + (cell_y - y0) * scale_y),
                max(1, int(scale_x + 1)),
                max(1, int(scale_y + 1)),
            )
            pygame.draw.rect(self.screen, (255, 238, 128), rect, 1)

        for index, point in enumerate(entity.control_points[:8], start=1):
            if not (x0 <= point.x < x1 and y0 <= point.y < y1):
                continue
            px = int(focus_rect.x + (point.x - x0 + 0.5) * scale_x)
            py = int(focus_rect.y + (point.y - y0 + 0.5) * scale_y)
            radius_px = max(7, int(min(scale_x, scale_y) * 0.45))
            color = self._control_color(point.kind)
            pygame.draw.circle(self.screen, (8, 10, 12), (px, py), radius_px + 3)
            pygame.draw.circle(self.screen, color, (px, py), radius_px)
            label = self.small_font.render(str(index), True, (8, 10, 12))
            self.screen.blit(label, label.get_rect(center=(px, py)))

    def _entity_span(self, entity: Entity) -> int:
        xs = [x for x, _ in entity.cells]
        ys = [y for _, y in entity.cells]
        return max(max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)

    def _bar(
        self,
        x: int,
        y: int,
        label: str,
        value: float,
        color: tuple[int, int, int],
    ) -> int:
        self._text(f"{label:<10} {value * 100:5.1f}%", x, y, self.small_font)
        y += 18
        back = pygame.Rect(x, y, 230, 8)
        fill = pygame.Rect(x, y, int(230 * max(0.0, min(1.0, value))), 8)
        pygame.draw.rect(self.screen, (39, 44, 53), back)
        pygame.draw.rect(self.screen, color, fill)
        return y + 22

    def _text(
        self,
        text: str,
        x: int,
        y: int,
        font: pygame.font.Font | None = None,
        color: tuple[int, int, int] = (203, 208, 214),
    ) -> None:
        surface = (font or self.font).render(text, True, color)
        self.screen.blit(surface, (x, y))

    def _primary_point(self, entity: Entity) -> tuple[int, int]:
        if entity.control_points:
            point = entity.control_points[0]
            return point.x, point.y
        return int(entity.center[0]), int(entity.center[1])

    def _build_phase_palette(self, phase_count: int) -> np.ndarray:
        colors = []
        for phase in range(phase_count):
            red, green, blue = colorsys.hsv_to_rgb(phase / phase_count, 0.62, 0.95)
            colors.append((red * 255.0, green * 255.0, blue * 255.0))
        return np.array(colors, dtype=np.float64)


def main() -> None:
    try:
        app = CausalGridApp()
        app.run()
    except KeyboardInterrupt:
        pygame.quit()
        sys.exit(0)
