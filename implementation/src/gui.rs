use crate::Color;
use crate::universe::Grid;
use minifb::{Window, WindowOptions};

pub struct Gui {
    width: usize,
    height: usize,
    window: Window,
    buffer: Vec<u32>, // stores pixel colors as u32
}

impl Gui {
    pub fn new(width: usize, height: usize, title: &str) -> Self {
        let window = Window::new(title, width, height, WindowOptions::default())
            .expect("Unable to open window");

        let buffer = vec![0; width * height];

        Self {
            width,
            height,
            window,
            buffer,
        }
    }

    /// Render the grid to the GUI window
    pub fn render(&mut self, grid: &Grid) {
        // Clear buffer
        self.buffer.fill(0);

        // Get visible pixels
        let pixels: Vec<((i32, i32), Color)> = grid
            .get_pixels(0..self.width as i32, 0..self.height as i32)
            .collect();

        for ((x, y), color) in pixels {
            if x >= 0 && x < self.width as i32 && y >= 0 && y < self.height as i32 {
                let idx = y as usize * self.width + x as usize;
                self.buffer[idx] = color.color; // u32 color value
            }
        }

        // Update the window
        self.window
            .update_with_buffer(&self.buffer, self.width, self.height)
            .unwrap();
    }

    /// Check if the window is still open
    pub fn is_open(&self) -> bool {
        self.window.is_open()
    }
}
