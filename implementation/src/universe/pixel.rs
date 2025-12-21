use crate::Color;

use super::law;

/// The base unit of the world, everything is a Pixel
#[derive(Debug, Clone)]
pub struct Pixel {
    pub i: i32,
    pub j: i32,
}

impl Pixel {
    /// Constructor for Pixel
    fn new() -> Self {
        Pixel { i: 5, j: 2 }
    }

    /// Convert a Pixel into a Color to render it on the screen
    pub fn to_color(&self) -> Color {
        let r = (self.i.abs() % 256) as u32;
        let g = (self.j.abs() % 256) as u32;
        let b = ((self.i + self.j).abs() % 256) as u32;

        Color {
            color: (r << 16) | (g << 8) | b,
        }
    }

    /// calculate the state of the Pixel in the next iteration according
    /// to the Laws and neighbor pixels
    pub fn evolve(&mut self, neighbors: &[Option<&Pixel>]) {
        for law in law::LAWS {
            law(self, neighbors);
        }
    }
}
