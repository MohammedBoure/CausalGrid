use std::collections::BTreeMap;

use super::pixel::Pixel;

use crate::Color;

/// a collection of pixels, represent the whole world (Grid)
#[derive(Debug)]
pub struct Grid {
    /// Store the actual pixels in a BTreeMap,
    /// The choice of BTreeMap is for the O(log(n)) range function
    /// This function is essential for rendering only the pixels inside a range
    /// The drawbacks are the O(log(n)) insert time!!!
    /// But still, if we have 10^80 pixel (the number of atoms in the universe), it's only 266 step to insert another pixel.
    pixels: BTreeMap<i32, BTreeMap<i32, Pixel>>,
}

impl Grid {
    /// Constructor for Grid, return an empty world
    pub fn new() -> Self {
        Grid {
            pixels: BTreeMap::new(),
        }
    }

    /// Getter: returns an Option<&Pixel>
    fn get_pixel(&self, x: i32, y: i32) -> Option<&Pixel> {
        self.pixels.get(&x).and_then(|row| row.get(&y))
    }

    /// Setter: always sets the pixel
    fn set_pixel(&mut self, x: i32, y: i32, pixel: Pixel) {
        self.pixels
            .entry(x)
            .or_insert_with(BTreeMap::new)
            .insert(y, pixel);
    }

    #[cfg(debug_assertions)]
    pub fn debug_set(&mut self, x: i32, y: i32) {
        self.set_pixel(x, y, Pixel { i: 7, j: 4 })
    }

    #[cfg(not(debug_assertions))]
    pub fn debug_set(&mut self, x: i32, y: i32) {
        compile_error!("Attempted to use a debug-only function(debug_set) in a release build.")
    }

    /// Get surrounding neighbors of a pixel at (x, y)
    fn get_neighbors(&self, x: i32, y: i32) -> Vec<Option<&Pixel>> {
        let mut neighbors = Vec::with_capacity(8);

        for dx in -1..=1 {
            for dy in -1..=1 {
                // Skip the center pixel itself
                if dx == 0 && dy == 0 {
                    neighbors.push(None);
                    continue;
                }

                neighbors.push(self.get_pixel(x + dx, y + dy));
            }
        }

        neighbors
    }

    /// Moves the world one tick forward
    pub fn next_iteration(&mut self) {
        // Temporary storage for next state
        let mut next_pixels: BTreeMap<i32, BTreeMap<i32, Pixel>> = BTreeMap::new();

        // Iterate over all current pixels
        for (x, row) in &self.pixels {
            for (y, pixel) in row {
                // Get neighbors dynamically from current grid
                let neighbors = self.get_neighbors(*x, *y);

                // Clone pixel and evolve it
                let mut new_pixel = pixel.clone();
                new_pixel.evolve(&neighbors);

                // Store evolved pixel in temporary collection
                next_pixels
                    .entry(*x)
                    .or_insert_with(BTreeMap::new)
                    .insert(*y, new_pixel);
            }
        }

        // Replace old pixels with the fully updated grid
        self.pixels = next_pixels;
    }

    /// Returns pixels within the specified x and y ranges (exclusive end)
    pub fn get_pixels(
        &self,
        x_range: std::ops::Range<i32>,
        y_range: std::ops::Range<i32>,
    ) -> impl Iterator<Item = ((i32, i32), Color)> + '_ {
        self.pixels.range(x_range).flat_map(move |(x, row)| {
            row.range(y_range.clone())
                .map(move |(y, pixel)| ((*x, *y), pixel.to_color()))
        })
    }
}
