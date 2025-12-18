use std::collections::BTreeMap;

use crate::Color;

/// The base unit of the world, everything is a Pixel
pub struct Pixel {
    i: i32,
}

impl Pixel {
    /// Constructor for Pixel
    fn new() -> Self {
        Pixel { i: 5 }
    }

    /// Convert a Pixel into a Color to render it on the screen
    pub fn into_color(&self) -> Color {
        Color { color: 0xAABB55 }
    }

    /// calculate the state of the Pixel in the next iteration according
    /// to the Laws and neighbor pixels
    fn evolve(&mut self, pixels: Vec<&Pixel>, laws: &[&impl Law]) {
        todo!()
    }
}

trait Law {
    fn apply();
}

/// a collection of pixels, represent the whole world (Grid)
pub struct Grid {
    /// Store the actual pixels in a BTreeMap,
    /// The choice of BTreeMap is for the O(log(n)) range function
    /// This function is essential for rendering only the pixels inside a range
    /// The drawbacks are the O(log(n)) insert time!!!
    /// But still, if we have 10^80 pixel (the number of atoms in the universe), it's only 266 step to insert another pixel.
    pixels: BTreeMap<i32, BTreeMap<i32, Pixel>>,
}

impl Grid {
    /// Constructor for World, return an empty world
    pub fn new() -> Self {
        todo!();
    }

    /// Moves the world one tick forward
    pub fn next_iteration(&mut self) {
        todo!();
    }

    pub fn get_pixels(&self) -> &BTreeMap<i32, BTreeMap<i32, Pixel>> {
        &self.pixels
    }
}
