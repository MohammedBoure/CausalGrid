use super::pixel::Pixel;

fn law1(center: &mut Pixel, neighbors: &[Option<&Pixel>]) {
    for n in neighbors {
        match n {
            Some(n) => {
                center.i = center.i.wrapping_add(n.i);
            }
            None => continue,
        }
    }
}

fn law2(center: &mut Pixel, neighbors: &[Option<&Pixel>]) {
    // todo!()
}

/// An array of functions that mutate a pixel depending on other pixels
pub const LAWS: [fn(&mut Pixel, &[Option<&Pixel>]); 2] = [law1, law2];
