use causal_grid::gui::Gui;
use causal_grid::universe::Grid;

fn main() {
    let mut world = Grid::new();
    let mut gui = Gui::new(800, 600, "Causal Grid");

    for i in 300..400 {
        for j in 200..400 {
            world.debug_set(i, j);
        }
    }

    while gui.is_open() {
        gui.render(&world);
        world.next_iteration();

        // control speed
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}
