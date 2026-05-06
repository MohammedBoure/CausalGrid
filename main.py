"""Run the Causal Grid application."""

try:
    from causal_grid.qt_app import main
except ImportError:
    from causal_grid.app import main


if __name__ == "__main__":
    main()
