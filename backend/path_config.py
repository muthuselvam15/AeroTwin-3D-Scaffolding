from pathlib import Path

# AeroTwin shared geometry paths
# Resolve paths relative to this configuration file.

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
ASSETS_DIR = BACKEND_DIR / "assets"

ORIGINAL_STL_PATH = ASSETS_DIR / "aerotwin_turbine_geometry.stl"
REPAIRED_STL_PATH = ASSETS_DIR / "aerotwin_turbine_geometry_repaired.stl"

# Validate required geometry files
for geometry_path in (ORIGINAL_STL_PATH, REPAIRED_STL_PATH):
    if not geometry_path.is_file():
        raise FileNotFoundError(
            f"Required turbine geometry not found: {geometry_path}"
        )

GENERATED_DIR = BACKEND_DIR / 'generated'
