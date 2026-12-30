"""SpectraX: reliability-aware multispectral super-resolution for Sentinel-2."""

__version__ = "0.1.0"

# Fixed channel order everywhere in this project.
BANDS = ("B02", "B03", "B04", "B08")
BAND_NAMES = ("Blue", "Green", "Red", "NIR")
SCALE = 4
