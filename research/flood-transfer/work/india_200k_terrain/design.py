"""Study design shared by the public terrain inventory and local checks."""

TERRAIN = ("elevation", "slope", "hand", "distance_to_river", "relief_300m", "ndvi")
PROFILES = {
    "Laos": dict(zip(TERRAIN, [(150, 450), (0, 22), (0, 65), (0, 2400), (0, 135), (.40, .87)], strict=True)),
    "Yeoju": dict(zip(TERRAIN, [(30, 80), (0, 12), (0, 16), (0, 1650), (0, 65), (.20, .60)], strict=True)),
}
TARGET_PAIRS = {"Laos": 20_000, "Yeoju": 5_000}
