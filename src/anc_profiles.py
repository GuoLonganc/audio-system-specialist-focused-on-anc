SCENE_TO_PROFILE = {
    "airport": "indoor_public",
    "shopping_mall": "indoor_public",
    "metro_station": "indoor_public",
    "street_pedestrian": "urban_outdoor",
    "public_square": "urban_outdoor",
    "street_traffic": "urban_outdoor",
    "tram": "transit",
    "bus": "transit",
    "metro": "transit",
    "park": "quiet_comfort",
}


PROFILE_DESCRIPTIONS = {
    "transit": "Stronger low-frequency-oriented suppression for steady rumble-like environments.",
    "urban_outdoor": "Balanced suppression for mixed outdoor noise with awareness of safety-related events.",
    "indoor_public": "Balanced mode for public indoor spaces with speech and broad-spectrum background noise.",
    "quiet_comfort": "Reduced aggressiveness for comfort and naturalness in quieter environments.",
}


def map_scene_to_profile(scene_label: str) -> str:
    return SCENE_TO_PROFILE.get(scene_label, "indoor_public")
