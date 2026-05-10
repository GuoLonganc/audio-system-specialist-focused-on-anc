from __future__ import annotations

from anc_profiles import map_scene_to_profile


def main() -> None:
    example_scenes = ["bus", "street_traffic", "park", "airport"]
    for scene in example_scenes:
        profile = map_scene_to_profile(scene)
        print(f"{scene} -> {profile}")

    print("Next step: connect model predictions, metrics, and confusion matrix export.")


if __name__ == "__main__":
    main()
