"""Read config.yaml and add values derived from it."""
import yaml


def load_config(path="config.yaml"):
    """Load the YAML file and return a nested dictionary."""
    with open(path) as f:
        cfg = yaml.safe_load(f)

    # derived image values
    img = cfg["images"]
    img["crop_margin"] = (img["img_size"] - img["crop_size"]) // 2    # pixels removed on each side
    img["box_scale"] = img["img_size"] / img["raw_size"]              # converts boxes from 1024 to 224 coordinates

    # derived paths
    p = cfg["paths"]
    p["img_dir"] = f"{p['data_dir']}/stage_2_train_images"
    p["labels_csv"] = f"{p['project_dir']}/stage_2_train_labels.csv"
    p["class_info_csv"] = f"{p['project_dir']}/stage_2_detailed_class_info.csv"
    p["meta_csv"] = f"{p['project_dir']}/metadata.csv"
    p["split_csv"] = f"{p['project_dir']}/split.csv"
    p["norm_json"] = f"{p['project_dir']}/norm_stats.json"
    p["npz"] = {s: f"{p['data_dir']}/{s}.npz" for s in ["train", "val", "test"]}   # local disk: heavy, easy to regenerate
    p["ckpt"] = {n: f"{p['project_dir']}/{n}.pt" for n in ["baseline", "balanced", "crop"]}
    return cfg
