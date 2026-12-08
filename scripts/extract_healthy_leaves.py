#!/usr/bin/env python
"""Extract only the PlantVillage 'healthy' color-image classes from data.zip, build the stem,img,host manifest
Part B step 7 needs, then delete the zip (it also contains grayscale/segmented copies and every diseased class,
which this study does not use). Source: mohanty/PlantVillage on Hugging Face (CC-BY-SA-3.0), mirroring
spMohanty/PlantVillage-Dataset (Mohanty, Hughes & Salathe 2016). Restricted to the 12 healthy classes whose host
also appears in PlantSeg's own taxonomy (src/datasets/taxonomy.py), so the false-positive study is on crops the
segmentation model actually knows.
"""
import csv
import os
import zipfile

ROOT = "data/external/plantvillage_raw"
ZIP = os.path.join(ROOT, "data.zip")
OUT_IMG_DIR = "data/external/plantvillage_healthy/images"
MANIFEST = "data/external/plantvillage_healthy/manifest.csv"

# PlantVillage healthy-class folder name -> PlantSeg host name (src/datasets/taxonomy.py)
HOST_MAP = {
    "Apple___healthy": "Apple",
    "Blueberry___healthy": "Blueberry",
    "Cherry_(including_sour)___healthy": "Cherry",
    "Corn_(maize)___healthy": "Corn",
    "Grape___healthy": "Grape",
    "Peach___healthy": "Peach",
    "Pepper,_bell___healthy": "Bell pepper",
    "Potato___healthy": "Potato",
    "Raspberry___healthy": "Raspberry",
    "Soybean___healthy": "Soybean",
    "Strawberry___healthy": "Strawberry",
    "Tomato___healthy": "Tomato",
}


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
        for folder, host in HOST_MAP.items():
            prefix = f"raw/color/{folder}/"
            members = [n for n in names if n.startswith(prefix) and not n.endswith("/")]
            print(f"{folder} -> {host}: {len(members)} images")
            for n in members:
                stem = f"{host.replace(' ', '_')}__{os.path.splitext(os.path.basename(n))[0]}"
                out_path = os.path.join(OUT_IMG_DIR, stem + os.path.splitext(n)[1])
                with z.open(n) as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
                rows.append((stem, out_path, host))
    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "img", "host"])
        w.writerows(rows)
    print(f"wrote {len(rows)} healthy images -> {MANIFEST}")


if __name__ == "__main__":
    main()
