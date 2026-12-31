"""Extract only selected historical natural-disaster files from official archives."""
import argparse
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from bright_lab.data import TRAIN_EVENTS, VALID_EVENTS, event_name

FORMATS = {
    "_pre_disaster.tif": "pre-event",
    "_post_disaster.tif": "post-event",
    "_instance_damage.json": "target_instance_level",
}

def extract(archive, target):
    counts = {}
    with ZipFile(archive) as z:
        for member in z.infolist():
            name = PurePosixPath(member.filename).name
            for suffix, folder in FORMATS.items():
                if name.endswith(suffix) and event_name(name.removesuffix(suffix)) in TRAIN_EVENTS | VALID_EVENTS:
                    destination = target / folder / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, destination.open("wb") as dst:
                        shutil.copyfileobj(src,dst)
                    counts[folder] = counts.get(folder,0)+1
    if not counts:
        raise ValueError(f"No selected natural-disaster files in {archive}")
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives",type=Path,nargs="+")
    p.add_argument("--output",type=Path,default=Path("data/BRIGHT"))
    a=p.parse_args()
    for archive in a.archives:
        print(archive,extract(archive,a.output))

if __name__ == "__main__":
    main()
