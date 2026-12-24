"""Finish the other official scales without replacing any x4 files."""
from prepare_x4 import archive
from sr_data import MAN,div2k
import time

if __name__=="__main__":
    for scale_index in (2,1):
        for split in ("valid","train"):
            archive((split,scale_index))
    for _ in range(180):
        if (MAN/"div2k_x4_archives.csv").exists():
            break
        time.sleep(10)
    else:
        raise RuntimeError("First finish the x4 archives")
    div2k()
