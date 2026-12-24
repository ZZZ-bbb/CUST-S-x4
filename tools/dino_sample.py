"""Fetch only 48 members of the official DIV2K training archive for a pilot."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile
import struct
import zlib
from pathlib import Path
import requests
from sr_data import ROOT, DIV, SIZES, save, decode

URL = DIV + "DIV2K_train_HR.zip"
TOTAL = SIZES["train"][0]
PILOT = ROOT / "pilot" / "DIV2K_train_HR"


def read_range(i,j):
    for attempt in range(3):
        try:
            with requests.get(URL,headers={"Range":f"bytes={i}-{j-1}"},timeout=(15,60),stream=True) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {i}-{j-1}/{TOTAL}":
                    raise ValueError("Server did not return the requested ZIP range")
                data=r.content
                if len(data)!=j-i:
                    raise ValueError("Short ZIP range")
                return data
        except (requests.RequestException,ValueError):
            if attempt==2:
                raise


def extract(info):
    target = PILOT / Path(info.filename).name
    existing = ROOT / "train" / "DIV2K" / "HR" / target.name
    if target.exists() or existing.exists():
        data=(target if target.exists() else existing).read_bytes()
    else:
        i=info.header_offset
        buf=read_range(i,i+info.compress_size+1024)
        assert buf.startswith(b"PK\x03\x04")
        name, extra=struct.unpack_from("<HH",buf,26)
        assert buf[30:30+name].decode()==info.filename and info.compress_type==8
        off=30+name+extra
        data=zlib.decompress(buf[off:off+info.compress_size],-15)
    if zlib.crc32(data)!=info.CRC or len(data)!=info.file_size:
        raise ValueError(info.filename)
    h,w=decode(data).shape[:2]
    save(target,data)
    print(target.name,w,h,flush=True)


if __name__=="__main__":
    end=read_range(TOTAL-262144,TOTAL)
    # ZipFile handles the local offset of a central-directory-only buffer.
    with ZipFile(BytesIO(end)) as z:
        files = [z.getinfo(f"DIV2K_train_HR/{i:04}.png") for i in range(1,49)]
    for fi in files:
        fi.header_offset += TOTAL-len(end)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(extract,files))
