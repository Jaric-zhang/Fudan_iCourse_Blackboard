"""Restore the encrypted ZIP produced by the GitHub Action."""
import argparse
from getpass import getpass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


def main():
    from src.data.crypto_box import decrypt, derive_new_password
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("blackboard-notes.zip"))
    args = parser.parse_args()
    key = derive_new_password(getpass("Student ID: "), getpass("UIS password at the time of the run: "))
    data = decrypt(args.archive.read_bytes(), key)
    with ZipFile(BytesIO(data)) as archive:
        if "timeline.json" not in archive.namelist() or archive.testzip() is not None:
            raise ValueError("Invalid notes archive")
    with args.out.open("xb") as output:
        output.write(data)
    print(args.out)


if __name__ == "__main__":
    main()
