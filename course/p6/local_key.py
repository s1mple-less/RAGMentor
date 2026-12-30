"""Per-user Windows DPAPI storage for the local interactive server."""
import ctypes as ct
import getpass
import os
from pathlib import Path
import re


class Blob(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("data", ct.c_void_p)]


def transform(data, protect):
    source = ct.create_string_buffer(data)
    incoming = Blob(len(data), ct.addressof(source))
    outgoing = Blob()
    api = ct.windll.crypt32
    operation = api.CryptProtectData if protect else api.CryptUnprotectData
    if not operation(ct.byref(incoming), None, None, None, None, 1, ct.byref(outgoing)):
        raise ct.WinError()
    try:
        return ct.string_at(outgoing.data, outgoing.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(outgoing.data))


def key_path():
    return Path(os.environ["LOCALAPPDATA"]) / "RAGMentor" / "deepseek.dpapi"


def load_key():
    if os.name != "nt" or not key_path().is_file():
        return None
    try:
        return transform(key_path().read_bytes(), False).decode("ascii")
    except (OSError, ValueError):
        print("Could not read the stored DeepSeek key. Using local answers.")
        return None


if __name__ == "__main__":
    key = getpass.getpass("DeepSeek key (hidden): ").strip()
    if not re.fullmatch(r"sk-[A-Za-z0-9_-]+", key):
        raise SystemExit("Invalid format, no changes made")
    path = key_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    encrypted = transform(key.encode("ascii"), True)
    if transform(encrypted, False).decode("ascii") != key:
        raise SystemExit("DPAPI check failed")
    temp = path.with_suffix(".tmp")
    temp.write_bytes(encrypted)
    temp.replace(path)
    print("Saved and verified:", load_key() == key)
