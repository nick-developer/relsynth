# SPDX-License-Identifier: Apache-2.0
"""Check that every dynamically linked ELF file of an image resolves its libraries.

Run by deploy/docker/harden.sh (the last build step of both images) before and after the last purge,
with no arguments: it scans the Python interpreter and its modules, site-packages, the ODBC driver and
every library and program left in the system folders. With folder arguments it scans only those (the
unit tests use this). Each file is listed by the dynamic loader (``ld.so --list``), which maps it
without running it; the check fails on a non-zero exit status of the loader (a dependency that cannot
be opened ends it with status 127) and on any dependency listed as "not found", and prints the
loader's own message for each failure.

Files the loader cannot list by design are skipped and counted: relocatable objects and core files
(only ET_EXEC and ET_DYN can be loaded), statically linked programs (no PT_DYNAMIC segment) and ELF
files for another machine or word size than the interpreter's.
"""

from __future__ import annotations

import glob
import os
import struct
# only the system dynamic loader is run, on files of the image being built
import subprocess  # nosec B404
import sys
import sysconfig

ET_EXEC, ET_DYN, PT_DYNAMIC, PT_INTERP = 2, 3, 2, 3

# Extension modules that are optional by design and need a library the images do not carry. They are
# reported, not failed. numba's TBB and OpenMP threading layers: numba tries them in turn and uses its
# own workqueue layer when they cannot load (numba docs, "The Threading Layers"); relsynth sets no layer.
OPTIONAL = (("numba/np/ufunc/", "tbbpool."), ("numba/np/ufunc/", "omppool."))


def optional(path: str) -> bool:
    """True for a module of OPTIONAL."""
    folder, name = os.path.split(path.replace(os.sep, "/"))
    return any(folder.endswith(d.rstrip("/")) and name.startswith(n) for d, n in OPTIONAL)


def elf_kind(path: str) -> tuple[int, int, int, bool] | None:
    """Return (class, machine, type, has PT_DYNAMIC) of an ELF file, or None for any other file."""
    try:
        with open(path, "rb") as f:
            ident = f.read(16)
            if len(ident) < 16 or ident[:4] != b"\x7fELF" or ident[4] not in (1, 2) or ident[5] not in (1, 2):
                return None
            cls, end = ident[4], "<" if ident[5] == 1 else ">"
            if cls == 2:
                head = f.read(48)
                e_type, e_machine = struct.unpack_from(end + "HH", head, 0)
                (e_phoff,) = struct.unpack_from(end + "Q", head, 16)
                e_phentsize, e_phnum = struct.unpack_from(end + "HH", head, 38)
            else:
                head = f.read(36)
                e_type, e_machine = struct.unpack_from(end + "HH", head, 0)
                (e_phoff,) = struct.unpack_from(end + "I", head, 12)
                e_phentsize, e_phnum = struct.unpack_from(end + "HH", head, 26)
            dynamic = False
            for i in range(e_phnum):
                f.seek(e_phoff + i * e_phentsize)
                raw = f.read(4)
                if len(raw) == 4 and struct.unpack(end + "I", raw)[0] == PT_DYNAMIC:
                    dynamic = True
                    break
            return cls, e_machine, e_type, dynamic
    except (OSError, struct.error):
        return None


def default_roots() -> list[str]:
    """Everything an image can load or run: Python and its modules, the system library folders (so
    libraries opened later with dlopen, such as the Kerberos/GSSAPI libraries of the ODBC driver and
    OpenSSL's provider modules, are covered too), the ODBC driver and every program left on PATH."""
    paths = sysconfig.get_paths()
    return sorted({paths["purelib"], paths["platlib"], paths["platstdlib"], "/usr/local/lib",
                   "/usr/local/bin", "/opt/microsoft", "/usr/bin", "/usr/sbin",
                   *glob.glob("/usr/lib/*-linux-gnu"), *glob.glob("/lib/*-linux-gnu")})


def scan(roots: list[str], loader: str, extra: list[str] = (), notes: list[str] | None = None
         ) -> tuple[int, int, list[str]]:
    """List every dynamically linked ELF file under ``roots`` (plus ``extra``) with ``loader``.

    Returns (files checked, files skipped, failures); each failure names the file and the loader's
    message. A module of OPTIONAL that does not resolve goes to ``notes`` instead of the failures."""
    own = elf_kind(sys.executable)
    seen: set[str] = set()
    checked, skipped, failures = 0, 0, []
    candidates = list(extra)
    for root in roots:
        for d, _, names in os.walk(root):
            candidates += [os.path.join(d, n) for n in names]
    for p in candidates:
        real = os.path.realpath(p)
        if real in seen or not os.path.isfile(real):
            continue
        seen.add(real)
        kind = elf_kind(real)
        if kind is None:
            continue
        cls, machine, e_type, dynamic = kind
        if e_type not in (ET_EXEC, ET_DYN) or not dynamic or (own and (cls, machine) != own[:2]):
            skipped += 1
            continue
        checked += 1
        # the system loader by its fixed path, file names from os.walk, no shell
        r = subprocess.run([loader, "--list", real], capture_output=True, text=True, check=False)  # noqa: S603  # nosec B603
        lines = [ln.strip() for ln in (r.stdout + r.stderr).splitlines()]
        bad = [ln for ln in lines if "not found" in ln]
        if r.returncode != 0 or bad:
            msg = f"{p}: exit {r.returncode}: " + ("; ".join(bad or lines) or "no output")
            if optional(p) and notes is not None:
                notes.append(msg)
            else:
                failures.append(msg)
    return checked, skipped, failures


def interpreter(path: str) -> str | None:
    """The program interpreter (PT_INTERP) an ELF executable names, or None."""
    try:
        with open(path, "rb") as f:
            ident = f.read(16)
            if ident[:4] != b"\x7fELF":
                return None
            end = "<" if ident[5] == 1 else ">"
            if ident[4] == 2:
                head = f.read(48)
                (phoff,) = struct.unpack_from(end + "Q", head, 16)
                phentsize, phnum = struct.unpack_from(end + "HH", head, 38)
                fmt = end + "IIQQ"     # p_type, p_flags, p_offset, p_vaddr
            else:
                head = f.read(36)
                (phoff,) = struct.unpack_from(end + "I", head, 12)
                phentsize, phnum = struct.unpack_from(end + "HH", head, 26)
                fmt = end + "IIII"     # p_type, p_offset, p_vaddr, p_paddr
            for i in range(phnum):
                f.seek(phoff + i * phentsize)
                ph = f.read(phentsize)
                p_type = struct.unpack_from(end + "I", ph, 0)[0]
                if p_type == PT_INTERP:
                    off = struct.unpack_from(fmt, ph, 0)[2 if ident[4] == 2 else 1]
                    size = struct.unpack_from(end + ("Q" if ident[4] == 2 else "I"), ph, 32 if ident[4] == 2 else 16)[0]
                    f.seek(off)
                    return f.read(size).rstrip(b"\0").decode()
    except (OSError, struct.error, UnicodeDecodeError):
        return None
    return None


def find_loader() -> str:
    """The dynamic loader of this interpreter (not another word size's, such as a 32-bit ld-linux.so.2
    that sorts first on multilib hosts)."""
    named = interpreter(os.path.realpath(sys.executable))
    if named and os.path.isfile(named):
        return named
    loaders = sorted(glob.glob("/lib64/ld-linux*.so*") + glob.glob("/lib/ld-linux*.so*"))
    if not loaders:
        sys.exit("harden.sh: no dynamic loader found")
    return loaders[0]


def main(argv: list[str]) -> int:
    roots = argv or default_roots()
    notes: list[str] = []
    checked, skipped, failures = scan(roots, find_loader(), [] if argv else [sys.executable], notes)
    for n in notes:
        print(f"harden.sh: optional module, not loadable here: {n}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        print(f"harden.sh: {len(failures)} native files do not resolve", file=sys.stderr)
        return 1
    print(f"harden.sh: {checked} native files resolve ({skipped} static, relocatable or foreign ELF files skipped)")
    if not argv:
        import bz2, ctypes, decimal, hashlib, lzma, sqlite3, ssl, uuid, zlib  # noqa: E401,F401

        uuid.uuid4()
        print("harden.sh:", ssl.OPENSSL_VERSION, "| SQLite", sqlite3.sqlite_version)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
