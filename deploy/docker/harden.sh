#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Last build step of both relsynth images (Dockerfile, deploy/docker/Dockerfile.service), run as root.
#
# The images run one Python program and never start a shell, a package manager, a pager, a mount or a
# login. The Debian packages that only provide those tools are removed here, so their open CVEs leave
# the image with them (most CVEs of a slim Debian base have no fix yet and sit in exactly these
# packages: util-linux, ncurses, perl-base, systemd's libraries, gzip, coreutils, apt). The dpkg status
# file is kept and updated, so scanners still see every package that remains.
#
# Then it checks that every native library the image runs still resolves: the Python interpreter and
# its extension modules, every compiled module in site-packages, and the ODBC driver when present. Each
# is listed by the dynamic loader, without running it; one missing library fails the build.
set -eu

# Python's interactive-only modules link ncurses/readline; nothing in relsynth imports them. _uuid links
# libuuid (util-linux, whose mount and nsenter CVEs scanners pin on it): without it the uuid module uses
# its pure-Python code (uuid4 reads os.urandom either way).
dyn="$(python3 -c 'import sysconfig; print(sysconfig.get_path("platstdlib"))')/lib-dynload"
rm -f "$dyn"/readline.*.so "$dyn"/_curses.*.so "$dyn"/_curses_panel.*.so "$dyn"/_uuid.*.so

# Removed if installed. Not removed: libc, dpkg and its status file, base-files and base-passwd (the
# accounts), ca-certificates, tzdata, and the libraries Python, OpenSSL, Kerberos, SQLite and ODBC link.
tools="apt libapt-pkg6.0 libapt-pkg7.0 debconf debian-archive-keyring perl-base \
  bash ncurses-bin ncurses-base libncursesw6 libtinfo6 libreadline8 libreadline8t64 readline-common \
  util-linux mount login login.defs passwd bsdutils libmount1 libsmartcols1 liblastlog2-2 libblkid1 libuuid1 \
  libsystemd0 libudev1 libpam-modules libpam-modules-bin libpam-runtime libpam0g libsemanage2 \
  libsemanage-common libsepol2 libaudit1 libaudit-common libcap-ng0 sysvinit-utils init-system-helpers \
  e2fsprogs libext2fs2 libext2fs2t64 libss2 logsave gzip tar diffutils findutils grep sed hostname \
  debianutils mawk gpgv sqv libgcrypt20 libgpg-error0 liblz4-1 libxxhash0 libseccomp2 sensible-utils \
  unixodbc"
# last, in a call of its own: the core utilities (rm, cp, ls) and the ACL/attribute libraries only they use.
# unixodbc above is only the isql/iusql tools: the ODBC libraries (libodbc2, libodbcinst2) stay. libselinux1
# and libpcre2-8-0 stay for dpkg, whose status file the scanners read.
core="coreutils libacl1 libattr1"

installed() {   # dash built-ins and dpkg-query only: grep and sed are gone after the first purge
  for p in "$@"; do
    case "$(dpkg-query -W -f='${db:Status-Abbrev}' "$p" 2>/dev/null)" in ii*) printf '%s\n' "$p" ;; esac
  done
  return 0
}
purge() {
  # their maintainer scripts would call the tools being removed: dpkg removes the files without them
  for p in "$@"; do
    for s in prerm postrm preinst postinst; do
      [ -e "/var/lib/dpkg/info/$p.$s" ] && : > "/var/lib/dpkg/info/$p.$s"
      [ -e "/var/lib/dpkg/info/$p:$(dpkg --print-architecture).$s" ] && : > "/var/lib/dpkg/info/$p:$(dpkg --print-architecture).$s"
    done
  done
  # --force-bad-path: dpkg wants tar, diff and rm on PATH even to remove packages; they go here too
  dpkg --purge --force-remove-essential --force-remove-protected --force-depends --force-bad-path "$@"
}

# shellcheck disable=SC2086
set -- $(installed $tools)
[ "$#" -eq 0 ] || { echo "harden.sh: removing $*"; purge "$@"; }

# every ELF file Python and the drivers load must resolve with the libraries left (checked before the
# core utilities go, and again after)
check() {
  python3 - <<'EOF'
import glob, os, subprocess, sys, sysconfig

loader = sorted(glob.glob("/lib/ld-linux*.so*") + glob.glob("/lib64/ld-linux*.so*"))
if not loader:
    sys.exit("harden.sh: no dynamic loader found")
# everything that can be loaded or run: Python and its modules, every shared library left in the system
# library folders (so libraries opened later with dlopen, such as the Kerberos/GSSAPI libraries of the ODBC
# driver and OpenSSL's provider modules, are covered too), the ODBC driver, and every program left on PATH
roots = {sysconfig.get_path("purelib"), sysconfig.get_path("platlib"), sysconfig.get_path("platstdlib"),
         "/usr/local/lib", "/usr/local/bin", "/opt/microsoft", "/usr/bin", "/usr/sbin",
         *glob.glob("/usr/lib/*-linux-gnu"), *glob.glob("/lib/*-linux-gnu")}
files = [sys.executable]
seen = set()
for root in roots:
    for d, _, names in os.walk(root):
        for n in names:
            p = os.path.join(d, n)
            if not os.path.isfile(p) or os.path.realpath(p) in seen:
                continue
            seen.add(os.path.realpath(p))
            with open(p, "rb") as f:
                if f.read(4) == b"\x7fELF":
                    files.append(p)
missing = []
for p in files:
    r = subprocess.run([loader[0], "--list", p], capture_output=True, text=True)
    missing += [f"{p}: {line.strip()}" for line in r.stdout.splitlines() if "not found" in line]
if missing:
    print("\n".join(missing), file=sys.stderr)
    sys.exit(f"harden.sh: {len(missing)} unresolved libraries")
print(f"harden.sh: {len(files)} native files resolve")
import ssl, sqlite3, uuid, zlib, bz2, lzma, ctypes, hashlib, decimal  # noqa: E401,F401
uuid.uuid4(); uuid.uuid1()
print("harden.sh:", ssl.OPENSSL_VERSION, "| SQLite", sqlite3.sqlite_version)
EOF
}
check

set -- $(installed $core)
if [ "$#" -gt 0 ]; then
  # nothing after this call may use rm, cp or ls
  echo "harden.sh: removing $*"
  purge "$@"
fi
check
