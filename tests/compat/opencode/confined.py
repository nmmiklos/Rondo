"""Linux launcher for the isolated OpenCode process and its descendants."""

import ctypes as c
import errno
import os
import socket
import struct
import sys
from pathlib import Path


def check(value):
    if value < 0:
        code = c.get_errno()
        raise OSError(code, os.strerror(code))
    return value


def limit_network(ports):
    # Landlock ABI >= 4, x86-64. Restrict TCP destinations by port, including the
    # kernel's ephemeral range for the CLI's private --standalone server.
    libc = c.CDLL(None, use_errno=True)
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    connect_tcp = 1 << 1
    rules = struct.pack("QQ", 0, connect_tcp)
    fd = check(libc.syscall(444, rules, len(rules), 0))  # landlock_create_ruleset
    try:
        for port in ports:
            if not 1024 <= port <= 65535 or port in (8080, 8081, 8082):
                raise ValueError("unsafe fixture port")
            rule = struct.pack("QQ", connect_tcp, port)
            check(libc.syscall(445, fd, 2, rule, 0))  # LANDLOCK_RULE_NET_PORT
        check(libc.syscall(446, fd, 0))  # landlock_restrict_self
    finally:
        os.close(fd)

    # Don't allow a UDP DNS lookup to escape either.
    sec = c.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(sec.seccomp_init(0x7FFF0000))  # SCMP_ACT_ALLOW
    if not ctx:
        raise MemoryError()
    try:
        number = check(sec.seccomp_syscall_resolve_name(b"socket"))
        # SCMP_CMP_MASKED_EQ on socket type, ignoring CLOEXEC/NONBLOCK.
        arg = struct.pack("IIQQ", 1, 7, 15, socket.SOCK_DGRAM)
        check(sec.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, number, 1, arg))
        check(sec.seccomp_load(ctx))
    finally:
        sec.seccomp_release(ctx)


if __name__ == "__main__":
    ports = list(map(int, filter(None, sys.argv[1].split(","))))
    if "--standalone" in sys.argv:
        with Path("/proc/sys/net/ipv4/ip_local_port_range").open() as f:
            low, high = map(int, f.read().split())
        ports.extend(range(low, high + 1))
    limit_network(set(ports))
    os.execv("/usr/bin/opencode", ["opencode", *sys.argv[2:]])  # noqa: S606 - fixed binary
