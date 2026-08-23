#!/usr/bin/env python3
"""Select a usable socket interface for single-node distributed jobs."""

from __future__ import annotations

import argparse
import fcntl
import socket
import struct
from pathlib import Path


VIRTUAL_INTERFACE_PREFIXES = (
    "br-",
    "cni",
    "docker",
    "flannel",
    "tap",
    "tun",
    "veth",
    "virbr",
)


def _operstate(interface, sys_class_net):
    path = sys_class_net / interface / "operstate"
    try:
        return path.read_text().strip().lower()
    except OSError:
        return "unknown"


def _interfaces_with_ipv4(available):
    addressed = set()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for interface in available:
            request = struct.pack(
                "256s", interface.encode("utf-8")[:15]
            )
            try:
                fcntl.ioctl(sock.fileno(), 0x8915, request)
            except OSError:
                continue
            addressed.add(interface)
    return addressed


def _is_usable(interface, available, ipv4_interfaces, sys_class_net):
    return (
        interface in available
        and interface in ipv4_interfaces
        and _operstate(interface, sys_class_net) in {"up", "unknown"}
    )


def _default_route_interfaces(route_path):
    routes = []
    try:
        lines = route_path.read_text().splitlines()[1:]
    except OSError:
        return routes
    for line in lines:
        fields = line.split()
        if len(fields) < 8 or fields[1] != "00000000":
            continue
        try:
            flags = int(fields[3], 16)
            metric = int(fields[6])
        except ValueError:
            continue
        if flags & 0x1:
            routes.append((metric, fields[0]))
    return [interface for _, interface in sorted(routes)]


def select_distributed_interface(
    *,
    override=None,
    sys_class_net=Path("/sys/class/net"),
    route_path=Path("/proc/net/route"),
    ipv4_interfaces=None,
):
    """Return a usable interface, preferring the established cluster NIC."""
    try:
        available = {path.name for path in sys_class_net.iterdir()}
    except OSError as exc:
        raise RuntimeError(
            f"cannot enumerate network interfaces below {sys_class_net}"
        ) from exc
    if ipv4_interfaces is None:
        ipv4_interfaces = _interfaces_with_ipv4(available)
    else:
        ipv4_interfaces = set(ipv4_interfaces)

    if override:
        if not _is_usable(
            override, available, ipv4_interfaces, sys_class_net
        ):
            raise ValueError(
                f"requested interface {override!r} is unavailable, down, "
                "or lacks IPv4; "
                f"available={sorted(available)}, "
                f"with_ipv4={sorted(ipv4_interfaces)}"
            )
        return override

    if _is_usable(
        "eno1np0", available, ipv4_interfaces, sys_class_net
    ):
        return "eno1np0"

    for interface in _default_route_interfaces(route_path):
        if interface != "lo" and _is_usable(
            interface, available, ipv4_interfaces, sys_class_net
        ):
            return interface

    physical_fallbacks = sorted(
        interface
        for interface in available
        if interface != "lo"
        and not interface.startswith(VIRTUAL_INTERFACE_PREFIXES)
        and _is_usable(
            interface, available, ipv4_interfaces, sys_class_net
        )
    )
    if physical_fallbacks:
        return physical_fallbacks[0]
    if _is_usable("lo", available, ipv4_interfaces, sys_class_net):
        return "lo"
    raise RuntimeError(
        "no usable IPv4 socket interface found; "
        f"available={sorted(available)}, "
        f"with_ipv4={sorted(ipv4_interfaces)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--override",
        help="Require this exact interface instead of auto-detecting one",
    )
    args = parser.parse_args()
    print(select_distributed_interface(override=args.override))


if __name__ == "__main__":
    main()
