#!/usr/bin/env python3
"""Measure sender CPU after small synchronous writes on the IB P2P engine.

Requires a loopback-capable RDMA NIC, USE_SHARED_P2P_ENGINE=0 and flagcx.api.
Pass this host's IPv4 address on FLAGCX_SOCKET_IFNAME. Use a fresh process
for each environment setting. For example, from the repository root run

    python3 test/perf/p2p/benchmark_idle.py <local-ip> build/lib/libflagcx.so

Two processes avoid the same-process memcpy path. Each reported CPU interval
starts after synchronous completion, with no RPC submitted during the interval.
The receiving process checks every byte. There is no machine-specific pass
threshold for times.
"""

import argparse
import ctypes
import multiprocessing
import socket
import time
from ipaddress import IPv4Address

from flagcx.api import FLAGCXLibrary

SIZE = 4096


def receive(pipe):
    if not pipe.poll(30):
        raise TimeoutError("timed out waiting for the other endpoint")
    return pipe.recv()


def receiver(pipe, library):
    api = FLAGCXLibrary(library)
    engine = api.flagcxP2pEngineCreate()
    buf = ctypes.create_string_buffer(SIZE)
    addr = ctypes.addressof(buf)
    try:
        api.flagcxP2pRegisterHost(engine, addr, SIZE)
        api.flagcxP2pStartRpcServer(engine)
        pipe.send((api.flagcxP2pGetRpcPort(engine), addr))
        while True:
            expected = receive(pipe)
            if expected is None:
                break
            if buf.raw != bytes([expected]) * SIZE:
                raise RuntimeError(f"unexpected payload for write {expected}")
            pipe.send(expected)
    finally:
        api.flagcxP2pEngineDestroy(engine)
        pipe.close()


def idle(label):
    start = time.monotonic_ns()
    cpu = time.process_time_ns()
    time.sleep(0.15)
    used = time.process_time_ns() - cpu
    elapsed = time.monotonic_ns() - start
    print(f"{label}  wall_ms={elapsed / 1e6:.3f}  cpu_ms={used / 1e6:.3f}")


def sender(pipe, library, host):
    api = FLAGCXLibrary(library)
    engine = api.flagcxP2pEngineCreate()
    buf = ctypes.create_string_buffer(SIZE)
    addr = ctypes.addressof(buf)
    try:
        api.flagcxP2pRegisterHost(engine, addr, SIZE)
        port, dst = receive(pipe)
        conn = api.flagcxP2pGetConn(engine, f"{host}:{port}")
        idle("connect")
        for tag in range(1, 8):
            # The first write wakes an idle pool. A second one follows
            # shortly afterwards, while the previous wait is still recent.
            ctypes.memset(addr, tag, SIZE)
            start = time.monotonic_ns()
            api.flagcxP2pBatchWriteSync(conn, [addr], [dst], [SIZE])
            elapsed = time.monotonic_ns() - start
            pipe.send(tag)
            if receive(pipe) != tag:
                raise RuntimeError("wrong acknowledgement")
            print(f"write={tag}  latency_us={elapsed / 1e3:.1f}")
            if tag % 2:
                time.sleep(0.002)
            else:
                idle(f"pair={tag // 2}")
    finally:
        api.flagcxP2pEngineDestroy(engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=IPv4Address)
    parser.add_argument("library")
    args = parser.parse_args()
    # The listener and the registered destination both belong to our child.
    with socket.socket() as check:
        check.bind((str(args.host), 0))
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    peer = ctx.Process(target=receiver, args=(child, args.library))
    peer.start()
    child.close()
    try:
        sender(parent, args.library, args.host)
        parent.send(None)
    finally:
        parent.close()
        peer.join(30)
        if peer.is_alive():
            peer.terminate()
            peer.join()
    if peer.exitcode != 0:
        raise RuntimeError(f"receiver exited with {peer.exitcode}")


if __name__ == "__main__":
    main()
