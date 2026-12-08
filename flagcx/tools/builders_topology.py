"""Explicit topology variants for the five-algorithm CI (float32, sum, OOP)."""
from uni_runner import UniRunnerWorkflow
from dsl_validation import validate_host_p2p_progress
from utils import AlgoType, Collective, CommDomain, RedOp, _effective_red_slices


def partition(offset, count, parts, index):
    base, extra = divmod(count, parts)
    return offset + index * base + min(index, extra), base + (index < extra)


def build_topology(run, envelope):
    selector = run["selector"]
    if selector not in (4, 6, 7):
        raise ValueError("This selector uses its native C++ topology path")
    plan = envelope["plan"]
    total = run["comm_bytes"] // 4
    env = run["environment"]
    slices = int(env.get("FLAGCX_UNIRUNNER_NSLICES", "1"))
    if not 1 <= slices <= 31:
        raise ValueError("Topology slices require distinct internal channels in [1,31]")
    if selector == 7 and total % 8:
        raise ValueError("AllGather needs equal per-rank contributions")
    red_slices = _effective_red_slices(total, 8, slices,
        int(env.get("FLAGCX_UNIRUNNER_NREDSLICES", "0")),
        int(env.get("FLAGCX_UNIRUNNER_REDSLICESIZE", "65536")))
    config = {"buffer_mode": 0, "topology_plan_hash": int(envelope["hash"])}
    if selector == 7:
        config["group_size"] = len(plan["groups"][0])
        count = total // 8
        workflow = UniRunnerWorkflow("topology-grouped-ag", Collective.AllGather,
            world_size=8, count=count, red_op=RedOp.nop, algo=AlgoType.grouped_ag,
            input_count=count, output_count=total, algorithm_config=config)
    else:
        config["num_slices"] = slices
        if selector == 6:
            config["num_red_slices"] = red_slices
        workflow = UniRunnerWorkflow("topology-ring-ag" if selector == 4 else "topology-sliced-ar",
            collective=Collective.Custom if selector == 4 else Collective.AllReduce,
            world_size=8, count=total, red_op=RedOp.nop if selector == 4 else RedOp.sum,
            algo=AlgoType.ring_ag if selector == 4 else AlgoType.sliced_ar,
            comm_op="all_reduce", input_count=total, output_count=total,
            scratch_count=total if selector == 6 else 0, algorithm_config=config)
    w = workflow
    nodes = plan["nodes"]

    def exchange(rank, peer_send, peer_recv, send_region, recv_region, parents, channel=1):
        send_ref, send_count = send_region
        recv_ref, recv_count = recv_region
        ops = []
        if send_count:
            ops.append(w.send(peer_send, send_ref, send_count, channel_id=channel))
        if recv_count:
            ops.append(w.recv(peer_recv, recv_ref, recv_count, channel_id=channel))
        if selector in (4, 6):
            # comm_domain selects an execution stream, not the transport. Keep
            # each ring step atomic on one stream, including mixed IPC/NET
            # steps. Splitting them creates rank-dependent join/FIFO order and
            # can invert two rings' IPC handshakes across ranks.
            return w.p2p(rank=rank, ops=ops, parents=parents,
                         comm_domain=CommDomain.ipc)
        by_domain = {}
        for op in ops:
            domain = CommDomain.net if nodes[rank] != nodes[op.peer_rank] else CommDomain.ipc
            by_domain.setdefault(domain, []).append(op)
        done = [w.p2p(rank=rank, ops=batch, parents=parents, comm_domain=domain)
                for domain,batch in by_domain.items()]
        if len(done) == 1:
            return done[0]
        return w.p2p(rank=rank, ops=[], parents=done or parents)

    def gather(rank, ring, owner_region, parent, channel=1):
        pos = ring.index(rank)
        for step in range(len(ring) - 1):
            tx, nx = owner_region(ring[(pos - step) % len(ring)])
            rx, nr = owner_region(ring[(pos - step - 1) % len(ring)])
            parent = exchange(rank, ring[(pos + 1) % len(ring)], ring[(pos - 1) % len(ring)],
                (w.output(tx), nx), (w.output(rx), nr), [parent], channel)
        return parent

    if selector == 4:
        for rank in range(8):
            offset, length = partition(0, total, 8, rank)
            copy = w.cpy(rank=rank, src=w.input(offset), dst=w.output(offset), count=length)
            for stripe, ring in enumerate(plan["rings"]):
                def region(owner):
                    off, size = partition(0, total, 8, owner)
                    return partition(off, size, len(plan["rings"]), stripe)
                gather(rank, ring, region, copy, stripe + 1)
    elif selector == 7:
        count = total // 8
        for group in plan["groups"]:
            for rank in group:
                copy = w.cpy(rank=rank, src=w.input(), dst=w.output(rank * count), count=count)
                if len(plan["groups"]) == 1:
                    ops = []
                    for peer in group:
                        if peer != rank:
                            ops += [w.send(peer, w.input(), count), w.recv(peer, w.output(peer * count), count)]
                    w.p2p(rank=rank, ops=ops, parents=[copy])
                else:
                    local = gather(rank, group, lambda owner: (owner * count, count), copy)
                    peer = plan["lane_peers"][rank]
                    net = exchange(rank, peer, peer, (w.input(), count), (w.output(peer * count), count), [copy])
                    joined = w.p2p(rank=rank, ops=[], parents=[local, net])
                    gather(rank, group, lambda owner: (plan["lane_peers"][owner] * count, count), joined, 2)
    else:
        # Local rings determine communication; the owner permutation determines
        # data identity. This distinction is essential for permuted NET lanes.
        groups = [plan["rings"][0]] if len(set(nodes)) == 1 else plan["groups"]
        owners = {}
        for lane, rank in enumerate(groups[0]):
            owners[rank] = lane
            if len(groups) == 2:
                owners[plan["lane_peers"][rank]] = lane
        for group in groups:
            for rank in group:
                for stripe in range(slices):
                    if len(groups) == 1:
                        ring = plan['rings'][stripe % len(plan['rings'])]
                    else:
                        ring = [r for r in plan['rings'][stripe % len(plan['rings'])] if r in group]
                        if any(plan['links'][a][b] <= 0 for a,b in zip(ring,ring[1:]+ring[:1])):
                            ring = group
                    pos = ring.index(rank)
                    base, span = partition(0, total, slices, stripe)
                    def region(owner):
                        return partition(base, span, len(group), owners[owner])
                    parent = None  # Disjoint scratch/output regions and channels.
                    for step in range(len(group) - 1):
                        tx_owner = ring[(pos - step - 1) % len(group)]
                        rx_owner = ring[(pos - step - 2) % len(group)]
                        tx, nt = region(tx_owner)
                        rx, nr = region(rx_owner)
                        received = exchange(rank, ring[(pos + 1) % len(group)], ring[(pos - 1) % len(group)],
                            (w.input(tx) if step == 0 else w.output(tx), nt),
                            (w.scratch(rx), nr), [] if parent is None else [parent], stripe + 1)
                        parent = w.red(rank=rank, input1=w.input(rx), input2=w.scratch(rx),
                            output=w.output(rx), count=nr, parents=[received])
                    if len(groups) == 2:
                        off, size = region(rank)
                        peer = plan["lane_peers"][rank]
                        received = exchange(rank, peer, peer, (w.output(off), size), (w.scratch(off), size), [parent], stripe + 1)
                        parent = w.red(rank=rank, input1=w.output(off), input2=w.scratch(off),
                            output=w.output(off), count=size, parents=[received], comm_domain=CommDomain.net)
                    gather(rank, ring, region, parent, stripe + 1)
    w.finalize()
    if selector in (4, 6):
        validate_host_p2p_progress(w, nodes, lane_streams=True,
                                   allow_red=selector == 6)
    return w
