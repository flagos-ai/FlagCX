# Iluvatar CI capability limits and restoration checks

Heterogeneous Perf `alltoallv` and `sendrecv`, plus heterogeneous Torch
`sendrecv` and pair teardown, are enabled for hardware validation. Heterogeneous
Perf `alltoall` is temporarily excluded: on runner 10.31.28.37 it stalled after
all ranks completed P2P proxy setup/connect and timed out after 15 minutes, while
homogeneous `alltoall` and `alltoallv` passed. See
[run 47777105338](https://github.com/flagos-ai/FlagCX/actions/runs/47777105338).
Restore it only after a CoreX run completes with verified data.

The earlier
[AlltoAll timeout on runner 10.31.30.121](https://github.com/flagos-ai/FlagCX/actions/runs/46810522625/job/143219517507),
[SendRecv warmup timeout on runner 10.31.30.32](https://github.com/flagos-ai/FlagCX/actions/runs/46849175894/job/143349369541)
and [Torch batch_isend_irecv timeout on runner 10.31.30.32](https://github.com/flagos-ai/FlagCX/actions/runs/46810522625/job/143219533829)
remain references for checking correctness and completion within the timeout.
The earlier AlltoAll timeout run did not reach heterogeneous AlltoAllv.

The runner now executes `FlagCXCollTest.SendRecv` in HYBRID P2P, forced NET
and PXN modes, and `FlagCXCollTest.AlltoAll` in PXN mode. Historical T-3/T-4
quarantine has been removed. The earlier failures were recorded in
[run 42185973360](https://github.com/flagos-ai/FlagCX/actions/runs/42185973360):
SendRecv timed out and neither logical node reported PXN relay traffic.
Restoration is complete only when a new CoreX hardware CI run confirms correct
data, completion without timeout, and relay traffic from both logical nodes.

The Iluvatar adaptor suite uses the shared required-by-default GPU MR policy.
`NetAdaptorLoopback.GpuIput`, `GpuIget`, `GpuBatchPutAndGet` and `GpuBounds`
must all execute and pass; an unsupported-capability skip fails the suite.

Other capability limits remain separate:

- T-1: VMM-only SymMem scenarios are gated by
  `FLAGCX_CI_SYMMEM_VMM_SUPPORTED=0`; IPC, NET fallback and route checks remain.
- T-5/T-6: tests retain their existing capability probes and individual skips
  for unsupported interfaces. No whole Adaptor, RMA or SymMem suite is excluded.
