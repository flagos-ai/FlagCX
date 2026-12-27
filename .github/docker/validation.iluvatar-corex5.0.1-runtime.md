# Iluvatar runtime validation (2026-12-03)

Source: BrianPei/FlagCX, branch tianshu-runtime, commit ef2ed00ae30952f2981a615f51ff66df65d58699.
Image: harbor.baai.ac.cn/flagos-dev/flagcx-iluvatar-corex5.0.1:0.14.1-runtime-20261203.
Published digest: sha256:2feec7eb06d0122f50de51fff0052a88c1c1057f8778ac9535373db93936ef5d.

The Dockerfile built successfully. The published image was pulled again by digest.
Python package metadata confirms flagcx==0.14.1+corex5.0.1 and gcovr==8.2 in /flagos;
import flagcx succeeded. CoreX clang, CMake and OpenMPI 4.1.6 were available.
The platform YAML passed .github/scripts/ci/load_platform_config.rb iluvatar.

Each suite ran in a fresh privileged Docker container with the platform YAML device,
network, IPC, RDMA and ulimit settings. A clean source copy was provided as /workspace.
The entry point was .github/scripts/ci/run_hardware_workload.sh iluvatar unittest
.github/scripts/set_env/iluvatar.sh <suite>. The checked-out source was compiled;
no test binaries were supplied by the installed wheel. Existing CI exclusions and
capability probes were retained, with no new skips. Final runs used the unchanged
platform environment: COREX_VISIBLE_DEVICES=all, CUDA_VISIBLE_DEVICES=4,5,14,15.
The server reported CoreX driver 5.0.0, sixteen BI-V150 device entries, and active mlx5_0.

| Suite | Final result |
| --- | --- |
| adaptor | PASS (exit 0) |
| core | PASS (exit 0) |
| device_api | PASS (exit 0) |
| device_api_host | PASS (exit 0) |
| device_api_unified_ir | PASS (exit 0) |
| p2p | PASS (exit 0) |
| rma | PASS (exit 0) |
| runner | PASS (exit 0) |
| service | PASS (exit 0) |
| symmem | PASS (exit 0) |

Core: 382 tests passed. Device API host: 45 tests passed plus the signal protocol model.
Service: 60 tests passed. Runner included HYBRID, NET and four-rank PXN checks.

## Existing capability skips

The following names were reported as skipped by the existing GoogleTest capability probes.
Additional filtered cases, including DMA-BUF registration, remain controlled by CI.

- adaptor: DeviceAdaptorTest.EventElapsedTime, DeviceAdaptorTest.GetManagedPointerType, DeviceAdaptorTest.StreamWaitValue64RemoteFlushCapability, GdrFlushPolicyTest.ActivePlatformUsesDocumentedDefault, IbConnectionGeometryMpiTest.MismatchedPeersFailConsistentlyWithoutPublishingConnectors, NetAdaptorInterface.IbucAdvertisesTwoSidedContract, NetAdaptorLoopback.IbucGpuSendRecvAndFlush, NetAdaptorLoopback.IbucMultiReceivePreservesSizesAndRequests, NetAdaptorLoopback.IbucRetransmissionResourcesAreReady, NetAdaptorLoopback.InteriorHostMrReusesRegistration, NetAdaptorLoopback.ListenerAcceptsSequentialConnections
- p2p: FlagcxP2pEngineReadTest.SharedBarexRefreshesPostHandshakeSegmentTable
- rma: RmaTest.DirectConsumerReadVisibility, RmaTest.DirectConsumerWriteVisibility, RmaTest.IpcGetSameStreamCompletion, RmaTest.IpcPutWithoutNetworkMr, RmaTest.IpcResolvedPeerPointerSupportsDirectCopy, RmaTest.MultipleSignals, RmaTest.PutSignalLarge, RmaTest.PutSignalSmall, RmaTest.SignalOnlyNoData
- runner: FlagCXCollTest.HybridPlannerRejectsOuterGroup
- symmem: SymMemTest.AsymmetricLocalDeregisterUsesCommonPublishSlot, SymMemTest.CrossNodeLocalCleanupFailureRetries, SymMemTest.CrossNodeMixedMultiSegmentVmmRejectsSymmetricAndRetriesVmm, SymMemTest.CrossNodeMixedVmmRejectsSymmetricAndRetriesIpc, SymMemTest.DirectGdrVmmPreservesMrRoute, SymMemTest.DmaBufUnavailableWithoutVaDoesNotPublishWindow, SymMemTest.DuplicateWindowsShareMrUntilLastDeregister, SymMemTest.FlatMapRollbackFailureRetainsOwnershipForRetry, SymMemTest.FullMeshRoundFailureConvergesAndRetries, SymMemTest.LsaMulticastOffsetsReuseAndBindFailureFallsBack, SymMemTest.LsaMulticastUnbindFailureRetainsWindowForRetry, SymMemTest.LsaReserveFailureDoesNotPublishWindow, SymMemTest.LsaWindowsShareArenaAndReuseReleasedOffset, SymMemTest.MrRollbackFailureRetainsWindowLeaseUntilRetry, SymMemTest.MulticastMappingWhenSupported, SymMemTest.OrdinaryAllocationUsesIpcWithVmmEnabled, SymMemTest.P2pDisabledLocalWindowAcquiresNetworkMrBeforePublish, SymMemTest.PublicRegistrationUsesVmmMrRouting, SymMemTest.RankLocalIpcFailureUsesNetworkMrFallback, SymMemTest.RankLocalMrFailureDoesNotPublishPartialWindow, SymMemTest.RankLocalSignalMrFailurePreservesErrorAndRetries, SymMemTest.RankLocalVmmPrepareFailureConvergesBeforeFdExchangeAndRetries, SymMemTest.RemotePeersWithoutNetworkDoNotPublishWindow, SymMemTest.SegmentedMapFailureDoesNotPublishNetworkOnlyWindow, SymMemTest.SegmentedVmmRegistrationUsesBoundedFds, SymMemTest.SegmentedVmmSubrangeMapsOnlyTouchedSegment, SymMemTest.SegmentedVmmWindowMapsDifferentPeerLayouts, SymMemTest.SignalRegistrationUsesAllocationProvenance, SymMemTest.UntrackedVmmMappingIsRejected, SymMemTest.VmmLsaMapFailureDoesNotPublishNetworkOnlyWindow, SymMemTest.VmmNetRouteCapabilityUnion, SymMemTest.VmmRollbackFailureConvergesBeforeMrMetadataExchange, SymWindowRollback.DisabledVmmOnOneRankConvergesBeforeVendorCalls, SymWindowRollback.DisabledVmmRejectsSymmetricBeforeEveryBackend, SymWindowRollback.PartialBuildCloseFailureRetainsSlotAndPreventsReuse, SymWindowRollback.PartialWindowBuildRetainsLeaseUntilLocalRetry, SymWindowRollback.PublishedSignalArrayFreeRejectsRegistrationRetry, SymWindowRollback.PublishedSignalPartialCloseRejectsRegistrationRetry, SymWindowRollback.SymmetricMapsWithoutBuildingLegacyIpc, SymWindowRollback.VendorSymmetricUsesVendorWindow

## Retained evidence

Full per-suite logs, GoogleTest reports, build/push logs and results.tsv are retained
on the build server under /data/flagcx-runtime-iluvatar-20261203/.
An initial attempt using a different device selection stalled during GPU 0 initialization;
its container was isolated and later removed. A subsequent adaptor container-name conflict
(exit 125) was rerun successfully. Neither attempt is counted as a passing run above.
The final ten results all use the branch default topology.

## Follow-up: host-driver prerequisite (2026-12-04)

The initial ten-suite result above does not establish compatibility with host
driver 5.0.0. Subsequent CI and extended validation exposed hangs in GPU
initialization and heterogeneous communication. On u121 (10.31.30.121), a
standalone Python program reported four devices but timed out allocating its
first torch.ones tensor, before loading a source FlagCX extension. The loaded
kernel module reports 5.0.0, whereas the image ships CoreX 5.0.1 userspace.
Host dmesg repeatedly reports unsupported ioctl 0x80188169 and a possible
UMD/KMD incompatibility. Host driver maintenance and a complete rerun are
required; the earlier unit-only success must not be treated as full rollout
validation. A version preflight now rejects the known older driver before
starting tests. The published image digest is unchanged.

On ub39, extended validation passed the Torch device preflight and homogeneous
Torch/perf modes, but heterogeneous communication hung. This remains unverified
on a compatible driver and is not claimed fixed by the version check.



## Historical selection experiment (2026-12-07; removed 2026-12-16)

The hardcoded 4,5,14,15 selection and the unconditional rejection of host
5.0.0 have been removed. The earlier claim that a driver upgrade was required
was too broad: on u121, the same image and host driver run healthy devices.
At that time, preparation selected four idle devices after bounded context and
allocation probes, carrying those indices into MPI node pairs and PXN.

On u121, with the unchanged 5.0.0 host driver, the final script was tested with
candidate scope 4,8,9,10,11. Physical GPU 4 failed its context probe; selection
continued with 8,9,10,11. All four selected devices passed torch.ones(4),
sum().item()==4 and synchronize. Node pairs were 8,9 and 10,11; PXN used
8,9,10,11. The unrestricted selection also passed its four-device Torch check.
No reboot, driver reload or GPU reset was performed.

Five hardware-independent regression checks cover busy/hung device exclusion,
explicit candidate scope, insufficient devices, malformed inventory and duplicate
rows. Bash syntax and Python compilation checks passed.

Evidence on u121: /data/flagcx-runtime-fix-20261207/selection-skip4.log and
selection-skip4.exit (0). This validates the initialization/configuration fix.
A full GitHub hardware CI run, including heterogeneous performance and Torch
communication, remains required; these are not claimed passed by this follow-up.

## Review correction (2026-12-16)

The dynamic selector and its driver-version helper have been removed. The runner's
explicit four-device allocation is passed into Docker and used unchanged by all
workloads, MPI node pairs and PXN. When unset, the original `4,5,14,15` topology
is retained. Empty or malformed allocations fail instead of selecting other GPUs.
The original workload assertions, all ten unit suites, and Perf/Torch filters
are preserved. The earlier selection experiment is historical evidence only;
it does not validate this revision or prove PXN relay coverage.
