#ifndef FLAGCX_KUNLUNXIN_IR_VIEWS_H_
#define FLAGCX_KUNLUNXIN_IR_VIEWS_H_

#include "../flagcx_device_wrapper.h"

using KlxCommPtr = const flagcxDevComm FLAGCX_IR_GLOBAL_PTR *;
using KlxMemPtr = const flagcxDevMem FLAGCX_IR_GLOBAL_PTR *;

static FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny
klxMakeCoopFromKind(flagcxCoopKind_t kind) {
  switch (kind) {
    case FLAGCX_COOP_BLOCK:
      return flagcxCoopAny(flagcxCoopBlock());
    case FLAGCX_COOP_WARP:
      return flagcxCoopAny(flagcxCoopWarp());
    case FLAGCX_COOP_THREAD:
      return flagcxCoopAny(flagcxCoopThread());
    default:
      FLAGCX_DEVICE_TRAP();
      return flagcxCoopAny(flagcxCoopThread());
  }
}

struct KlxCommView {
  KlxCommPtr p;

  FLAGCX_DEVICE_INLINE_FUNC int intraRank() const {
    return p->_commBase.intraRank;
  }

  FLAGCX_DEVICE_INLINE_FUNC int intraSize() const {
    return p->_commBase.intraSize;
  }

  FLAGCX_DEVICE_INLINE_FUNC XshmemBarrierBase<flagcxCoopAny>
  barrier(flagcxCoopAny coop, uint32_t index) const {
    if (!p)
      return {};
    return {coop,
            &p->_commBase,
            0,
            index,
            {p->_commBase.intraSize, p->_commBase.intraRank, 1}};
  }

  FLAGCX_DEVICE_INLINE_FUNC void peerExchange(flagcxCoopAny coop,
                                              uint32_t index, int distance,
                                              bool done) const {
#if defined(__arch_xpu3__)
    // Read the immutable descriptor in one transfer. This snapshot is
    // private to this invocation and never survives a channel exchange.
    DeviceAPI::Comm dc;
    GM2LM(&p->_commBase, &dc, sizeof(dc));
    const auto team =
        CommTraits<XshmemBackend>::Team{dc.intraSize, dc.intraRank, 1};
    // Bound the LM footprint. Larger teams use the original GM view.
    constexpr int inlinePeers = 8;
    if (dc.intraPeMap && dc.intraSize > 0 && dc.intraSize <= inlinePeers &&
        dc.intraSize <= dc.nRanks && dc.nRanks <= FLAGCX_XSHMEM_MAX_PES) {
      int peers[inlinePeers];
      GM2LM(dc.intraPeMap, peers, dc.intraSize * sizeof(int));
      XshmemBarrierBase<flagcxCoopAny, const int *> bar(coop, &dc, 0, index,
                                                        team, peers);
      return bar.peerExchange(dc.intraRank, distance, done);
    }
    XshmemBarrierBase<flagcxCoopAny> bar(coop, &dc, 0, index, team);
    bar.peerExchange(dc.intraRank, distance, done);
#else
    barrier(coop, index).peerExchange(intraRank(), distance, done);
#endif
  }
};

struct KlxMemView {
  KlxMemPtr p;

  FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
  intraPointer(FLAGCX_IR_OFFSET_TYPE offset, int peer) const {
    // Do not pass the i64 byte offset through xpu3's 32-bit size_t.
    if (!p || !p->_winBase.symBase || !p->_winBase.intraPeMap || peer < 0 ||
        peer >= p->_winBase.intraSize ||
        static_cast<uint64_t>(offset) >= p->_winBase.allocSize)
      return nullptr;
    return flagcxXshmemDevice::peerWritePtr(
        (FLAGCX_DEVICE_GLOBAL_PTR char *)p->_winBase.symBase + offset,
        p->_winBase.intraPeMap[peer]);
  }
};

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetIntraPointerWithAccessC(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                                 FLAGCX_IR_OFFSET_TYPE offset, int peer,
                                 flagcxDevPeerAccess_t access) {
  if (access != flagcxDevPeerAccessWriteOnly)
    return nullptr;
  return KlxMemView{static_cast<KlxMemPtr>(opaque)}.intraPointer(offset, peer);
}

// flagcxMakeTeamFromKind, which lives in flagcx_device_scalar_ir_impl.h and is
// not visible in this branch. Reads the address-space-1 comm directly; the
// arithmetic is the one in flagcx_device_core.h's team accessors.
static FLAGCX_DEVICE_INLINE_FUNC flagcxTeam
klxTeamFromKind(KlxCommPtr p, flagcxDevTeamKind_t kind) {
  if (!p || p->_commBase.intraSize <= 0)
    return flagcxTeam{};
  int rank = p->_commBase.rank;
  int nRanks = p->_commBase.nRanks;
  int intraSize = p->_commBase.intraSize;
  switch (kind) {
    case FLAGCX_TEAM_WORLD:
      return flagcxTeam(nRanks, rank, 1);
    case FLAGCX_TEAM_INTER:
      return flagcxTeam(nRanks / intraSize, rank / intraSize, intraSize);
    case FLAGCX_TEAM_INTRA:
      return flagcxTeam(intraSize, p->_commBase.intraRank, 1);
    default:
      return flagcxTeam{};
  }
}

// Adapt the AS1 descriptor without copying it to LM. Both entry points
// use the backend's slot layout, peer resolution and publication protocol.
static FLAGCX_DEVICE_INLINE_FUNC int klxContext(KlxCommPtr p,
                                                flagcxDevContext_t context) {
  if (!p || p->_contextCount <= 0 || !p->_commBase.devStateHandle)
    return -1;
  return context % unsigned(p->_contextCount);
}

static FLAGCX_DEVICE_INLINE_FUNC XshmemSignal
klxSignalState(const void FLAGCX_IR_GLOBAL_PTR *opaque,
               flagcxDevContext_t context, unsigned id) {
  auto p = static_cast<KlxCommPtr>(opaque);
  const int index = klxContext(p, context);
  if (index < 0)
    return {};
  return XshmemSignal::at(&p->_commBase, index, id);
}

static FLAGCX_DEVICE_INLINE_FUNC void
klxSignal(const void FLAGCX_IR_GLOBAL_PTR *opaque, flagcxDevTeamKind_t kind,
          int peer, unsigned id, uint64_t delta, flagcxDevContext_t context,
          flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope) {
  auto slot = klxSignalState(opaque, context, id).ticket;
  if (!slot.base || unsigned(kind) > FLAGCX_TEAM_WORLD ||
      !flagcxAtomic::validScope(scope))
    return flagcxRejectDeviceOperation();
  auto p = static_cast<KlxCommPtr>(opaque);
  const int pe = XshmemTicket::resolve(
      &p->_commBase, klxTeamFromKind(p, kind)._teamBase, peer);
  if (pe < 0 || pe >= slot.ranks)
    return flagcxRejectDeviceOperation();
  auto coop = klxMakeCoopFromKind(coopKind);
  coop.sync();
  if (coop.threadRank() == 0)
    slot.publish(pe, delta);
  coop.sync();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevSignalInc(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                   flagcxDevTeamKind_t teamKind, int peer,
                   flagcxDevSignal_t signal, flagcxDevContext_t contextId,
                   flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope) {
  klxSignal(opaque, teamKind, peer, signal, 1, contextId, coopKind, scope);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevSignalAdd(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                   flagcxDevTeamKind_t teamKind, int peer,
                   flagcxDevSignal_t signal, uint64_t value,
                   flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                   flagcxDevMemoryScope_t scope) {
  klxSignal(opaque, teamKind, peer, signal, value, contextId, coopKind, scope);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevWaitSignal(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                    flagcxDevSignal_t signal, uint64_t least, int bits,
                    flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                    flagcxDevMemoryOrder_t order) {
  klxSignalState(opaque, contextId, signal)
      .ticket.wait(klxMakeCoopFromKind(coopKind), least, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevWaitSignalMeetShadow(
    const void FLAGCX_IR_GLOBAL_PTR *opaque, flagcxDevContext_t contextId,
    flagcxDevSignal_t slot, int bits, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order) {
  klxSignalState(opaque, contextId, slot)
      .meet(klxMakeCoopFromKind(coopKind), bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevWaitCounter(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                     flagcxDevCounter_t counter, uint64_t least, int bits,
                     flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                     flagcxDevMemoryOrder_t order) {
  auto p = static_cast<KlxCommPtr>(opaque);
  const int index = klxContext(p, contextId);
  if (index < 0)
    return flagcxRejectDeviceOperation();
  XshmemTicket::at(&p->_commBase, index, counter, true)
      .wait(klxMakeCoopFromKind(coopKind), least, bits, order);
}

// One bind per kernel, per the vendor contract. XTDK's __local__ is only an
// alignment attribute, so the LM scratch must be an alloca in the kernel's own
// frame and the caller passes it in; only the shared halves can be statics.
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevInit(const void FLAGCX_IR_GLOBAL_PTR *opaque, char *localBuf) {
  static __shared__ __simd__ xshmemi_device_host_state_t klxXshmemState;
  static __shared__ __simd__ char klxXshmemFcWindow[XSHMEMI_FC_BUFFER_LEN];

  static_assert(XSHMEMI_LOCAL_BUF_LEN == 4096,
                "device_init lowering allocates XSHMEMI_LOCAL_BUF_LEN bytes");
  KlxCommPtr comm = static_cast<KlxCommPtr>(opaque);
  xshmem_build_xshmemi_device_state(comm->_commBase.devStateHandle, localBuf,
                                    &klxXshmemState, klxXshmemFcWindow);
  XSHMEM_DEVICE_SET_FLOW_CONTROL_THRESHOLD(cluster_num());
}

#endif // FLAGCX_KUNLUNXIN_IR_VIEWS_H_
