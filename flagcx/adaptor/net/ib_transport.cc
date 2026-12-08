/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "ib_transport.h"

#include "ibvwrap.h"
#include "onesided_types.h"

flagcxResult_t flagcxIbValidateDataLaneGeometry(int localNqps, int localSplit,
                                                int remoteNqps,
                                                int remoteSplit) {
  if (localNqps <= 0 || remoteNqps <= 0 ||
      (localSplit != 0 && localSplit != 1) ||
      (remoteSplit != 0 && remoteSplit != 1))
    return flagcxInvalidArgument;
  return localNqps == remoteNqps && localSplit == remoteSplit
             ? flagcxSuccess
             : flagcxInvalidUsage;
}

void flagcxIbGetDataLanePolicy(struct flagcxIbDataLanePolicy *policy) {
  if (policy == NULL)
    return;
  policy->mode = FLAGCX_NET_LANE_UNORDERED;
  policy->orderingKey = 0;
  policy->laneMask = NULL;
  struct flagcxNetSubmitContext context = {};
  if (flagcxNetGetSubmitContext(&context) == flagcxSuccess &&
      (context.flags & FLAGCX_NET_SUBMIT_INDEPENDENT) != 0) {
    policy->mode = FLAGCX_NET_LANE_ORDERED;
    policy->orderingKey = context.orderingKey;
    policy->laneMask = context.laneMask;
  }
}

flagcxResult_t
flagcxIbSelectDataLane(struct flagcxIbNetCommBase *base,
                       const struct flagcxIbDataLanePolicy *policy,
                       uint32_t stripeIndex, struct flagcxIbLane *lane) {
  if (policy == NULL)
    return flagcxInvalidArgument;
  const uint64_t key = policy->mode == FLAGCX_NET_LANE_ORDERED
                           ? policy->orderingKey + stripeIndex
                           : policy->orderingKey;
  return flagcxIbSelectLane(base, policy->mode, key, lane);
}

flagcxResult_t
flagcxIbPreviewDataLane(struct flagcxIbNetCommBase *base,
                        const struct flagcxIbDataLanePolicy *policy,
                        uint32_t stripeIndex, struct flagcxIbLane *lane) {
  if (base == NULL || policy == NULL)
    return flagcxInvalidArgument;
  // Ordered selection is side-effect free. For legacy RR, preview the cursor
  // plus stripe index without consuming it; the post loop performs commits.
  const uint64_t key = policy->mode == FLAGCX_NET_LANE_ORDERED
                           ? policy->orderingKey + stripeIndex
                           : (uint64_t)(uint32_t)base->qpIndex + stripeIndex;
  return flagcxIbSelectLane(base, FLAGCX_NET_LANE_ORDERED, key, lane);
}

flagcxResult_t
flagcxIbCommitDataLane(struct flagcxIbNetCommBase *base,
                       const struct flagcxIbDataLanePolicy *policy,
                       const struct flagcxIbLane *lane) {
  if (policy == NULL)
    return flagcxInvalidArgument;
  flagcxResult_t result = flagcxIbCommitLane(base, policy->mode, lane);
  if (result == flagcxSuccess &&
      __atomic_load_n(&flagcxDebugLevel, __ATOMIC_RELAXED) >= FLAGCX_LOG_INFO &&
      (flagcxDebugMask & FLAGCX_NET) != 0 && lane != nullptr &&
      lane->ibQp != nullptr &&
      !__atomic_exchange_n(&lane->ibQp->dataUsed, true, __ATOMIC_RELAXED))
    INFO(FLAGCX_NET,
         "IBRC_QP_DATA netComm=%p direction=%s index=%u count=%d "
         "local_qpn=%u remote_qpn=%u ordering_key=%llu",
         static_cast<void *>(base), base->isSend ? "send" : "recv",
         lane->base.index, base->nqps, lane->ibQp->qp->qp_num,
         lane->ibQp->remoteQpn, (unsigned long long)policy->orderingKey);
  if (result == flagcxSuccess && lane != NULL && lane->base.index < 64 &&
      policy->laneMask != NULL)
    __atomic_fetch_or(policy->laneMask, 1ULL << lane->base.index,
                      __ATOMIC_RELAXED);
  return result;
}

flagcxResult_t flagcxIbSelectLane(struct flagcxIbNetCommBase *base,
                                  enum flagcxNetLaneMode mode,
                                  uint64_t orderingKey,
                                  struct flagcxIbLane *lane) {
  if (base == NULL || lane == NULL || base->ready == 0 || base->nqps <= 0)
    return flagcxInvalidArgument;

  struct flagcxNetLaneSet lanes = {
      (uint32_t)base->nqps,
      (uint32_t)base->qpIndex,
  };
  uint32_t laneIndex = 0;
  FLAGCXCHECK(flagcxNetSelectLane(&lanes, mode, orderingKey, &laneIndex));
  if (laneIndex >= (uint32_t)base->nqps)
    return flagcxInternalError;

  struct flagcxIbQp *qp = &base->qps[laneIndex];
  lane->base.index = laneIndex;
  lane->base.localDevIndex = qp->devIndex;
  lane->base.remoteDevIndex = qp->remDevIdx;
  lane->ibQp = qp;
  return qp->qp == NULL ? flagcxInvalidArgument : flagcxSuccess;
}

flagcxResult_t flagcxIbCommitLane(struct flagcxIbNetCommBase *base,
                                  enum flagcxNetLaneMode mode,
                                  const struct flagcxIbLane *lane) {
  if (base == NULL || lane == NULL || base->nqps <= 0)
    return flagcxInvalidArgument;
  struct flagcxNetLaneSet lanes = {
      (uint32_t)base->nqps,
      (uint32_t)base->qpIndex,
  };
  FLAGCXCHECK(flagcxNetCommitLane(&lanes, mode, lane->base.index));
  base->qpIndex = (int)lanes.unorderedCursor;
  return flagcxSuccess;
}

static flagcxResult_t flagcxIbAcceptedPrefix(struct ibv_send_wr *head,
                                             struct ibv_send_wr *badWr,
                                             int count, int *accepted) {
  if (head == NULL || accepted == NULL || count <= 0)
    return flagcxInvalidArgument;
  if (badWr == NULL) {
    *accepted = 0;
    return flagcxSuccess;
  }

  int prefix = 0;
  for (struct ibv_send_wr *wr = head; wr != NULL && prefix < count;
       wr = wr->next, ++prefix) {
    if (wr == badWr) {
      *accepted = prefix;
      return flagcxSuccess;
    }
  }
  return flagcxInvalidArgument;
}

flagcxResult_t flagcxIbPostSendList(const struct flagcxIbLane *lane,
                                    struct ibv_send_wr *head, int count,
                                    bool retryable,
                                    struct flagcxNetPostResult *post) {
  if (lane == NULL || lane->ibQp == NULL || lane->ibQp->qp == NULL ||
      head == NULL || count <= 0 || post == NULL)
    return flagcxInvalidArgument;

  struct ibv_send_wr *badWr = NULL;
  flagcxResult_t result =
      retryable ? flagcxWrapIbvPostSendRetryable(lane->ibQp->qp, head, &badWr)
                : flagcxWrapIbvPostSend(lane->ibQp->qp, head, &badWr);
  int accepted = count;
  if (result != flagcxSuccess) {
    flagcxResult_t prefixResult =
        flagcxIbAcceptedPrefix(head, badWr, count, &accepted);
    if (prefixResult != flagcxSuccess) {
      // The post call itself has already happened. Report malformed provider
      // bookkeeping as a terminal post result so compatibility callers can
      // release requests just like any other failed submission.
      return flagcxNetPostResultInit(post, count, 0, flagcxInternalError);
    }
  }
  return flagcxNetPostResultInit(post, count, accepted, result);
}

flagcxResult_t flagcxIbResolveOneSideRange(
    const struct flagcxOneSideHandleInfo *info, int rank, uint64_t offset,
    size_t size, const struct flagcxIbLane *lane, bool local,
    struct flagcxNetResolvedRange *range, uint32_t *key) {
  if (lane == NULL || range == NULL || key == NULL || size > UINT32_MAX)
    return flagcxInvalidArgument;
  FLAGCXCHECK(flagcxNetResolveOneSideRange(info, rank, offset, size, range));

  const int keyIndex =
      local ? lane->base.localDevIndex : lane->base.remoteDevIndex;
  if (keyIndex < 0 || range->mrInfo == NULL ||
      range->mrInfo->nKeys > FLAGCX_NET_MAX_MR_KEYS ||
      (uint32_t)keyIndex >= range->mrInfo->nKeys)
    return flagcxInvalidArgument;
  *key =
      local ? range->mrInfo->lkeys[keyIndex] : range->mrInfo->rkeys[keyIndex];
  return flagcxSuccess;
}
