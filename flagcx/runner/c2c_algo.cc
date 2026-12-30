#include "c2c_algo.h"
#include "c2c_ir.h"
#include "coll_proxy_transport.h"
#include "proxy.h"
#include "runner.h"
#include "runner_result.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sched.h>
#include <stdlib.h>

static flagcxResult_t pollC2cNativeSubmission(struct flagcxC2cResources *owner,
                                              flagcxComm_t comm) {
  if (!owner->nativePending)
    return flagcxSuccess;
  struct flagcxCCLAdaptor *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
  if (adaptor->commGetAsyncError == NULL)
    return flagcxNotSupported;
  flagcxInnerComm_t handles[2] = {comm->homoComm, comm->homoInterComm};
  bool pending = false, queried = false;
  for (int i = 0; i < 2; ++i) {
    if (handles[i] == NULL || (i == 1 && handles[i] == handles[0]))
      continue;
    queried = true;
    flagcxResult_t async = flagcxInProgress;
    flagcxResult_t result = adaptor->commGetAsyncError(handles[i], &async);
    FLAGCXCHECK(result);
    if (result == flagcxInProgress)
      return result;
    FLAGCXCHECK(async);
    if (async == flagcxInProgress)
      pending = true;
  }
  if (!queried)
    return flagcxNotSupported;
  if (pending)
    return flagcxInProgress;
  owner->nativePending = false;
  return flagcxSuccess;
}

static flagcxResult_t finishC2cNativeGroup(struct flagcxC2cResources *owner,
                                           flagcxComm_t comm) {
  flagcxResult_t result = cclAdaptors[flagcxCCLAdaptorDevice]->groupEnd();
  owner->nativePending = result == flagcxInProgress;
  FLAGCXCHECK(result);
  // A stream drain is meaningful only after the SDK has enqueued the group.
  // Leave pending ownership intact if querying submission completion fails.
  while (owner->nativePending) {
    result = pollC2cNativeSubmission(owner, comm);
    FLAGCXCHECK(result);
    if (result == flagcxInProgress)
      sched_yield();
  }
  return flagcxSuccess;
}

// Private scratch must outlive its users even when native submission succeeds:
// deviceFree is not stream ordered on every backend. Failed cleanup retains
// this concrete owner without completion events or work tracker records.
static flagcxResult_t releaseC2cResources(struct flagcxC2cResources *owner,
                                          flagcxComm_t comm) {
  {
    flagcxResult_t result = pollC2cNativeSubmission(owner, comm);
    FLAGCXCHECK(result);
    if (result == flagcxInProgress)
      return result;
  }
  if (owner->needDrain && !owner->userDrained) {
    {
      flagcxResult_t cleanupStatus =
          (deviceAdaptor->streamSynchronize(owner->userStream));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    owner->userDrained = true;
    owner->userStream = NULL;
  }
  if (owner->needDrain && !owner->privateDrained &&
      owner->privateStream != NULL) {
    {
      flagcxResult_t cleanupStatus =
          (deviceAdaptor->streamSynchronize(owner->privateStream));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    owner->privateDrained = true;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxProxyScratchReady(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (owner->scratch != NULL) {
    // The caller may have destroyed its completed stream before this retry.
    // Keep any stream-ordered free on the private stream owned by this record.
    {
      flagcxResult_t cleanupStatus = (deviceAdaptor->deviceFree(
          owner->scratch, flagcxMemDevice, owner->privateStream));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    owner->scratch = NULL;
  }
  if (owner->privateStream != NULL) {
    {
      flagcxResult_t cleanupStatus =
          (deviceAdaptor->streamDestroy(owner->privateStream));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    owner->privateStream = NULL;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cDrainPendingResources(flagcxComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  while (comm->pendingC2cResources != NULL) {
    struct flagcxC2cResources *owner = comm->pendingC2cResources;
    {
      flagcxResult_t cleanupStatus = (releaseC2cResources(owner, comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->pendingC2cResources = owner->next;
    free(owner);
  }
  return flagcxSuccess;
}

// GCD using Euclidean algorithm
inline int gcd(int a, int b) {
  while (b != 0) {
    int tmp = b;
    b = a % b;
    a = tmp;
  }
  return a;
}

// LCM using GCD
inline int lcm(int a, int b) { return std::abs(a * b) / gcd(a, b); }

// LCM of clusterInterRankList
inline int getLcmOfInterRankList(
    const std::vector<std::vector<int>> &clusterInterRankList) {
  int result = 1;
  for (size_t i = 0; i < clusterInterRankList.size(); ++i) {
    result = lcm(result, clusterInterRankList[i].size());
  }
  return result;
}

flagcxInterRankBufferInfoManager::flagcxInterRankBufferInfoManager(
    size_t totalCount)
    : totalCount_(totalCount) {}

flagcxInterRankBufferInfoManager::~flagcxInterRankBufferInfoManager() {}

bool flagcxInterRankBufferInfoManager::checkIfPossibleToPush(int clusterId,
                                                             int rank,
                                                             size_t offset,
                                                             size_t count) {
  auto clusterSearch = bufferInfos_.find(clusterId);
  if (clusterSearch != bufferInfos_.end()) {
    auto rankSearch = clusterSearch->second.find(rank);
    if (rankSearch != clusterSearch->second.end()) {
      auto infoList = rankSearch->second;
      for (auto info : infoList) {
        if ((offset < info.offset_ && offset + count > info.offset_) ||
            offset == info.offset_ ||
            (offset > info.offset_ && offset < info.offset_ + info.count_)) {
          return false;
        }
      }
    }
  }
  return true;
}

bool flagcxInterRankBufferInfoManager::checkIfPossibleToSplitAndPush(
    int clusterId, int rank, size_t offset, size_t count, size_t *splitCount,
    int *pushMode) {
  size_t maxSplitCount = 0;
  int finalPushMode = 0; // 0: prePush, 1: postPush
  auto clusterSearch = bufferInfos_.find(clusterId);
  if (clusterSearch != bufferInfos_.end()) {
    auto rankSearch = clusterSearch->second.find(rank);
    if (rankSearch != clusterSearch->second.end()) {
      auto infoList = rankSearch->second;
      for (auto info : infoList) {
        if (offset < info.offset_ && offset + count > info.offset_) {
          if (checkIfPossibleToPush(clusterId, rank, offset,
                                    info.offset_ - offset)) {
            maxSplitCount = std::max(info.offset_ - offset, maxSplitCount);
            finalPushMode = 0;
          }
        }
        if (offset >= info.offset_ && offset < info.offset_ + info.count_ &&
            offset + count > info.offset_ + info.count_) {
          if (checkIfPossibleToPush(clusterId, rank, info.offset_ + info.count_,
                                    offset + count - info.offset_ -
                                        info.count_)) {
            maxSplitCount = std::max(
                offset + count - info.offset_ - info.count_, maxSplitCount);
            finalPushMode = 1;
          }
        }
      }
      if (maxSplitCount > 0) {
        *splitCount = maxSplitCount;
        *pushMode = finalPushMode;
        return true;
      }
    }
  }
  return false;
}

bool flagcxInterRankBufferInfoManager::checkIsFull(int clusterId, int rank) {
  int rankCount = 0;
  auto clusterSearch = bufferInfos_.find(clusterId);
  if (clusterSearch != bufferInfos_.end()) {
    auto rankSearch = clusterSearch->second.find(rank);
    if (rankSearch != clusterSearch->second.end()) {
      auto infoList = rankSearch->second;
      for (auto info : infoList) {
        rankCount += info.count_;
      }
    }
  }
  if (rankCount == totalCount_) {
    return true;
  }
  return false;
}

bool flagcxInterRankBufferInfoManager::checkIsScheduled(int clusterId,
                                                        int rank) {
  auto clusterSearch = bufferInfos_.find(clusterId);
  if (clusterSearch != bufferInfos_.end()) {
    auto rankSearch = clusterSearch->second.find(rank);
    if (rankSearch != clusterSearch->second.end()) {
      auto infoList = rankSearch->second;
      for (auto info : infoList) {
        if (!info.isScheduled_) {
          return false;
        }
      }
    }
  }
  return true;
}

std::list<flagcxBufferInfo> &
flagcxInterRankBufferInfoManager::getBufferInfoList(int clusterId, int rank) {
  auto clusterSearch = bufferInfos_.find(clusterId);
  if (clusterSearch != bufferInfos_.end()) {
    auto rankSearch = clusterSearch->second.find(rank);
    if (rankSearch != clusterSearch->second.end()) {
      return rankSearch->second;
    } else {
      clusterSearch->second[rank] = {};
      return clusterSearch->second[rank];
    }
  } else {
    bufferInfos_[clusterId][rank] = {};
    return bufferInfos_[clusterId][rank];
  }
}

void flagcxInterRankBufferInfoManager::pushBackBufferInfo(
    int clusterId, int rank, size_t offset, size_t count, int clusterIdToSend,
    int isRecv, int isScheduled, int peerRank, int loopId) {
  bufferInfos_[clusterId][rank].emplace_back(
      offset, count, clusterIdToSend, isRecv, isScheduled, peerRank, loopId);
}

void flagcxInterRankBufferInfoManager::popFrontBufferInfo(int clusterId,
                                                          int rank) {
  bufferInfos_[clusterId][rank].pop_front();
}

void flagcxInterRankBufferInfoManager::resetBufferInfo() {
  for (auto clusterIt = bufferInfos_.begin(); clusterIt != bufferInfos_.end();
       ++clusterIt) {
    for (auto rankIt = clusterIt->second.begin();
         rankIt != clusterIt->second.end(); ++rankIt) {
      rankIt->second.clear();
    }
  }
}

void flagcxInterRankBufferInfoManager::printBufferInfo(int step) {
  for (auto clusterIt = bufferInfos_.begin(); clusterIt != bufferInfos_.end();
       ++clusterIt) {
    for (auto rankIt = clusterIt->second.begin();
         rankIt != clusterIt->second.end(); ++rankIt) {
      for (auto bufferIt = rankIt->second.begin();
           bufferIt != rankIt->second.end(); ++bufferIt) {
        if (step == 0) {
          TRACE_CALL(
              "Initial InterRankBufferInfo: cluster_id = %d, rank = %d, "
              "offset = %lu, count = %lu, clusterIdToSend = %d, "
              "isRecv = %d, isScheduled = %d, peerRank = %d, loopId = %d",
              clusterIt->first, rankIt->first, bufferIt->offset_,
              bufferIt->count_, bufferIt->clusterIdToSend_, bufferIt->isRecv_,
              bufferIt->isScheduled_, bufferIt->peerRank_, bufferIt->loopId_);
        } else if (step == 1) {
          TRACE_CALL(
              "Internal InterRankBufferInfo: cluster_id = %d, rank = %d, "
              "offset = %lu, count = %lu, clusterIdToSend = %d, "
              "isRecv = %d, isScheduled = %d, peerRank = %d, loopId = %d",
              clusterIt->first, rankIt->first, bufferIt->offset_,
              bufferIt->count_, bufferIt->clusterIdToSend_, bufferIt->isRecv_,
              bufferIt->isScheduled_, bufferIt->peerRank_, bufferIt->loopId_);
        } else if (step == 2) {
          TRACE_CALL(
              "Final InterRankBufferInfo: cluster_id = %d, rank = %d, "
              "offset = %lu, count = %lu, clusterIdToSend = %d, "
              "isRecv = %d, isScheduled = %d, peerRank = %d, loopId = %d",
              clusterIt->first, rankIt->first, bufferIt->offset_,
              bufferIt->count_, bufferIt->clusterIdToSend_, bufferIt->isRecv_,
              bufferIt->isScheduled_, bufferIt->peerRank_, bufferIt->loopId_);
        }
      }
    }
  }
}

flagcxC2cP2pOp::flagcxC2cP2pOp(int rank, int peerRank, size_t offset,
                               size_t count, int isRecv)
    : rank_(rank), peerRank_(peerRank), offset_(offset), count_(count),
      isRecv_(isRecv) {}
flagcxC2cP2pOp::~flagcxC2cP2pOp() {}

flagcxResult_t flagcxC2cP2pOp::run(void *buff, flagcxDataType_t datatype,
                                   flagcxComm_t comm, flagcxStream_t stream) {
  TRACE_CALL("flagcxC2cP2pOp run: rank = %d, peerRank = %d, offset = %lu, "
             "count = %lu, "
             "isRecv = %d, datatype = %d",
             comm->rank, peerRank_, offset_, count_, isRecv_, datatype);
  void *ptr =
      static_cast<char *>(buff) + offset_ * getFlagcxDataTypeSize(datatype);
  if (isRecv_) {
    return flagcxHeteroRecvOnChannel(
        static_cast<void *>(ptr), count_, datatype, peerRank_, comm->heteroComm,
        stream, flagcxCollProxyChannelForEdge(peerRank_, comm->rank, 0));
  } else {
    return flagcxHeteroSendOnChannel(
        static_cast<void *>(ptr), count_, datatype, peerRank_, comm->heteroComm,
        stream, flagcxCollProxyChannelForEdge(comm->rank, peerRank_, 0));
  }
}

flagcxC2cHomoFunc::flagcxC2cHomoFunc(int rootRank, int sendType, int recvType,
                                     size_t sendOffset, size_t recvOffset,
                                     size_t count, int homoType,
                                     flagcxCommOp_t commOp)
    : rootRank_(rootRank), sendType_(sendType), recvType_(recvType),
      sendOffset_(sendOffset), recvOffset_(recvOffset), count_(count),
      homoType_(homoType), commOp_(commOp), interRankBufferInfoManager_(0) {}

flagcxC2cHomoFunc::flagcxC2cHomoFunc(
    int rootRank, int sendType, int recvType, size_t sendOffset,
    size_t recvOffset, size_t count, int homoType, flagcxCommOp_t commOp,
    flagcxInterRankBufferInfoManager interRankBufferInfoManager)
    : rootRank_(rootRank), sendType_(sendType), recvType_(recvType),
      sendOffset_(sendOffset), recvOffset_(recvOffset), count_(count),
      homoType_(homoType), commOp_(commOp),
      interRankBufferInfoManager_(interRankBufferInfoManager) {}

flagcxC2cHomoFunc::flagcxC2cHomoFunc(FILE *file, size_t chunksize) {
  char line[LINE_LEN];

  while (fgets(line, sizeof(line), file)) {
    if (strstr(line, "</HomoFunc>"))
      break;
    if (strstr(line, "<rootRank>"))
      rootRank_ = readIntTag(line, "rootRank");
    if (strstr(line, "<sendType>"))
      sendType_ = readIntTag(line, "sendType");
    if (strstr(line, "<recvType>"))
      recvType_ = readIntTag(line, "recvType");
    if (strstr(line, "<sendOffset>"))
      sendOffset_ = readSizeTag(line, "sendOffset") * chunksize;
    if (strstr(line, "<recvOffset>"))
      recvOffset_ = readSizeTag(line, "recvOffset") * chunksize;
    if (strstr(line, "<count>"))
      count_ = readSizeTag(line, "count") * chunksize;
    if (strstr(line, "<homoType>"))
      homoType_ = readIntTag(line, "homoType");
    if (strstr(line, "<commOp>"))
      commOp_ = static_cast<flagcxCommOp_t>(readIntTag(line, "commOp"));
  }
}

flagcxC2cHomoFunc::~flagcxC2cHomoFunc() {}

flagcxResult_t flagcxC2cHomoFunc::run(const void *sendbuff, void *recvbuff,
                                      void *scratchbuff,
                                      flagcxDataType_t datatype,
                                      flagcxRedOp_t redOp, int root,
                                      flagcxComm_t comm, flagcxStream_t stream,
                                      size_t *sendCounts, size_t *sDispls,
                                      size_t *recvCounts, size_t *rDispls) {
  if (homoType_ == 1 && comm->homoInterMyRank == -1) {
    return flagcxSuccess;
  }

  void *actualSendbuff = sendType_ == 0
                             ? const_cast<void *>(sendbuff)
                             : (sendType_ == 1 ? recvbuff : scratchbuff);
  void *actualRecvbuff = recvType_ == 1 ? recvbuff : scratchbuff;
  const size_t elemSize = getFlagcxDataTypeSize(datatype);
  auto offsetPtr = [elemSize](void *base, size_t elemOffset) -> void * {
    if (base == nullptr) {
      return nullptr;
    }
    return static_cast<void *>(static_cast<char *>(base) +
                               elemOffset * elemSize);
  };

  TRACE_CALL("flagcxC2cHomoFunc run: rank = %d, rootRank = %d, sendType = %d, "
             "recvType = %d, sendOffset = %lu, "
             "recvOffset = %lu, count = %lu, "
             "homoType = %d, commOp = %d, datatype = %d, redOp = %d, root = %d",
             comm->rank, rootRank_, sendType_, recvType_, sendOffset_,
             recvOffset_, count_, homoType_, commOp_, datatype, redOp, root);

  switch (commOp_) {
    case flagcxCommOpReduce:
      return cclAdaptors[flagcxCCLAdaptorDevice]->reduce(
          const_cast<const void *>(offsetPtr(actualSendbuff, sendOffset_)),
          offsetPtr(actualRecvbuff, recvOffset_), count_, datatype, redOp,
          (rootRank_ == -1) ? root : rootRank_,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpAllReduce:
      return cclAdaptors[flagcxCCLAdaptorDevice]->allReduce(
          const_cast<const void *>(static_cast<void *>(
              static_cast<char *>(actualSendbuff) +
              sendOffset_ * getFlagcxDataTypeSize(datatype))),
          static_cast<void *>(static_cast<char *>(actualRecvbuff) +
                              recvOffset_ * getFlagcxDataTypeSize(datatype)),
          count_, datatype, redOp,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpReduceScatter:
      return cclAdaptors[flagcxCCLAdaptorDevice]->reduceScatter(
          const_cast<const void *>(static_cast<void *>(
              static_cast<char *>(actualSendbuff) +
              sendOffset_ * getFlagcxDataTypeSize(datatype))),
          static_cast<void *>(static_cast<char *>(actualRecvbuff) +
                              recvOffset_ * getFlagcxDataTypeSize(datatype)),
          count_, datatype, redOp,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpAllGather:
      return cclAdaptors[flagcxCCLAdaptorDevice]->allGather(
          const_cast<const void *>(static_cast<void *>(
              static_cast<char *>(actualSendbuff) +
              sendOffset_ * getFlagcxDataTypeSize(datatype))),
          static_cast<void *>(static_cast<char *>(actualRecvbuff) +
                              recvOffset_ * getFlagcxDataTypeSize(datatype)),
          count_, datatype,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpGather:
      return cclAdaptors[flagcxCCLAdaptorDevice]->gather(
          const_cast<const void *>(offsetPtr(actualSendbuff, sendOffset_)),
          offsetPtr(actualRecvbuff, recvOffset_), count_, datatype,
          (rootRank_ == -1) ? root : rootRank_,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpScatter:
      return cclAdaptors[flagcxCCLAdaptorDevice]->scatter(
          const_cast<const void *>(offsetPtr(actualSendbuff, sendOffset_)),
          offsetPtr(actualRecvbuff, recvOffset_), count_, datatype,
          (rootRank_ == -1) ? root : rootRank_,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpSend:
      return flagcxRunnerRunGroup(
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
          [&]() {
            if (homoType_ == 0) {
              // send from root to inter-ranks
              if (comm->homoRank == ((rootRank_ == -1) ? root : rootRank_)) {
                int clusterId = comm->clusterIds[comm->rank];
                for (size_t i = 0;
                     i < comm->clusterInterRankList[clusterId].size(); ++i) {
                  if (comm->homoInterMyRank != int(i)) {
                    flagcxResult_t result =
                        cclAdaptors[flagcxCCLAdaptorDevice]->send(
                            const_cast<const void *>(static_cast<void *>(
                                static_cast<char *>(actualSendbuff) +
                                sendOffset_ * getFlagcxDataTypeSize(datatype))),
                            count_, datatype,
                            comm->globalRank2HomoRank
                                [comm->clusterInterRankList[clusterId][i]],
                            comm->homoComm, stream);
                    if (!flagcxRunnerResultAccepted(result))
                      return result;
                  }
                }
              }
            } else if (homoType_ == 1) {
              // send from inter-rank 1,2,...,n to inter-rank 0
              if (comm->homoInterMyRank > 0) {
                int clusterId = comm->clusterIds[comm->rank];
                auto &buffList = interRankBufferInfoManager_.getBufferInfoList(
                    clusterId, comm->rank);
                for (auto it = buffList.begin(); it != buffList.end(); it++) {
                  if (it->isRecv_) {
                    flagcxResult_t result =
                        cclAdaptors[flagcxCCLAdaptorDevice]->send(
                            const_cast<const void *>(static_cast<void *>(
                                static_cast<char *>(actualSendbuff) +
                                it->offset_ * getFlagcxDataTypeSize(datatype))),
                            it->count_, datatype, 0, comm->homoInterComm,
                            stream);
                    if (!flagcxRunnerResultAccepted(result))
                      return result;
                  }
                }
              }
            } else if (homoType_ == 2) {
              // send from inter-rank 0 to root
              if (comm->homoInterMyRank == 0 &&
                  (comm->homoRank != ((rootRank_ == -1) ? root : rootRank_))) {
                return cclAdaptors[flagcxCCLAdaptorDevice]->send(
                    const_cast<const void *>(static_cast<void *>(
                        static_cast<char *>(actualSendbuff) +
                        sendOffset_ * getFlagcxDataTypeSize(datatype))),
                    count_, datatype, (rootRank_ == -1) ? root : rootRank_,
                    comm->homoComm, stream);
              }
            }
            return flagcxSuccess;
          },
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupEnd(); });
    case flagcxCommOpRecv:
      return flagcxRunnerRunGroup(
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
          [&]() {
            if (homoType_ == 0) {
              // recv at inter-rank from root
              if (comm->homoInterMyRank != -1 &&
                  comm->homoRank != ((rootRank_ == -1) ? root : rootRank_)) {
                return cclAdaptors[flagcxCCLAdaptorDevice]->recv(
                    static_cast<void *>(
                        static_cast<char *>(
                            const_cast<void *>(actualRecvbuff)) +
                        recvOffset_ * getFlagcxDataTypeSize(datatype)),
                    count_, datatype, (rootRank_ == -1) ? root : rootRank_,
                    comm->homoComm, stream);
              }
            } else if (homoType_ == 1) {
              // recv at inter-rank 0 from inter-rank 1,2,...,n
              if (comm->homoInterMyRank == 0) {
                int clusterId = comm->clusterIds[comm->rank];
                for (size_t i = 1;
                     i < comm->clusterInterRankList[clusterId].size(); ++i) {
                  auto &buffList =
                      interRankBufferInfoManager_.getBufferInfoList(
                          clusterId, comm->clusterInterRankList[clusterId][i]);
                  for (auto it = buffList.begin(); it != buffList.end(); it++) {
                    if (it->isRecv_) {
                      flagcxResult_t result =
                          cclAdaptors[flagcxCCLAdaptorDevice]->recv(
                              static_cast<void *>(
                                  static_cast<char *>(
                                      const_cast<void *>(actualRecvbuff)) +
                                  it->offset_ *
                                      getFlagcxDataTypeSize(datatype)),
                              it->count_, datatype, i, comm->homoInterComm,
                              stream);
                      if (!flagcxRunnerResultAccepted(result))
                        return result;
                    }
                  }
                }
              }
            } else if (homoType_ == 2) {
              // recv at root from inter-rank 0
              if (comm->homoInterMyRank != 0 &&
                  comm->homoRank == ((rootRank_ == -1) ? root : rootRank_)) {
                int clusterId = comm->clusterIds[comm->rank];
                return cclAdaptors[flagcxCCLAdaptorDevice]->recv(
                    static_cast<void *>(
                        static_cast<char *>(
                            const_cast<void *>(actualRecvbuff)) +
                        recvOffset_ * getFlagcxDataTypeSize(datatype)),
                    count_, datatype,
                    comm->globalRank2HomoRank
                        [comm->clusterInterRankList[clusterId][0]],
                    comm->homoComm, stream);
              }
            }
            return flagcxSuccess;
          },
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupEnd(); });
    case flagcxCommOpBroadcast:
      return cclAdaptors[flagcxCCLAdaptorDevice]->broadcast(
          const_cast<const void *>(static_cast<void *>(
              static_cast<char *>(actualSendbuff) +
              sendOffset_ * getFlagcxDataTypeSize(datatype))),
          static_cast<void *>(static_cast<char *>(actualRecvbuff) +
                              recvOffset_ * getFlagcxDataTypeSize(datatype)),
          count_, datatype, (rootRank_ == -1) ? root : rootRank_,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpAlltoAll:
      return cclAdaptors[flagcxCCLAdaptorDevice]->alltoAll(
          const_cast<const void *>(static_cast<void *>(
              static_cast<char *>(actualSendbuff) +
              sendOffset_ * getFlagcxDataTypeSize(datatype))),
          static_cast<void *>(static_cast<char *>(actualRecvbuff) +
                              recvOffset_ * getFlagcxDataTypeSize(datatype)),
          count_, datatype,
          homoType_ == 1 ? comm->homoInterComm : comm->homoComm, stream);
    case flagcxCommOpAlltoAllv:
      return flagcxRunnerRunGroup(
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
          [&]() {
            for (size_t i = 0; i < comm->nranks; ++i) {
              if (flagcxCCLAdaptorNeedSendrecv(sendCounts[i]) &&
                  comm->clusterIds[comm->rank] == comm->clusterIds[i]) {
                flagcxResult_t result =
                    cclAdaptors[flagcxCCLAdaptorDevice]->send(
                        const_cast<const void *>(static_cast<void *>(
                            static_cast<char *>(actualSendbuff) +
                            sDispls[i] * getFlagcxDataTypeSize(datatype))),
                        sendCounts[i], datatype, comm->globalRank2HomoRank[i],
                        comm->homoComm, stream);
                if (!flagcxRunnerResultAccepted(result))
                  return result;
              }
              if (flagcxCCLAdaptorNeedSendrecv(recvCounts[i]) &&
                  comm->clusterIds[comm->rank] == comm->clusterIds[i]) {
                flagcxResult_t result =
                    cclAdaptors[flagcxCCLAdaptorDevice]->recv(
                        static_cast<void *>(
                            static_cast<char *>(actualRecvbuff) +
                            rDispls[i] * getFlagcxDataTypeSize(datatype)),
                        recvCounts[i], datatype, comm->globalRank2HomoRank[i],
                        comm->homoComm, stream);
                if (!flagcxRunnerResultAccepted(result))
                  return result;
              }
            }
            return flagcxSuccess;
          },
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupEnd(); });
    default:
      return flagcxSuccess;
  }
}

flagcxC2cHeteroFunc::flagcxC2cHeteroFunc(FILE *file, size_t chunksize) {
  char line[LINE_LEN];

  while (fgets(line, sizeof(line), file)) {
    if (strstr(line, "</HeteroFunc>"))
      break;
    if (strstr(line, "<P2pOp>")) {
      int rank;
      int peerRank;
      size_t offset;
      size_t count;
      int isRecv;
      char line[LINE_LEN];

      while (fgets(line, sizeof(line), file)) {
        if (strstr(line, "</P2pOp>"))
          break;
        if (strstr(line, "<rank>"))
          rank = readIntTag(line, "rank");
        if (strstr(line, "<peerRank>"))
          peerRank = readIntTag(line, "peerRank");
        if (strstr(line, "<offset>"))
          offset = readSizeTag(line, "offset") * chunksize;
        if (strstr(line, "<count>"))
          count = readSizeTag(line, "count") * chunksize;
        if (strstr(line, "<isRecv>"))
          isRecv = readIntTag(line, "isRecv");
      }
      addP2pOp(rank, peerRank, offset, count, isRecv);
    }
  }
}

flagcxC2cHeteroFunc::flagcxC2cHeteroFunc() {}
flagcxC2cHeteroFunc::~flagcxC2cHeteroFunc() {}

void flagcxC2cHeteroFunc::addP2pOp(int rank, int peerRank, size_t offset,
                                   size_t count, int isRecv) {
  p2pOps_.emplace_back(rank, peerRank, offset, count, isRecv);
}

flagcxResult_t flagcxC2cHeteroFunc::run(void *sendbuff, void *recvbuff,
                                        flagcxDataType_t datatype,
                                        flagcxComm_t comm,
                                        flagcxStream_t stream) {
  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        for (auto op : p2pOps_) {
          flagcxResult_t result =
              op.isRecv_ ? op.run(recvbuff, datatype, comm, stream)
                         : op.run(sendbuff, datatype, comm, stream);
          if (!flagcxRunnerResultAccepted(result))
            return result;
        }
        return flagcxSuccess;
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxC2cRefreshFunc::flagcxC2cRefreshFunc()
    : bufftype_(-1), start_(0), offset_(0), count_(0), totalCount_(0),
      redOp_(flagcxSum) {}
flagcxC2cRefreshFunc::flagcxC2cRefreshFunc(size_t offset, size_t count,
                                           size_t totalCount,
                                           flagcxRedOp_t redOp)
    : bufftype_(-1), start_(0), offset_(offset), count_(count),
      totalCount_(totalCount), redOp_(redOp) {}
flagcxC2cRefreshFunc::flagcxC2cRefreshFunc(int bufftype, size_t start,
                                           size_t offset, size_t count,
                                           size_t totalCount,
                                           flagcxRedOp_t redOp)
    : bufftype_(bufftype), start_(start), offset_(offset), count_(count),
      totalCount_(totalCount), redOp_(redOp) {}
flagcxC2cRefreshFunc::~flagcxC2cRefreshFunc() {}

static bool getReductionIdentity(flagcxDataType_t datatype, flagcxRedOp_t redOp,
                                 unsigned char pattern[8], size_t *elemSizeOut,
                                 bool *uniformByteOut,
                                 unsigned char *byteValOut) {
  const size_t elemSize = getFlagcxDataTypeSize(datatype);
  if (elemSize == 0 || elemSize > 8) {
    return false;
  }
  *elemSizeOut = elemSize;
  if (redOp == flagcxSum) {
    std::memset(pattern, 0, elemSize);
    *uniformByteOut = true;
    *byteValOut = 0;
    return true;
  }
  if (redOp != flagcxMin && redOp != flagcxMax) {
    return false;
  }
  const bool isMin = (redOp == flagcxMin);
  switch (datatype) {
    case flagcxInt8: {
      int8_t v = isMin ? std::numeric_limits<int8_t>::max()
                       : std::numeric_limits<int8_t>::min();
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxUint8: {
      uint8_t v = isMin ? std::numeric_limits<uint8_t>::max() : uint8_t{0};
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxInt32: {
      int32_t v = isMin ? std::numeric_limits<int32_t>::max()
                        : std::numeric_limits<int32_t>::min();
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxUint32: {
      uint32_t v = isMin ? std::numeric_limits<uint32_t>::max() : uint32_t{0};
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxInt64: {
      int64_t v = isMin ? std::numeric_limits<int64_t>::max()
                        : std::numeric_limits<int64_t>::min();
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxUint64: {
      uint64_t v = isMin ? std::numeric_limits<uint64_t>::max() : uint64_t{0};
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxFloat16: {
      // IEEE-754 binary16: +inf (0x7C00) for Min identity, -inf (0xFC00) for
      // Max.
      uint16_t v = isMin ? uint16_t{0x7C00} : uint16_t{0xFC00};
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxFloat32: {
      float v = isMin ? std::numeric_limits<float>::infinity()
                      : -std::numeric_limits<float>::infinity();
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxFloat64: {
      double v = isMin ? std::numeric_limits<double>::infinity()
                       : -std::numeric_limits<double>::infinity();
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    case flagcxBfloat16: {
      // IEEE-754 bfloat16: +inf (0x7F80) for Min identity, -inf (0xFF80) for
      // Max.
      uint16_t v = isMin ? uint16_t{0x7F80} : uint16_t{0xFF80};
      std::memcpy(pattern, &v, sizeof(v));
      break;
    }
    default:
      return false;
  }
  bool uniform = true;
  for (size_t i = 1; i < elemSize; ++i) {
    if (pattern[i] != pattern[0]) {
      uniform = false;
      break;
    }
  }
  *uniformByteOut = uniform;
  *byteValOut = pattern[0];
  return true;
}

static const unsigned char *getReductionIdentityTile(flagcxDataType_t datatype,
                                                     flagcxRedOp_t redOp,
                                                     size_t *tileBytesOut) {
  constexpr size_t kTileBytes = 4096;
  struct IdentityTileTable {
    alignas(64) unsigned char tiles[flagcxNumTypes][2][kTileBytes];
    IdentityTileTable() {
      std::memset(tiles, 0, sizeof(tiles));
      for (int dt = 0; dt < flagcxNumTypes; ++dt) {
        for (int opIdx = 0; opIdx < 2; ++opIdx) {
          flagcxRedOp_t op = (opIdx == 0) ? flagcxMax : flagcxMin;
          unsigned char pat[8] = {};
          size_t sz = 0;
          bool uniform = false;
          unsigned char byteVal = 0;
          if (getReductionIdentity(static_cast<flagcxDataType_t>(dt), op, pat,
                                   &sz, &uniform, &byteVal) &&
              sz > 0) {
            for (size_t off = 0; off < kTileBytes; off += sz) {
              std::memcpy(&tiles[dt][opIdx][off], pat, sz);
            }
          }
        }
      }
    }
  };
  static const IdentityTileTable table;
  const int opIdx = (redOp == flagcxMax) ? 0 : 1;
  *tileBytesOut = kTileBytes;
  return table.tiles[static_cast<int>(datatype)][opIdx];
}

static flagcxResult_t fillReductionIdentityRange(void *dst, size_t elemCount,
                                                 flagcxDataType_t datatype,
                                                 flagcxRedOp_t redOp,
                                                 flagcxStream_t stream) {
  if (elemCount == 0) {
    return flagcxSuccess;
  }
  unsigned char pat[8] = {};
  size_t elemSize = 0;
  bool uniform = false;
  unsigned char byteVal = 0;
  if (!getReductionIdentity(datatype, redOp, pat, &elemSize, &uniform,
                            &byteVal)) {
    return flagcxNotSupported;
  }
  if (elemCount > std::numeric_limits<size_t>::max() / elemSize) {
    return flagcxInvalidArgument;
  }
  const size_t totalBytes = elemCount * elemSize;
  if (uniform) {
    return deviceAdaptor->deviceMemset(dst, static_cast<int>(byteVal),
                                       totalBytes, flagcxMemDevice, stream);
  }
  size_t tileBytes = 0;
  const unsigned char *tile =
      getReductionIdentityTile(datatype, redOp, &tileBytes);
  const size_t initBytes = std::min(totalBytes, tileBytes);
  FLAGCXCHECK(deviceAdaptor->deviceMemcpy(
      dst, const_cast<unsigned char *>(tile), initBytes,
      flagcxMemcpyHostToDevice, stream, nullptr));
  size_t filled = initBytes;
  while (filled < totalBytes) {
    const size_t copyBytes = std::min(filled, totalBytes - filled);
    FLAGCXCHECK(deviceAdaptor->deviceMemcpy(
        static_cast<char *>(dst) + filled, dst, copyBytes,
        flagcxMemcpyDeviceToDevice, stream, nullptr));
    filled += copyBytes;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cRefreshFunc::run(void *recvbuff, void *scratchbuff,
                                         flagcxDataType_t datatype,
                                         flagcxStream_t stream) {
  TRACE_CALL(
      "flagcxC2cRefreshFunc run: offset = %lu, count = %lu, totalCount = %lu, "
      "datatype = %d, redOp = %d",
      offset_, count_, totalCount_, datatype, redOp_);
  if (redOp_ == flagcxRedNoOp) {
    return flagcxSuccess;
  }
  if (offset_ > totalCount_ || count_ > totalCount_ - offset_) {
    WARN("flagcxC2cRefreshFunc out-of-range: offset=%lu count=%lu "
         "totalCount=%lu",
         offset_, count_, totalCount_);
    return flagcxInvalidArgument;
  }
  const size_t prefixCount = offset_;
  const size_t suffixStart = offset_ + count_;
  const size_t suffixCount = totalCount_ - suffixStart;
  if (prefixCount == 0 && suffixCount == 0) {
    return flagcxSuccess;
  }
  void *base = (bufftype_ == 1) ? recvbuff : scratchbuff;
  if (base == nullptr) {
    WARN("flagcxC2cRefreshFunc null buffer for bufftype=%d", bufftype_);
    return flagcxInvalidArgument;
  }
  const size_t elemSize = getFlagcxDataTypeSize(datatype);
  if (elemSize == 0) {
    return flagcxNotSupported;
  }
  if (start_ > std::numeric_limits<size_t>::max() / elemSize ||
      suffixStart > std::numeric_limits<size_t>::max() / elemSize) {
    return flagcxInvalidArgument;
  }
  char *refreshbuff = static_cast<char *>(base) + start_ * elemSize;
  if (prefixCount > 0) {
    FLAGCXCHECK(fillReductionIdentityRange(refreshbuff, prefixCount, datatype,
                                           redOp_, stream));
  }
  if (suffixCount > 0) {
    FLAGCXCHECK(fillReductionIdentityRange(refreshbuff + suffixStart * elemSize,
                                           suffixCount, datatype, redOp_,
                                           stream));
  }
  return flagcxSuccess;
}

flagcxC2cPlanner::flagcxC2cPlanner(size_t sendCount, size_t recvCount,
                                   int rootRank, flagcxComm_t comm,
                                   flagcxCommOp_t commOp, flagcxRedOp_t redOp)
    : sendCount_(sendCount), recvCount_(recvCount), rootRank_(rootRank),
      comm_(comm), commOp_(commOp), redOp_(redOp), sendCounts_(nullptr),
      sDispls_(nullptr), recvCounts_(nullptr), rDispls_(nullptr),
      clusterInterRankList_(comm->clusterInterRankList),
      clusterId_(comm->clusterIds[comm->rank]), rank_(comm->rank),
      homoMyRank_(comm->homoRank), homoRootRank_(comm->homoRootRank),
      homoRanks_(comm->homoRanks), homoInterMyRank_(comm->homoInterMyRank),
      homoInterRootRank_(comm->homoInterRootRank),
      homoInterRanks_(comm->homoInterRanks) {
  // set totalCount_
  totalCount_ = (sendCount_ >= recvCount_) ? sendCount_ : recvCount_;
  nchunks_ = totalCount_;

  // set rootClusterId_ and isRootCluster_
  rootClusterId_ = (rootRank_ >= 0 && rootRank_ < comm_->nranks)
                       ? comm_->clusterIds[rootRank_]
                       : -1;
  isRootCluster_ =
      (rootClusterId_ >= 0 && rootClusterId_ == clusterId_) ? 1 : 0;

  // calculate clusterOffset_ and clusterCount_
  clusterOffset_ = 0;
  for (int i = 0; i < clusterId_; ++i) {
    clusterOffset_ += comm_->clusterSizes[i];
  }
  clusterCount_ = comm_->clusterSizes[clusterId_];

  // if inter ranks in all clusters equal to 1 （single-nic）
  if (commOp_ == flagcxCommOpAllReduce ||
      commOp_ == flagcxCommOpReduceScatter || commOp_ == flagcxCommOpReduce) {
    multiNic_ = 1;
    for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
      if (clusterInterRankList_[i].size() == 1) {
        multiNic_ = 0;
        break;
      }
    }
  } else {
    multiNic_ = 0;
    for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
      if (clusterInterRankList_[i].size() != 1) {
        multiNic_ = 1;
        break;
      }
    }
  }

  // if inter ranks in a cluster is superier to totalCount_ (single-nic)
  for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
    if (clusterInterRankList_[i].size() > totalCount_) {
      multiNic_ = 0;
      break;
    }
  }

  // if inter ranks in current cluster equal to homo ranks
  eachNicPerRank_ = 1;
  for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
    if (clusterInterRankList_[i].size() != comm->clusterSizes[i]) {
      eachNicPerRank_ = 0;
      break;
    }
  }
  // treat multiple clusters of different sizes as sing-nic
  if (eachNicPerRank_) {
    for (size_t i = 0; i < comm_->nclusters; ++i) {
      if (clusterCount_ != comm_->clusterSizes[i]) {
        eachNicPerRank_ = 0;
        multiNic_ = 0;
        break;
      }
    }
  }

  // initialize #steps and algorithm, sequential implementation by default
  algorithm_ = flagcxAlgoSequential;
  nSeqPreSteps_ = 1;
  nPipePreSteps_ = 0;
  nSeqInterSteps_ = 1;
  nPipePostSteps_ = 0;
  nSeqPostSteps_ = 1;
  // use ring pipeline algo if FLAGCX_C2C_ALGO=RING_PIPELINED (requires >= 2
  // clusters; single-cluster communicators have no inter-cluster hops to
  // pipeline and would otherwise produce negative nPipe*Steps_).
  const char *algorithm = getenv("FLAGCX_C2C_ALGO");
  if (comm_->nclusters > 1 && algorithm != NULL &&
      (strcmp(algorithm, "RING_PIPELINED") == 0 ||
       strcmp(algorithm, "Ring_pipelined") == 0)) {
    // pipeline optimizations for AllGather
    if (commOp_ == flagcxCommOpAllGather) {
      algorithm_ = flagcxAlgoPipeline;
      if (eachNicPerRank_ && multiNic_) { // rank_local
        nSeqPreSteps_ = 0;
        nPipePreSteps_ = 1;
        nSeqInterSteps_ = 0;
        nPipePostSteps_ = comm_->nclusters - 2;
      } else if (multiNic_) { // general multi-nic
        nSeqPreSteps_ = 1;
        nPipePreSteps_ = 0;
        nSeqInterSteps_ = 1;
        nPipePostSteps_ = comm_->nclusters - 2;
      } else { // single nic
        nSeqPreSteps_ = 1;
        nPipePreSteps_ = 0;
        nSeqInterSteps_ = 0;
        nPipePostSteps_ = comm_->nclusters - 1;
      }
    } else if (commOp_ == flagcxCommOpReduceScatter && multiNic_ &&
               totalCount_ > 0 && totalCount_ % comm_->nranks == 0) {
      algorithm_ = flagcxAlgoPipeline;
      nPipePreSteps_ = comm_->nclusters - 2;
      nSeqInterSteps_ = 1;
    } else if (commOp_ == flagcxCommOpAllReduce && multiNic_ &&
               totalCount_ > 0 && totalCount_ % comm_->nranks == 0) {
      algorithm_ = flagcxAlgoPipeline;
      nPipePreSteps_ = comm_->nclusters - 2;
      nSeqInterSteps_ = 1;
      nPipePostSteps_ = comm_->nclusters - 1;
    } else if (commOp_ == flagcxCommOpScatter && eachNicPerRank_ &&
               totalCount_ > 0 && totalCount_ % comm_->nranks == 0) {
      algorithm_ = flagcxAlgoPipeline;
      if (isRootCluster_) {
        nSeqPreSteps_ = 1;
        nPipePreSteps_ = comm_->nclusters - 2;
        nSeqInterSteps_ = 0;
        nPipePostSteps_ = 1;
        nSeqPostSteps_ = 0;
      }
    } else if (commOp_ == flagcxCommOpGather && eachNicPerRank_) {
      algorithm_ = flagcxAlgoPipeline;
      if (isRootCluster_) {
        nSeqPreSteps_ = 0;
        nPipePreSteps_ = 1;
        nSeqInterSteps_ = 0;
        nPipePostSteps_ = comm_->nclusters - 2;
        nSeqPostSteps_ = 1;
      }
    } else if (commOp_ == flagcxCommOpAlltoAll ||
               commOp_ == flagcxCommOpAlltoAllv) {
      algorithm_ = flagcxAlgoPipeline;
      nSeqPreSteps_ = 0;
      nPipePreSteps_ = 1;
      nSeqInterSteps_ = 0;
      nPipePostSteps_ = 0;
      nSeqPostSteps_ = 0;
    }
  }
  // initialize an empty func queue for each step
  for (int i = 0; i < nSeqPreSteps_ + nPipePreSteps_; ++i) {
    preHomoFuncSteps_.emplace_back();
  }
  for (int i = 0; i < nSeqInterSteps_ + nPipePreSteps_ + nPipePostSteps_; ++i) {
    heteroFuncSteps_.emplace_back();
    homoInterFuncSteps_.emplace_back();
  }
  for (int i = 0; i < nPipePostSteps_ + nSeqPostSteps_; ++i) {
    postHomoFuncSteps_.emplace_back();
  }
  TRACE_CALL("flagcxC2cPlanner(nSeqPreSteps, nPipePreSteps, nSeqInterSteps, "
             "nPipePostSteps, nSeqPostSteps) = (%d, %d, %d, %d, %d)",
             nSeqPreSteps_, nPipePreSteps_, nSeqInterSteps_, nPipePostSteps_,
             nSeqPostSteps_);

  // set strategyFound_ to 0
  strategyFound_ = 0;

  // init inter-rank buffer info manager
  interRankBufferInfoManager_ = flagcxInterRankBufferInfoManager(totalCount_);
}

flagcxC2cPlanner::flagcxC2cPlanner(const char *path) {
  INFO(FLAGCX_ENV, "FLAGCX_C2C_ALGO_IMPORT_PATH set by environment to %s",
       path);
  importXml(path);
}

flagcxC2cPlanner::~flagcxC2cPlanner() {}

// homoType: 0, pre; 1, homoInter; 2, post,
// mode: 0, multiNic+eachNicPerRank; 1, normal; 2, single-nic
// For now, we support AllReduce, AllGather, ReduceScatter, Reduce, Broadcast,
// AlltoAll/v operator mapping
flagcxCommOp_t flagcxC2cPlanner::getC2cHomoCommOp(int homoType, int mode) {
  switch (commOp_) {
    case flagcxCommOpSend:
      return flagcxCommOpSend;
    case flagcxCommOpRecv:
      return flagcxCommOpRecv;
    case flagcxCommOpBroadcast:
      switch (homoType) {
        case 0:
          switch (isRootCluster_) {
            case 0:
              return flagcxCommNoOp;
            case 1:
              return flagcxCommOpBroadcast;
          }
        case 1:
          return flagcxCommNoOp;
        case 2:
          switch (isRootCluster_) {
            case 0:
              return flagcxCommOpBroadcast;
            case 1:
              return flagcxCommNoOp;
          }
      }
    case flagcxCommOpGather:
      switch (homoType) {
        case 0:
          switch (mode) {
            case 0:
              switch (isRootCluster_) {
                case 0:
                  return flagcxCommNoOp;
                case 1:
                  return flagcxCommOpGather;
              }
            case 1:
              return flagcxCommOpAllGather;
            case 2:
              return flagcxCommOpGather;
          }
        case 1:
          switch (mode) {
            case 0:
              return flagcxCommNoOp;
            case 1:
            case 2:
              switch (isRootCluster_) {
                case 0:
                  return flagcxCommNoOp;
                case 1:
                  switch (homoInterMyRank_ == 0) {
                    case 0:
                      return flagcxCommOpSend;
                    case 1:
                      return flagcxCommOpRecv;
                  }
              }
          }
        case 2:
          switch (mode) {
            case 0:
              switch (isRootCluster_) {
                case 0:
                  return flagcxCommNoOp;
                case 1:
                  return flagcxCommOpGather;
              }
            case 1:
            case 2:
              switch (isRootCluster_) {
                case 0:
                  return flagcxCommNoOp;
                case 1:
                  switch (rank_ == rootRank_) {
                    case 0:
                      return flagcxCommOpSend;
                    case 1:
                      return flagcxCommOpRecv;
                  }
              }
          }
      }
    case flagcxCommOpScatter:
      switch (homoType) {
        case 0:
          switch (isRootCluster_) {
            case 0:
              return flagcxCommNoOp;
            case 1:
              switch (mode) {
                case 0:
                  return flagcxCommOpScatter;
                case 1:
                case 2:
                  switch (rank_ == rootRank_) {
                    case 0:
                      return flagcxCommOpRecv;
                    case 1:
                      return flagcxCommOpSend;
                  }
              }
          }
        case 1:
          switch (isRootCluster_) {
            case 0:
              switch (mode) {
                case 0:
                  return flagcxCommNoOp;
                case 1:
                case 2:
                  switch (homoInterMyRank_ == 0) {
                    case 0:
                      return flagcxCommOpSend;
                    case 1:
                      return flagcxCommOpRecv;
                  }
              }
            case 1:
              return flagcxCommNoOp;
          }
        case 2:
          switch (mode) {
            case 0:
              switch (isRootCluster_) {
                case 0:
                  return flagcxCommNoOp;
                case 1:
                  return flagcxCommOpScatter;
              }
            case 1:
            case 2:
              return flagcxCommOpScatter;
          }
      }
    case flagcxCommOpReduce:
      switch (homoType) {
        case 0:
          switch (mode) {
            case 0:
              return flagcxCommOpReduceScatter;
            case 1:
              return flagcxCommOpReduce;
            case 2:
              return flagcxCommOpReduce;
          }
        case 1:
          switch (isRootCluster_) {
            case 0:
              return flagcxCommNoOp;
            case 1:
              return flagcxCommOpReduce;
          }
        case 2:
          return flagcxCommNoOp;
      }
    case flagcxCommOpAllReduce:
      switch (homoType) {
        case 0:
          switch (mode) {
            case 0:
              return flagcxCommOpReduceScatter;
            case 1:
              return flagcxCommOpReduce;
            case 2:
              return flagcxCommOpReduce;
          }
        case 1:
          if (algorithm_ == flagcxAlgoSequential) {
            return flagcxCommOpAllReduce;
          }
          switch (mode) {
            case 0:
              return flagcxCommOpReduceScatter;
            case 1:
              return flagcxCommOpAllReduce;
            case 2:
              return flagcxCommOpAllReduce;
          }
        case 2:
          if (algorithm_ == flagcxAlgoPipeline) {
            return flagcxCommOpBroadcast;
          }
          switch (mode) {
            case 0:
              return flagcxCommNoOp;
            case 1:
              return flagcxCommOpAllReduce;
            case 2:
              return flagcxCommNoOp;
          }
      }
    case flagcxCommOpAllGather:
      switch (homoType) {
        case 0:
          switch (mode) {
            case 0:
              return flagcxCommOpAllGather;
            case 1:
              return flagcxCommOpAllGather;
            case 2:
              return flagcxCommOpGather;
          }
        case 1:
          return flagcxCommNoOp;
        case 2:
          return flagcxCommOpBroadcast;
      }
    case flagcxCommOpReduceScatter:
      switch (homoType) {
        case 0:
          switch (mode) {
            case 0:
              return flagcxCommOpReduceScatter;
            case 1:
              return flagcxCommOpReduce;
            case 2:
              return flagcxCommOpReduce;
          }
        case 1:
          switch (mode) {
            case 0:
              if (algorithm_ == flagcxAlgoPipeline) {
                return flagcxCommOpReduceScatter;
              } else {
                return flagcxCommOpAllReduce;
              }
            case 1:
              return flagcxCommOpAllReduce;
            case 2:
              return flagcxCommOpAllReduce;
          }
        case 2:
          switch (mode) {
            case 0:
              if (algorithm_ == flagcxAlgoPipeline) {
                return flagcxCommNoOp;
              } else {
                return flagcxCommOpReduceScatter;
              }
            case 1:
              return flagcxCommOpReduceScatter;
            case 2:
              return flagcxCommOpReduceScatter;
          }
      }
    case flagcxCommOpAlltoAll:
      switch (homoType) {
        case 0:
          return flagcxCommOpAlltoAll;
        case 1:
          return flagcxCommNoOp;
        case 2:
          return flagcxCommNoOp;
      }
    case flagcxCommOpAlltoAllv:
      switch (homoType) {
        case 0:
          return flagcxCommOpAlltoAllv;
        case 1:
          return flagcxCommNoOp;
        case 2:
          return flagcxCommNoOp;
      }
    default:
      return flagcxCommNoOp;
  }
}

flagcxResult_t flagcxC2cPlanner::importXml(const char *prefix) {
  if (prefix == nullptr)
    return flagcxInvalidArgument;
  char filename[512];
  int pathLen =
      snprintf(filename, sizeof(filename), "%s_%d.xml", prefix, rank_);
  if (pathLen < 0 || static_cast<size_t>(pathLen) >= sizeof(filename))
    return flagcxInvalidArgument;
  TRACE_CALL("rank %d algo input set to %s", rank_, filename);
  FILE *file = fopen(filename, "r");
  if (!file)
    return flagcxInternalError;

  // primitive fields
  char line[LINE_LEN];
  bool foundChunks = false;
  while (fgets(line, sizeof(line), file)) {
    if (strstr(line, "<nChunks>")) {
      foundChunks = true;
      break;
    }
  }
  if (!foundChunks) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  const size_t parsedChunks = readSizeTag(line, "nChunks");
  size_t chunksize = 0;
  if (totalCount_ == 0) {
    if (parsedChunks != 0) {
      WARN("importXml: incompatible nChunks=%zu for zero totalCount",
           parsedChunks);
      fclose(file);
      return flagcxInvalidArgument;
    }
    chunksize = 0;
  } else {
    if (parsedChunks == 0 || parsedChunks > totalCount_ ||
        totalCount_ % parsedChunks != 0) {
      WARN("importXml: incompatible nChunks=%zu for totalCount=%zu",
           parsedChunks, totalCount_);
      fclose(file);
      return flagcxInvalidArgument;
    }
    chunksize = totalCount_ / parsedChunks;
  }

  bool foundSteps = false;
  while (fgets(line, sizeof(line), file)) {
    if (strstr(line, "<nSeqPreSteps>")) {
      foundSteps = true;
      break;
    }
  }
  if (!foundSteps) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  int seqPreSteps = readIntTag(line, "nSeqPreSteps");
  if (!fgets(line, sizeof(line), file)) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  int pipePreSteps = readIntTag(line, "nPipePreSteps");
  if (!fgets(line, sizeof(line), file)) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  int seqInterSteps = readIntTag(line, "nSeqInterSteps");
  if (!fgets(line, sizeof(line), file)) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  int pipePostSteps = readIntTag(line, "nPipePostSteps");
  if (!fgets(line, sizeof(line), file)) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  int seqPostSteps = readIntTag(line, "nSeqPostSteps");
  if (seqPreSteps < 0 || pipePreSteps < 0 || seqInterSteps < 0 ||
      pipePostSteps < 0 || seqPostSteps < 0) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  TRACE_CALL("flagcxC2cPlanner import from xml: (nSeqPreSteps, nPipePreSteps, "
             "nSeqInterSteps, "
             "nPipePostSteps, nSeqPostSteps) = (%d, %d, %d, %d, %d)",
             seqPreSteps, pipePreSteps, seqInterSteps, pipePostSteps,
             seqPostSteps);

  // load refreshFunc
  int buffType = -1;
  size_t startOffset = 0;
  size_t offset = 0;
  size_t count = 0;
  size_t refreshTotalCount = 0;
  flagcxRedOp_t redOp = flagcxRedNoOp;
  bool foundRefreshEnd = false;
  while (fgets(line, sizeof(line), file)) {
    if (strstr(line, "</RefreshFunc>")) {
      foundRefreshEnd = true;
      break;
    }
    if (strstr(line, "<buffType>"))
      buffType = readIntTag(line, "buffType");
    if (strstr(line, "<start>"))
      startOffset = readSizeTag(line, "start");
    if (strstr(line, "<offset>"))
      offset = readSizeTag(line, "offset");
    if (strstr(line, "<count>"))
      count = readSizeTag(line, "count");
    if (strstr(line, "<totalCount>"))
      refreshTotalCount = readSizeTag(line, "totalCount");
    if (strstr(line, "<redOp>"))
      redOp = static_cast<flagcxRedOp_t>(readIntTag(line, "redOp"));
  }
  if (!foundRefreshEnd) {
    fclose(file);
    return flagcxInvalidArgument;
  }
  if (totalCount_ == 0) {
    if (startOffset != 0 || offset != 0 || count != 0 ||
        refreshTotalCount != 0) {
      fclose(file);
      return flagcxInvalidArgument;
    }
  } else {
    if (offset > refreshTotalCount || count > refreshTotalCount - offset ||
        startOffset > parsedChunks ||
        refreshTotalCount > parsedChunks - startOffset) {
      WARN("importXml: refresh range out of bounds (start=%zu offset=%zu "
           "count=%zu total=%zu nChunks=%zu)",
           startOffset, offset, count, refreshTotalCount, parsedChunks);
      fclose(file);
      return flagcxInvalidArgument;
    }
  }
  TRACE_CALL(
      "init refreshFunc with: offset = %lu, count = %lu, totalCount = %lu, "
      "redOp = %d",
      offset, count, refreshTotalCount, redOp);
  flagcxC2cRefreshFunc parsedRefresh(buffType, startOffset * chunksize,
                                     offset * chunksize, count * chunksize,
                                     refreshTotalCount * chunksize, redOp);

  // function sequences
  auto parsedPre =
      readFunc2DVector<flagcxC2cHomoFunc>(file, chunksize, "PreHomoFuncSteps");
  auto parsedHetero =
      readFunc2DVector<flagcxC2cHeteroFunc>(file, chunksize, "HeteroFuncSteps");
  auto parsedInter = readFunc2DVector<flagcxC2cHomoFunc>(file, chunksize,
                                                         "HomoInterFuncSteps");
  auto parsedPost =
      readFunc2DVector<flagcxC2cHomoFunc>(file, chunksize, "PostHomoFuncSteps");

  fclose(file);

  const size_t expectedPreSteps =
      static_cast<size_t>(seqPreSteps) + static_cast<size_t>(pipePreSteps);
  const size_t expectedHeteroSteps = static_cast<size_t>(seqInterSteps) +
                                     static_cast<size_t>(pipePreSteps) +
                                     static_cast<size_t>(pipePostSteps);
  const size_t expectedPostSteps =
      static_cast<size_t>(pipePostSteps) + static_cast<size_t>(seqPostSteps);
  if (parsedPre.size() != expectedPreSteps ||
      parsedHetero.size() != expectedHeteroSteps ||
      parsedInter.size() != expectedHeteroSteps ||
      parsedPost.size() != expectedPostSteps) {
    WARN("importXml: step table sizes do not match step header counts");
    return flagcxInvalidArgument;
  }

  algorithm_ = flagcxAlgoInput;
  nchunks_ = parsedChunks;
  nSeqPreSteps_ = seqPreSteps;
  nPipePreSteps_ = pipePreSteps;
  nSeqInterSteps_ = seqInterSteps;
  nPipePostSteps_ = pipePostSteps;
  nSeqPostSteps_ = seqPostSteps;
  refreshFunc_ = parsedRefresh;
  preHomoFuncSteps_ = std::move(parsedPre);
  heteroFuncSteps_ = std::move(parsedHetero);
  homoInterFuncSteps_ = std::move(parsedInter);
  postHomoFuncSteps_ = std::move(parsedPost);
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cPlanner::exportXml(const char *prefix) {
  if (prefix == nullptr)
    return flagcxInvalidArgument;
  char filename[512];
  int pathLen =
      snprintf(filename, sizeof(filename), "%s_%d.xml", prefix, rank_);
  if (pathLen < 0 || static_cast<size_t>(pathLen) >= sizeof(filename))
    return flagcxInvalidArgument;
  FILE *file = fopen(filename, "w");
  if (!file)
    return flagcxInternalError;

  fprintf(file, "<FlagcxC2cPlanner>\n");
  size_t exportChunks =
      (nchunks_ > 0 && nchunks_ <= totalCount_ && totalCount_ % nchunks_ == 0)
          ? nchunks_
          : totalCount_;
  fprintf(file, "  <nChunks>%zu</nChunks>\n", exportChunks);
  size_t chunksize = (exportChunks > 0) ? (totalCount_ / exportChunks) : 1;

  // Serialize primitive members
  fprintf(file, "  <nSeqPreSteps>%d</nSeqPreSteps>\n", nSeqPreSteps_);
  fprintf(file, "  <nPipePreSteps>%d</nPipePreSteps>\n", nPipePreSteps_);
  fprintf(file, "  <nSeqInterSteps>%d</nSeqInterSteps>\n", nSeqInterSteps_);
  fprintf(file, "  <nPipePostSteps>%d</nPipePostSteps>\n", nPipePostSteps_);
  fprintf(file, "  <nSeqPostSteps>%d</nSeqPostSteps>\n", nSeqPostSteps_);

  // Serialize refreshFunc
  serializRefreshFunc(file, chunksize, refreshFunc_);

  // Serialize function steps
  serializeFunc2DVector(file, chunksize, preHomoFuncSteps_, "PreHomoFuncSteps");
  serializeFunc2DVector(file, chunksize, heteroFuncSteps_, "HeteroFuncSteps");
  serializeFunc2DVector(file, chunksize, homoInterFuncSteps_,
                        "HomoInterFuncSteps");
  serializeFunc2DVector(file, chunksize, postHomoFuncSteps_,
                        "PostHomoFuncSteps");

  fprintf(file, "</FlagcxC2cPlanner>\n");
  fclose(file);
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cPlanner::refresh(int isSendRecv) {
  if (isSendRecv == 2) {
    for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
      for (size_t j = 0; j < clusterInterRankList_[i].size(); ++j) {
        auto &rankList = interRankBufferInfoManager_.getBufferInfoList(
            i, clusterInterRankList_[i][j]);
        for (auto it = rankList.begin(); it != rankList.end();) {
          int erased = 0;
          if (it->peerRank_ != -1) {
            it = rankList.erase(it);
            erased = 1;
          }
          if (!erased) {
            it++;
          }
        }
      }
    }
    interRankBufferInfoManager_.printBufferInfo(1);
  } else if (isSendRecv) {
    int clusterOffset = 0;
    int lcm = multiNic_ ? getLcmOfInterRankList(clusterInterRankList_) : 1;
    // we use fine-grained granularity to search for balanced hetero-send/recv
    // workloads
    std::string searchGranularity;
    const char *searchGranularityPtr =
        flagcxGetEnv("FLAGCX_C2C_SEARCH_GRANULARITY");
    if (searchGranularityPtr == NULL) {
      searchGranularity = std::string("COARSE");
    } else {
      searchGranularity = std::string(searchGranularityPtr);
      if (searchGranularity != "COARSE" && searchGranularity != "FINE") {
        searchGranularity = std::string("COARSE");
      }
    }
    interRankBufferInfoManager_.resetBufferInfo();
    for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
      size_t nClusterInterRanks =
          multiNic_ ? clusterInterRankList_[i].size() : 1;
      size_t myCount =
          (sendCount_ >= recvCount_)
              ? totalCount_ / nClusterInterRanks
              : (sendCount_ * comm_->clusterSizes[i]) / nClusterInterRanks;
      size_t myRes =
          (sendCount_ >= recvCount_)
              ? totalCount_ % nClusterInterRanks
              : (sendCount_ * comm_->clusterSizes[i]) % nClusterInterRanks;
      size_t minCount = (sendCount_ >= recvCount_)
                            ? totalCount_ / lcm
                            : (sendCount_ * comm_->clusterSizes[i]) / lcm;
      if (searchGranularity == "COARSE") {
        minCount = myCount;
      }
      // for root-required ops, root cluster send or recv buffers based on
      // comm op type we use two flags to avoid redundant sendrecv ops
      int isScheduled = 0;
      int isUseless = 0;
      if (rootClusterId_ >= 0) {
        if ((commOp_ == flagcxCommOpReduce || commOp_ == flagcxCommOpGather) &&
            i == rootClusterId_) {
          isScheduled = 1;
        }
        if ((commOp_ == flagcxCommOpScatter ||
             commOp_ == flagcxCommOpBroadcast) &&
            i != rootClusterId_) {
          isUseless = 1;
        }
      }
      for (size_t j = 0; j < nClusterInterRanks; ++j) {
        size_t clusterdataoffset = 0;
        for (size_t z = 0; z < clusterInterRankList_.size(); ++z) {
          if ((commOp_ == flagcxCommOpReduceScatter ||
               commOp_ == flagcxCommOpAllReduce) &&
              algorithm_ == flagcxAlgoPipeline) {
            size_t rankCount = totalCount_ / comm_->nranks;
            size_t clusterData = rankCount * comm_->clusterSizes[z];
            myCount = clusterData / nClusterInterRanks;
            myRes = clusterData % nClusterInterRanks;
            minCount = clusterData / lcm;
            size_t chunkCount = (minCount > 0) ? minCount : myCount;
            if (chunkCount > 0) {
              size_t numChunks = myCount / chunkCount;
              for (size_t k = 0; k < numChunks; ++k) {
                interRankBufferInfoManager_.pushBackBufferInfo(
                    i, clusterInterRankList_[i][j],
                    clusterdataoffset * rankCount + myCount * j +
                        chunkCount * k,
                    chunkCount, z, 0, (isScheduled || i == z), -1, -1);
              }
              size_t chunkTail = myCount % chunkCount;
              if (chunkTail > 0) {
                interRankBufferInfoManager_.pushBackBufferInfo(
                    i, clusterInterRankList_[i][j],
                    clusterdataoffset * rankCount + myCount * j +
                        chunkCount * numChunks,
                    chunkTail, z, 0, (isScheduled || i == z), -1, -1);
              }
            }
            if (j == nClusterInterRanks - 1 && myRes > 0) {
              interRankBufferInfoManager_.pushBackBufferInfo(
                  i, clusterInterRankList_[i][j],
                  clusterdataoffset * rankCount + myCount * (j + 1), myRes, z,
                  0, (isScheduled || i == z), -1, -1);
            }
            clusterdataoffset += comm_->clusterSizes[z];
          } else if (i != z) {
            if (isUseless == 0) {
              // Distribute remainder evenly: last myRes ranks each get one
              // extra element instead of dumping all remainder on the last
              // rank.
              size_t rankCount =
                  myCount + (j >= nClusterInterRanks - myRes ? 1 : 0);
              size_t rankOffset = 0;
              if (j < nClusterInterRanks - myRes) {
                rankOffset = myCount * j;
              } else {
                rankOffset = myCount * (nClusterInterRanks - myRes) +
                             (myCount + 1) * (j - (nClusterInterRanks - myRes));
              }
              size_t chunkCount =
                  (searchGranularity == "COARSE" || minCount == 0) ? rankCount
                                                                   : minCount;
              if (chunkCount > 0) {
                size_t baseOffset =
                    (sendCount_ >= recvCount_)
                        ? rankOffset
                        : clusterOffset * sendCount_ + rankOffset;
                size_t numChunks = rankCount / chunkCount;
                for (size_t k = 0; k < numChunks; ++k) {
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      i, clusterInterRankList_[i][j],
                      baseOffset + chunkCount * k, chunkCount, z, 0,
                      isScheduled, -1, -1);
                }
                size_t chunkTail = rankCount % chunkCount;
                if (chunkTail > 0) {
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      i, clusterInterRankList_[i][j],
                      baseOffset + chunkCount * numChunks, chunkTail, z, 0,
                      isScheduled, -1, -1);
                }
              }
            }
          }
        }
      }
      clusterOffset += comm_->clusterSizes[i];
    }
    interRankBufferInfoManager_.printBufferInfo(0);
  } else {
    for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
      for (size_t j = 0; j < clusterInterRankList_[i].size(); ++j) {
        auto &rankList = interRankBufferInfoManager_.getBufferInfoList(
            i, clusterInterRankList_[i][j]);
        for (auto it = rankList.begin(); it != rankList.end();) {
          int erased = 0;
          if (it->isRecv_) {
            it = rankList.erase(it);
            erased = 1;
          }
          if (!erased) {
            it++;
          }
        }
      }
    }
    interRankBufferInfoManager_.printBufferInfo(1);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cPlanner::searchHeteroSendRecvOps(int searchMethod,
                                                         int loopId) {
  // cluster j send to cluster z, cluster z recv from cluster j
  for (size_t j = 0; j < clusterInterRankList_.size(); ++j) {
    for (size_t z = j + 1; z < clusterInterRankList_.size(); ++z) {
      for (size_t r1 = 0; r1 < clusterInterRankList_[j].size(); ++r1) {
        auto &jList = interRankBufferInfoManager_.getBufferInfoList(
            j, clusterInterRankList_[j][r1]);
        for (auto it = jList.begin(); it != jList.end();) {
          int erased = 0;
          if (!it->isScheduled_ && !it->isRecv_ && it->clusterIdToSend_ == z) {
            for (size_t r2 = 0; r2 < clusterInterRankList_[z].size(); ++r2) {
              size_t newR2 = (searchMethod == 1)
                                 ? (r2 + r1) % clusterInterRankList_[z].size()
                                 : r2;
              if (interRankBufferInfoManager_.checkIfPossibleToPush(
                      z, clusterInterRankList_[z][newR2], it->offset_,
                      it->count_)) {
                interRankBufferInfoManager_.pushBackBufferInfo(
                    z, clusterInterRankList_[z][newR2], it->offset_, it->count_,
                    0, 1, 1, clusterInterRankList_[j][r1], loopId);
                it->isScheduled_ = 1;
                it->peerRank_ = clusterInterRankList_[z][newR2];
                it->loopId_ = loopId;
                break;
              }
            }
            if (!it->isScheduled_) {
              size_t splitCount = 0;
              size_t maxSplitCount = 0;
              int pushMode = 0;
              int finalPushMode = 0;
              int splitRank = clusterInterRankList_[z][0];
              for (size_t r2 = 0; r2 < clusterInterRankList_[z].size(); ++r2) {
                size_t newR2 = (r2 + r1) % clusterInterRankList_[z].size();
                if (interRankBufferInfoManager_.checkIfPossibleToSplitAndPush(
                        z, clusterInterRankList_[z][newR2], it->offset_,
                        it->count_, &splitCount, &pushMode)) {
                  if (maxSplitCount < splitCount) {
                    maxSplitCount = splitCount;
                    finalPushMode = pushMode;
                    splitRank = clusterInterRankList_[z][newR2];
                  }
                }
              }
              if (maxSplitCount > 0) {
                if (finalPushMode == 0) {
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      z, splitRank, it->offset_, maxSplitCount, 0, 1, 1,
                      clusterInterRankList_[j][r1], loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      j, clusterInterRankList_[j][r1], it->offset_,
                      maxSplitCount, it->clusterIdToSend_, 0, 1, splitRank,
                      loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      j, clusterInterRankList_[j][r1],
                      it->offset_ + maxSplitCount, it->count_ - maxSplitCount,
                      it->clusterIdToSend_, 0, 0, -1, -1);
                } else if (finalPushMode == 1) {
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      z, splitRank, it->offset_ + it->count_ - maxSplitCount,
                      maxSplitCount, 0, 1, 1, clusterInterRankList_[j][r1],
                      loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      j, clusterInterRankList_[j][r1],
                      it->offset_ + it->count_ - maxSplitCount, maxSplitCount,
                      it->clusterIdToSend_, 0, 1, splitRank, loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      j, clusterInterRankList_[j][r1], it->offset_,
                      it->count_ - maxSplitCount, it->clusterIdToSend_, 0, 0,
                      -1, -1);
                }
                it = jList.erase(it);
                erased = 1;
              }
            }
          }
          if (!erased) {
            it++;
          }
        }
      }
    }
  }
  // cluster z send to cluster j, cluster j recv from cluster z
  for (size_t j = 0; j < clusterInterRankList_.size(); ++j) {
    for (size_t z = j + 1; z < clusterInterRankList_.size(); ++z) {
      for (size_t r1 = 0; r1 < clusterInterRankList_[z].size(); ++r1) {
        auto &zList = interRankBufferInfoManager_.getBufferInfoList(
            z, clusterInterRankList_[z][r1]);
        for (auto it = zList.begin(); it != zList.end();) {
          int erased = 0;
          if (!it->isScheduled_ && !it->isRecv_ && it->clusterIdToSend_ == j) {
            for (size_t r2 = 0; r2 < clusterInterRankList_[j].size(); ++r2) {
              size_t newR2 = (searchMethod == 1)
                                 ? (r2 + r1) % clusterInterRankList_[j].size()
                                 : r2;
              if (interRankBufferInfoManager_.checkIfPossibleToPush(
                      j, clusterInterRankList_[j][newR2], it->offset_,
                      it->count_)) {
                interRankBufferInfoManager_.pushBackBufferInfo(
                    j, clusterInterRankList_[j][newR2], it->offset_, it->count_,
                    0, 1, 1, clusterInterRankList_[z][r1], loopId);
                it->isScheduled_ = 1;
                it->peerRank_ = clusterInterRankList_[j][newR2];
                it->loopId_ = loopId;
                break;
              }
            }
            if (!it->isScheduled_) {
              size_t splitCount = 0;
              size_t maxSplitCount = 0;
              int pushMode = 0;
              int finalPushMode = 0;
              int splitRank = clusterInterRankList_[j][0];
              for (size_t r2 = 0; r2 < clusterInterRankList_[j].size(); ++r2) {
                size_t newR2 = (r2 + r1) % clusterInterRankList_[j].size();
                if (interRankBufferInfoManager_.checkIfPossibleToSplitAndPush(
                        j, clusterInterRankList_[j][newR2], it->offset_,
                        it->count_, &splitCount, &pushMode)) {
                  if (maxSplitCount < splitCount) {
                    maxSplitCount = splitCount;
                    finalPushMode = pushMode;
                    splitRank = clusterInterRankList_[j][newR2];
                  }
                }
              }
              if (maxSplitCount > 0) {
                if (finalPushMode == 0) {
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      j, splitRank, it->offset_, maxSplitCount, 0, 1, 1,
                      clusterInterRankList_[z][r1], loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      z, clusterInterRankList_[z][r1], it->offset_,
                      maxSplitCount, it->clusterIdToSend_, 0, 1, splitRank,
                      loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      z, clusterInterRankList_[z][r1],
                      it->offset_ + maxSplitCount, it->count_ - maxSplitCount,
                      it->clusterIdToSend_, 0, 0, -1, -1);
                } else if (finalPushMode == 1) {
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      j, splitRank, it->offset_ + it->count_ - maxSplitCount,
                      maxSplitCount, 0, 1, 1, clusterInterRankList_[z][r1],
                      loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      z, clusterInterRankList_[z][r1],
                      it->offset_ + it->count_ - maxSplitCount, maxSplitCount,
                      it->clusterIdToSend_, 0, 1, splitRank, loopId);
                  interRankBufferInfoManager_.pushBackBufferInfo(
                      z, clusterInterRankList_[z][r1], it->offset_,
                      it->count_ - maxSplitCount, it->clusterIdToSend_, 0, 0,
                      -1, -1);
                }
                it = zList.erase(it);
                erased = 1;
              }
            }
          }
          if (!erased) {
            it++;
          }
        }
      }
    }
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cPlanner::findStrategy() {
  if (algorithm_ == flagcxAlgoPipeline) {
    auto gcdSize = [](size_t a, size_t b) {
      while (b != 0) {
        size_t tmp = b;
        b = a % b;
        a = tmp;
      }
      return a;
    };
    auto foldLcm = [&](size_t &acc, size_t val) {
      if (totalCount_ == 0 || acc == 0 || val == 0) {
        acc = totalCount_;
        return false;
      }
      size_t factor = val / gcdSize(acc, val);
      if (acc > totalCount_ / factor) {
        acc = totalCount_;
        return false;
      }
      acc *= factor;
      return true;
    };

    size_t interRankLcm = 1;
    bool ok = (totalCount_ > 0 && comm_->nranks > 0);
    for (int i = 0; ok && i < comm_->nclusters; ++i) {
      ok = foldLcm(interRankLcm, clusterInterRankList_[i].size());
    }
    const size_t nranks = static_cast<size_t>(comm_->nranks);
    nchunks_ = ok ? nranks : totalCount_;
    for (int i = 0; ok && i < comm_->nclusters; ++i) {
      size_t cSize = static_cast<size_t>(comm_->clusterSizes[i]);
      size_t cInter = clusterInterRankList_[i].size();
      size_t scaled = interRankLcm / gcdSize(cSize, interRankLcm);
      if (scaled > totalCount_ / nranks) {
        ok = false;
        break;
      }
      ok = foldLcm(nchunks_, cSize) && foldLcm(nchunks_, cInter) &&
           foldLcm(nchunks_, scaled * nranks);
    }
    if (!ok || nchunks_ == 0 || nchunks_ > totalCount_ ||
        totalCount_ % nchunks_ != 0) {
      nchunks_ = totalCount_;
    }
  }
  if ((commOp_ == flagcxCommOpBroadcast || commOp_ == flagcxCommOpReduce ||
       commOp_ == flagcxCommOpGather || commOp_ == flagcxCommOpScatter) &&
      rootClusterId_ < 0) {
    WARN("C2C planner invalid rootRank=%d for rooted op=%d", rootRank_,
         commOp_);
    return flagcxInvalidArgument;
  }
  refresh(1);
  // setup refreshFunc
  const bool usesScratch =
      commOp_ == flagcxCommOpReduceScatter ||
      (commOp_ == flagcxCommOpReduce && comm_->nclusters > 1) ||
      (commOp_ == flagcxCommOpScatter &&
       (isRootCluster_ || !eachNicPerRank_)) ||
      (commOp_ == flagcxCommOpGather &&
       ((eachNicPerRank_ && isRootCluster_) ||
        (!eachNicPerRank_ && rank_ != rootRank_)));
  int bufftype = usesScratch ? 2 : 1;
  const bool isPipelinedRed = (commOp_ == flagcxCommOpReduceScatter ||
                               commOp_ == flagcxCommOpAllReduce) &&
                              algorithm_ == flagcxAlgoPipeline;
  size_t localSliceStart = 0;
  size_t localSliceLen = totalCount_;
  if (isPipelinedRed) {
    size_t rankCount = (commOp_ == flagcxCommOpReduceScatter)
                           ? recvCount_
                           : (totalCount_ / comm_->nranks);
    localSliceStart = static_cast<size_t>(clusterOffset_) * rankCount;
    localSliceLen =
        static_cast<size_t>(comm_->clusterSizes[clusterId_]) * rankCount;
  }
  auto &selfBufferList =
      interRankBufferInfoManager_.getBufferInfoList(clusterId_, rank_);
  size_t minOffset = std::numeric_limits<size_t>::max();
  size_t maxEnd = 0;
  for (auto it = selfBufferList.begin(); it != selfBufferList.end(); ++it) {
    if (isPipelinedRed && !(it->isScheduled_)) {
      continue;
    }
    if (algorithm_ == flagcxAlgoPipeline && !isPipelinedRed) {
      if (it->count_ > 0) {
        minOffset = it->offset_;
        maxEnd = it->offset_ + it->count_;
      }
      break;
    }
    if (it->count_ > 0) {
      minOffset = std::min(minOffset, it->offset_);
      maxEnd = std::max(maxEnd, it->offset_ + it->count_);
    }
  }
  if (minOffset < maxEnd && minOffset >= localSliceStart &&
      maxEnd <= localSliceStart + localSliceLen) {
    refreshFunc_ = flagcxC2cRefreshFunc(
        bufftype, localSliceStart, minOffset - localSliceStart,
        maxEnd - minOffset, localSliceLen, redOp_);
  } else {
    refreshFunc_ = flagcxC2cRefreshFunc(bufftype, localSliceStart, 0, 0,
                                        localSliceLen, redOp_);
  }

  // reset multiNic_ based on comm op type
  // since broadcast, alltoall, alltoallv, scatter, gather ops behave
  // identically in both single-nic and multi-nic modes, no special handling is
  // required
  if (commOp_ == flagcxCommOpBroadcast || commOp_ == flagcxCommOpAlltoAll ||
      commOp_ == flagcxCommOpAlltoAllv || commOp_ == flagcxCommOpScatter ||
      commOp_ == flagcxCommOpGather) {
    multiNic_ = 1;
  }

  // reset eachNicPerRank_ based on comm op type
  // since alltoall, alltoallv ops behave identically in both
  // normal and rank-local multi-nic modes
  if (commOp_ == flagcxCommOpAlltoAll || commOp_ == flagcxCommOpAlltoAllv) {
    eachNicPerRank_ = 1;
  }

  int recvType = 1;
  // if scratch buffer is needed
  if (commOp_ == flagcxCommOpReduceScatter ||
      (commOp_ == flagcxCommOpReduce && comm_->nclusters > 1) ||
      (commOp_ == flagcxCommOpScatter &&
       (!eachNicPerRank_ || isRootCluster_)) ||
      (commOp_ == flagcxCommOpGather && rank_ != rootRank_)) {
    recvType = 2;
  }
  int sendType =
      (commOp_ == flagcxCommOpAlltoAll || commOp_ == flagcxCommOpAlltoAllv ||
       (commOp_ == flagcxCommOpScatter &&
        ((rank_ == rootRank_ && !eachNicPerRank_) || isRootCluster_)) ||
       (commOp_ == flagcxCommOpAllGather && eachNicPerRank_ && multiNic_))
          ? 0
          : recvType;

  if (comm_->nclusters == 1 &&
      (commOp_ == flagcxCommOpAllReduce ||
       commOp_ == flagcxCommOpReduceScatter || commOp_ == flagcxCommOpReduce)) {
    // Single-cluster communicator: execute the reduction locally on homoComm
    // without clearing input/output buffers via refreshFunc_.
    refreshFunc_ =
        flagcxC2cRefreshFunc(bufftype, 0, 0, totalCount_, totalCount_, redOp_);
    heteroFuncSteps_[0].emplace_back();
    if (commOp_ == flagcxCommOpAllReduce) {
      preHomoFuncSteps_[0].emplace_back(-1, 0, 1, 0, 0, totalCount_, 0,
                                        flagcxCommOpAllReduce);
    } else if (commOp_ == flagcxCommOpReduce) {
      preHomoFuncSteps_[0].emplace_back(-1, 0, 1, 0, 0, totalCount_, 0,
                                        flagcxCommOpReduce);
    } else {
      postHomoFuncSteps_[0].emplace_back(-1, 0, 1, 0, 0, recvCount_, 2,
                                         flagcxCommOpReduceScatter);
    }
  } else if (multiNic_) {
    // multi-nic
    // setup preHomoFuncs
    if (eachNicPerRank_) {
      // inter ranks equaling to homo ranks
      // setup preHomoFuncs
      flagcxCommOp_t preHomoFuncCommOp = getC2cHomoCommOp(0, 0);
      if (preHomoFuncCommOp == flagcxCommOpReduceScatter) {
        if (commOp_ == flagcxCommOpReduce ||
            algorithm_ == flagcxAlgoSequential) {
          size_t nInter = clusterInterRankList_[clusterId_].size();
          size_t myCount = totalCount_ / nInter;
          size_t myRes = totalCount_ % nInter;
          if (myRes == 0) {
            if (myCount > 0) {
              preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0,
                                                homoMyRank_ * myCount, myCount,
                                                0, flagcxCommOpReduceScatter);
            }
          } else {
            size_t offset = 0;
            for (size_t i = 0; i < nInter; ++i) {
              size_t cnt = myCount + (i >= nInter - myRes ? 1 : 0);
              if (cnt > 0) {
                int dstHomoRank =
                    comm_->globalRank2HomoRank[clusterInterRankList_[clusterId_]
                                                                    [i]];
                preHomoFuncSteps_[0].emplace_back(dstHomoRank, 0, recvType,
                                                  offset, offset, cnt, 0,
                                                  flagcxCommOpReduce);
              }
              offset += cnt;
            }
          }
        } else {
          size_t dataoffset = 0;
          size_t rankCount = totalCount_ / comm_->nranks;
          for (int c = 0; c < comm_->nclusters; ++c) {
            size_t clusterdata = rankCount * comm_->clusterSizes[c];
            size_t preHomoFuncCount =
                clusterdata / clusterInterRankList_[clusterId_].size();
            size_t preHomoFuncRes =
                clusterdata % clusterInterRankList_[clusterId_].size();
            int step =
                (clusterId_ + comm_->nclusters - 1 - c) % comm_->nclusters;
            if (step == comm_->nclusters - 1) {
              step = 0;
            }
            preHomoFuncSteps_[step].emplace_back(
                -1, 0, recvType, dataoffset,
                dataoffset + preHomoFuncCount * homoMyRank_, preHomoFuncCount,
                0, preHomoFuncCommOp);
            if (preHomoFuncRes > 0) {
              preHomoFuncSteps_[step].emplace_back(
                  comm_->globalRank2HomoRank[clusterInterRankList_[clusterId_]
                                                 .back()],
                  0, recvType, dataoffset + clusterdata - preHomoFuncRes,
                  dataoffset + clusterdata - preHomoFuncRes, preHomoFuncRes, 0,
                  flagcxCommOpReduce);
            }
            dataoffset += clusterdata;
          }
        }
      } else if (preHomoFuncCommOp == flagcxCommOpAllGather) {
        preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0,
                                          clusterOffset_ * sendCount_,
                                          sendCount_, 0, preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpBroadcast) {
        preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpGather) {
        preHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                          0, 1, 0, clusterOffset_ * sendCount_,
                                          sendCount_, 0, preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpScatter) {
        size_t dataOffset = 0;
        size_t rankCount = totalCount_ / comm_->nranks;
        size_t step = 0;
        for (int c = 0; c < comm_->nclusters; ++c) {
          if (c != clusterId_) {
            size_t sendDataOffset = dataOffset;
            size_t recvDataOffset = dataOffset + rankCount * homoMyRank_;
            if (algorithm_ == flagcxAlgoSequential) {
              preHomoFuncSteps_[0].emplace_back(
                  comm_->globalRank2HomoRank[rootRank_], 0, 2, sendDataOffset,
                  recvDataOffset, rankCount, 0, preHomoFuncCommOp);
            } else {
              preHomoFuncSteps_[step].emplace_back(
                  comm_->globalRank2HomoRank[rootRank_], 0, 2, sendDataOffset,
                  recvDataOffset, rankCount, 0, preHomoFuncCommOp);
              step++;
            }
          }
          dataOffset += rankCount * comm_->clusterSizes[c];
        }
      } else if (preHomoFuncCommOp == flagcxCommOpSend) {
        preHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                          0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpRecv) {
        preHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                          0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpAlltoAll) {
        preHomoFuncSteps_[0].emplace_back(
            -1, sendType, recvType, clusterOffset_ * sendCount_,
            clusterOffset_ * recvCount_, totalCount_,
            0, // sendCount_ = recvCount_ = totalCount_
            preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpAlltoAllv) {
        preHomoFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0, 0, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommNoOp) {
        preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      }
    } else {
      // otherwise
      flagcxCommOp_t preHomoFuncCommOp = getC2cHomoCommOp(0, 1);
      if (preHomoFuncCommOp == flagcxCommOpReduce) {
        for (int i = 0; i < clusterInterRankList_[clusterId_].size(); ++i) {
          int firstDestCluster = -1;
          for (auto &buffer : interRankBufferInfoManager_.getBufferInfoList(
                   clusterId_, clusterInterRankList_[clusterId_][i])) {
            int step = 0;
            if (commOp_ != flagcxCommOpReduce &&
                algorithm_ == flagcxAlgoPipeline) {
              step = (clusterId_ + comm_->nclusters - 1 -
                      buffer.clusterIdToSend_) %
                     comm_->nclusters;
              if (step == comm_->nclusters - 1) {
                step = 0;
              }
            } else {
              if (firstDestCluster == -1) {
                firstDestCluster = buffer.clusterIdToSend_;
              } else if (buffer.clusterIdToSend_ != firstDestCluster) {
                continue;
              }
            }
            preHomoFuncSteps_[step].emplace_back(
                clusterInterRankList_[clusterId_][i] - (rank_ - homoMyRank_), 0,
                recvType, buffer.offset_, buffer.offset_, buffer.count_, 0,
                preHomoFuncCommOp);
          }
        }
      } else if (preHomoFuncCommOp == flagcxCommOpAllGather) {
        preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0,
                                          clusterOffset_ * sendCount_,
                                          sendCount_, 0, preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpBroadcast) {
        preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpSend) {
        preHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                          0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommOpRecv) {
        preHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                          0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      } else if (preHomoFuncCommOp == flagcxCommNoOp) {
        preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0, 0, totalCount_, 0,
                                          preHomoFuncCommOp);
      }
    }

    // determine hetero send/recv strategies
    // and setup homoInterFuncs
    if (commOp_ == flagcxCommOpAlltoAll) {
      flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
      for (size_t i = 0; i < comm_->nranks; ++i) {
        if (clusterId_ != comm_->clusterIds[i]) {
          heteroFunc.addP2pOp(rank_, i, i * sendCount_, sendCount_, 0);
          heteroFunc.addP2pOp(rank_, i, i * recvCount_, recvCount_, 1);
        }
      }
      heteroFuncSteps_[0].push_back(std::move(heteroFunc));
      homoInterFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0,
                                          totalCount_, 1, flagcxCommNoOp);
    } else if (commOp_ == flagcxCommOpAlltoAllv) {
      flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
      for (size_t i = 0; i < comm_->nranks; ++i) {
        if (flagcxCCLAdaptorNeedSendrecv(sendCounts_[i]) &&
            clusterId_ != comm_->clusterIds[i]) {
          heteroFunc.addP2pOp(rank_, i, sDispls_[i], sendCounts_[i], 0);
        }
        if (flagcxCCLAdaptorNeedSendrecv(recvCounts_[i]) &&
            clusterId_ != comm_->clusterIds[i]) {
          heteroFunc.addP2pOp(rank_, i, rDispls_[i], recvCounts_[i], 1);
        }
      }
      heteroFuncSteps_[0].push_back(std::move(heteroFunc));
      homoInterFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0,
                                          totalCount_, 1, flagcxCommNoOp);
    } else if (commOp_ == flagcxCommOpScatter && eachNicPerRank_) {
      // setup heteroFuncs
      std::vector<flagcxC2cHeteroFunc> heteroFuncStep;
      size_t clusterOffset = 0;
      size_t dataOffset = 0;
      size_t rankCount = totalCount_ / comm_->nranks;
      if (isRootCluster_) {
        for (int c = 0; c < comm_->nclusters; ++c) {
          if (c != clusterId_) {
            size_t sendDataOffset = dataOffset + rankCount * homoMyRank_;
            flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
            heteroFunc.addP2pOp(rank_, clusterOffset + homoMyRank_,
                                sendDataOffset, rankCount, 0);
            heteroFuncStep.push_back(std::move(heteroFunc));
          }
          clusterOffset += comm_->clusterSizes[c];
          dataOffset += rankCount * comm_->clusterSizes[c];
        }
      } else {
        size_t rootClusterRank = 0;
        for (int c = 0; c < comm_->nclusters; ++c) {
          if (c == rootClusterId_)
            break;
          rootClusterRank += comm_->clusterSizes[c];
        }
        flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
        heteroFunc.addP2pOp(rank_, rootClusterRank + homoMyRank_, 0, rankCount,
                            1);
        heteroFuncStep.push_back(std::move(heteroFunc));
      }
      for (size_t s = 0; s < heteroFuncStep.size(); ++s) {
        if (algorithm_ == flagcxAlgoSequential) {
          heteroFuncSteps_[0].push_back(std::move(heteroFuncStep[s]));
        } else {
          heteroFuncSteps_[s].push_back(std::move(heteroFuncStep[s]));
        }
      }

      // setup homoInterFuncs
      flagcxCommOp_t homoInterFuncCommOp = getC2cHomoCommOp(1, 0);
      for (size_t s = 0; s < nPipePreSteps_ + nSeqInterSteps_ + nPipePostSteps_;
           ++s) {
        if (homoInterFuncCommOp == flagcxCommNoOp) {
          homoInterFuncSteps_[s].emplace_back(-1, sendType, recvType, 0, 0,
                                              totalCount_, 1,
                                              homoInterFuncCommOp);
        }
      }
    } else if (commOp_ == flagcxCommOpGather && eachNicPerRank_) {
      std::vector<flagcxC2cHeteroFunc> heteroFuncStep;
      size_t clusterOffset = 0;
      if (isRootCluster_) {
        for (int c = 0; c < comm_->nclusters; ++c) {
          if (c != clusterId_) {
            const size_t scratchOffset = static_cast<size_t>(c) * sendCount_;
            flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
            heteroFunc.addP2pOp(rank_, clusterOffset + homoMyRank_,
                                scratchOffset, sendCount_, 1);
            heteroFuncStep.push_back(std::move(heteroFunc));
          }
          clusterOffset += comm_->clusterSizes[c];
        }
      } else {
        size_t rootClusterRank = 0;
        for (int c = 0; c < comm_->nclusters; ++c) {
          if (c == rootClusterId_)
            break;
          rootClusterRank += comm_->clusterSizes[c];
        }
        flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
        heteroFunc.addP2pOp(rank_, rootClusterRank + homoMyRank_, 0, sendCount_,
                            0);
        heteroFuncStep.push_back(std::move(heteroFunc));
      }
      for (size_t s = 0; s < heteroFuncStep.size(); ++s) {
        if (algorithm_ == flagcxAlgoSequential) {
          heteroFuncSteps_[0].push_back(std::move(heteroFuncStep[s]));
        } else {
          heteroFuncSteps_[s].push_back(std::move(heteroFuncStep[s]));
        }
      }

      // setup homoInterFuncs
      flagcxCommOp_t homoInterFuncCommOp = getC2cHomoCommOp(1, 0);
      for (size_t s = 0; s < nPipePreSteps_ + nSeqInterSteps_ + nPipePostSteps_;
           ++s) {
        if (homoInterFuncCommOp == flagcxCommNoOp) {
          homoInterFuncSteps_[s].emplace_back(-1, sendType, recvType, 0, 0,
                                              totalCount_, 1,
                                              homoInterFuncCommOp);
        }
      }
    } else {
      int heteroAndHomoInterFuncLoops = 1;
      for (int i = 0; i < heteroAndHomoInterFuncLoops; ++i) {
        // search by BFS or DFS
        searchHeteroSendRecvOps(1, i);

        int scheduleCompleted = 1;
        for (size_t j = 0; j < clusterInterRankList_.size(); ++j) {
          for (size_t z = 0; z < clusterInterRankList_[j].size(); ++z) {
            if (!interRankBufferInfoManager_.checkIsScheduled(
                    j, clusterInterRankList_[j][z])) {
              scheduleCompleted = 0;
              break;
            }
          }
          if (!scheduleCompleted) {
            break;
          }
        }

        // setup heteroFuncs
        std::vector<flagcxC2cHeteroFunc> heteroFuncStep;
        for (size_t s = 0;
             s < nSeqInterSteps_ + nPipePreSteps_ + nPipePostSteps_; ++s) {
          heteroFuncStep.emplace_back();
        }
        for (size_t j = 0; j < clusterInterRankList_.size(); ++j) {
          for (size_t z = 0; z < clusterInterRankList_[j].size(); ++z) {
            if (rank_ == clusterInterRankList_[j][z]) {
              auto &rankList =
                  interRankBufferInfoManager_.getBufferInfoList(j, rank_);
              for (auto it = rankList.begin(); it != rankList.end(); ++it) {
                if (it->isScheduled_ && it->loopId_ == i) {
                  size_t offset =
                      ((!it->isRecv_ && commOp_ == flagcxCommOpAllGather &&
                        eachNicPerRank_)
                           ? 0
                           : it->offset_);
                  if (nPipePreSteps_ + nSeqInterSteps_ + nPipePostSteps_ > 1) {
                    if (it->peerRank_ == -1) {
                      continue;
                    }
                    int sendClusterId = it->isRecv_
                                            ? comm_->clusterIds[it->peerRank_]
                                            : clusterId_;
                    int recvClusterId = it->isRecv_
                                            ? clusterId_
                                            : comm_->clusterIds[it->peerRank_];
                    size_t step =
                        (sendClusterId + comm_->nclusters - 1 - recvClusterId) %
                        comm_->nclusters;
                    heteroFuncStep[step].addP2pOp(rank_, it->peerRank_, offset,
                                                  it->count_, it->isRecv_);
                  } else {
                    heteroFuncStep[0].addP2pOp(rank_, it->peerRank_, offset,
                                               it->count_, it->isRecv_);
                  }
                }
              }
            }
          }
        }
        if (commOp_ == flagcxCommOpAllReduce &&
            algorithm_ == flagcxAlgoPipeline) {
          refresh(2);
          for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
            for (size_t j = 0; j < clusterInterRankList_[i].size(); ++j) {
              auto &rankList = interRankBufferInfoManager_.getBufferInfoList(
                  i, clusterInterRankList_[i][j]);
              for (auto it = rankList.begin(); it != rankList.end();) {
                if (it->isScheduled_ && it->peerRank_ == -1) {
                  // broadcast local cluster data at post step 0
                  if (i == clusterId_) {
                    postHomoFuncSteps_[0].emplace_back(
                        clusterInterRankList_[i][j] - (rank_ - homoMyRank_), 1,
                        1, it->offset_, it->offset_, it->count_, 2,
                        flagcxCommOpBroadcast);
                  }
                  // refresh buffer info for the allgather phase
                  for (int c = 0; c < comm_->nclusters; ++c) {
                    if (c == i) {
                      continue;
                    }
                    interRankBufferInfoManager_.pushBackBufferInfo(
                        i, clusterInterRankList_[i][j], it->offset_, it->count_,
                        c, 0, 0, -1, -1);
                  }
                  it = rankList.erase(it);
                } else if (it->isScheduled_) {
                  it = rankList.erase(it);
                } else {
                  ++it;
                }
              }
            }
          }
          interRankBufferInfoManager_.printBufferInfo(0);
          searchHeteroSendRecvOps(1, 0);
          for (size_t j = 0; j < clusterInterRankList_.size(); ++j) {
            for (size_t z = 0; z < clusterInterRankList_[j].size(); ++z) {
              if (rank_ == clusterInterRankList_[j][z]) {
                auto &rankList =
                    interRankBufferInfoManager_.getBufferInfoList(j, rank_);
                for (auto it = rankList.begin(); it != rankList.end(); ++it) {
                  if (it->isScheduled_) {
                    int sendClusterId = it->isRecv_
                                            ? comm_->clusterIds[it->peerRank_]
                                            : clusterId_;
                    int recvClusterId = it->isRecv_
                                            ? clusterId_
                                            : comm_->clusterIds[it->peerRank_];
                    if (sendClusterId == recvClusterId) {
                      continue;
                    }
                    size_t step =
                        (sendClusterId + comm_->nclusters - 1 - recvClusterId) %
                            comm_->nclusters +
                        comm_->nclusters - 1;
                    heteroFuncStep[step].addP2pOp(rank_, it->peerRank_,
                                                  it->offset_, it->count_,
                                                  it->isRecv_);
                  }
                }
              }
            }
          }
        }

        for (size_t s = 0;
             s < nPipePreSteps_ + nSeqInterSteps_ + nPipePostSteps_; ++s) {
          heteroFuncSteps_[s].push_back(std::move(heteroFuncStep[s]));
        }

        // setup homoInterFuncs
        flagcxCommOp_t homoInterFuncCommOp =
            eachNicPerRank_ ? getC2cHomoCommOp(1, 0) : getC2cHomoCommOp(1, 1);
        if (homoInterFuncCommOp == flagcxCommOpAllReduce) {
          if ((commOp_ == flagcxCommOpAllReduce ||
               commOp_ == flagcxCommOpReduceScatter) &&
              algorithm_ == flagcxAlgoPipeline) {
            size_t rankCount = (commOp_ == flagcxCommOpReduceScatter)
                                   ? recvCount_
                                   : (totalCount_ / comm_->nranks);
            size_t localStart = static_cast<size_t>(clusterOffset_) * rankCount;
            size_t localCount =
                static_cast<size_t>(comm_->clusterSizes[clusterId_]) *
                rankCount;
            homoInterFuncSteps_[nPipePreSteps_].emplace_back(
                -1, sendType, recvType, localStart, localStart, localCount, 1,
                homoInterFuncCommOp);
          } else {
            homoInterFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0,
                                                totalCount_, 1,
                                                homoInterFuncCommOp);
          }
        } else if (homoInterFuncCommOp == flagcxCommOpReduce) {
          homoInterFuncSteps_[0].emplace_back(-1, sendType, 1, 0, 0,
                                              totalCount_,
                                              0, // use homoComm
                                              homoInterFuncCommOp);
        } else if (homoInterFuncCommOp == flagcxCommOpReduceScatter) {
          for (int c = 0; c < comm_->nclusters; ++c) {
            int step = algorithm_ == flagcxAlgoSequential
                           ? 0
                           : (clusterId_ + comm_->nclusters - 1 - c) %
                                 comm_->nclusters;
            if (step == comm_->nclusters - 1) {
              continue;
            }
            size_t rankCount = totalCount_ / comm_->nranks;
            size_t recvoffset =
                clusterOffset_ * rankCount + homoMyRank_ * rankCount;
            int recvFlag = algorithm_ == flagcxAlgoPipeline &&
                           commOp_ == flagcxCommOpReduceScatter &&
                           eachNicPerRank_ && step == comm_->nclusters - 2;
            homoInterFuncSteps_[step].emplace_back(
                -1, sendType, recvFlag ? 1 : recvType,
                clusterOffset_ * rankCount, recvFlag ? 0 : recvoffset,
                rankCount, 2, homoInterFuncCommOp);
          }
        } else if (homoInterFuncCommOp == flagcxCommOpSend) {
          homoInterFuncSteps_[0].emplace_back(
              -1, sendType, recvType, 0, 0, totalCount_, 1, homoInterFuncCommOp,
              interRankBufferInfoManager_);
        } else if (homoInterFuncCommOp == flagcxCommOpRecv) {
          homoInterFuncSteps_[0].emplace_back(
              -1, sendType, recvType, 0, 0, totalCount_, 1, homoInterFuncCommOp,
              interRankBufferInfoManager_);
        } else if (homoInterFuncCommOp == flagcxCommNoOp) {
          homoInterFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0,
                                              totalCount_, 1,
                                              homoInterFuncCommOp);
        }

        if (!scheduleCompleted) {
          refresh(0);
          heteroAndHomoInterFuncLoops += 1;
        }
      }
    }
    interRankBufferInfoManager_.printBufferInfo(2);

    // setup postHomoFuncs
    flagcxCommOp_t postHomoFuncCommOp =
        eachNicPerRank_ ? getC2cHomoCommOp(2, 0) : getC2cHomoCommOp(2, 1);
    if (postHomoFuncCommOp == flagcxCommOpAllReduce) {
      postHomoFuncSteps_[0].emplace_back(-1, sendType, 1, 0, 0, recvCount_, 2,
                                         postHomoFuncCommOp);
    } else if (postHomoFuncCommOp == flagcxCommOpReduceScatter) {
      postHomoFuncSteps_[0].emplace_back(-1, sendType, 1,
                                         clusterOffset_ * recvCount_, 0,
                                         recvCount_, 2, postHomoFuncCommOp);
    } else if (postHomoFuncCommOp == flagcxCommOpBroadcast) {
      for (size_t i = 0; i < clusterInterRankList_[clusterId_].size(); ++i) {
        auto &buffList = interRankBufferInfoManager_.getBufferInfoList(
            clusterId_, clusterInterRankList_[clusterId_][i]);
        for (auto it = buffList.begin(); it != buffList.end(); it++) {
          if (it->isRecv_ && it->peerRank_ >= 0 &&
              it->peerRank_ < comm_->nranks) {
            if (commOp_ == flagcxCommOpAllGather) {
              size_t step = 0;
              if (algorithm_ == flagcxAlgoPipeline &&
                  nPipePostSteps_ + nSeqPostSteps_ > 1) {
                step = (comm_->clusterIds[it->peerRank_] + comm_->nclusters -
                        1 - clusterId_) %
                       comm_->nclusters;
              }
              int bcastSendType =
                  (eachNicPerRank_ || nPipePostSteps_ + nSeqPostSteps_ > 1)
                      ? 1
                      : sendType;
              postHomoFuncSteps_[step].emplace_back(
                  clusterInterRankList_[clusterId_][i] - (rank_ - homoMyRank_),
                  bcastSendType, 1, it->offset_, it->offset_, it->count_, 2,
                  postHomoFuncCommOp);
            } else if (nPipePostSteps_ + nSeqPostSteps_ > 1) {
              size_t step = (comm_->clusterIds[it->peerRank_] +
                             comm_->nclusters - clusterId_) %
                            comm_->nclusters;
              postHomoFuncSteps_[step].emplace_back(
                  clusterInterRankList_[clusterId_][i] - (rank_ - homoMyRank_),
                  1, 1, it->offset_, it->offset_, it->count_, 2,
                  postHomoFuncCommOp);
            } else {
              postHomoFuncSteps_[0].emplace_back(
                  clusterInterRankList_[clusterId_][i] - (rank_ - homoMyRank_),
                  sendType, 1, it->offset_, it->offset_, it->count_, 2,
                  postHomoFuncCommOp);
            }
          }
        }
      }
    } else if (postHomoFuncCommOp == flagcxCommOpScatter) {
      if (eachNicPerRank_) {
        postHomoFuncSteps_[0].emplace_back(
            comm_->globalRank2HomoRank[rootRank_], 0, 1,
            clusterOffset_ * recvCount_, 0, recvCount_,
            2 /* scratchbuff: inter-rank received data here during pre-homo */,
            postHomoFuncCommOp);
      } else {
        postHomoFuncSteps_[0].emplace_back(
            clusterInterRankList_[clusterId_][0] - (rank_ - homoMyRank_), 2, 1,
            clusterOffset_ * recvCount_, 0, recvCount_,
            2 /* scratchbuff: inter-rank received data here during pre-homo */,
            postHomoFuncCommOp);
      }
    } else if (postHomoFuncCommOp == flagcxCommOpGather) {
      int step = 0;
      int clusterOffset = 0;
      for (int c = 0; c < comm_->nclusters; ++c) {
        if (c != clusterId_) {
          const size_t scratchOffset = static_cast<size_t>(c) * sendCount_;
          if (algorithm_ == flagcxAlgoSequential) {
            postHomoFuncSteps_[0].emplace_back(
                comm_->globalRank2HomoRank[rootRank_], 2, 1, scratchOffset,
                clusterOffset * sendCount_, sendCount_, 2, postHomoFuncCommOp);
          } else {
            postHomoFuncSteps_[step].emplace_back(
                comm_->globalRank2HomoRank[rootRank_], 2, 1, scratchOffset,
                clusterOffset * sendCount_, sendCount_, 2, postHomoFuncCommOp);
            step++;
          }
        }
        clusterOffset += comm_->clusterSizes[c];
      }
    } else if (postHomoFuncCommOp == flagcxCommOpSend) {
      postHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                         sendType, 1, 0, 0, totalCount_, 2,
                                         postHomoFuncCommOp);
    } else if (postHomoFuncCommOp == flagcxCommOpRecv) {
      postHomoFuncSteps_[0].emplace_back(comm_->globalRank2HomoRank[rootRank_],
                                         sendType, 1, 0, 0, totalCount_, 2,
                                         postHomoFuncCommOp);
    } else if (postHomoFuncCommOp == flagcxCommNoOp) {
    }
  } else {
    // single-nic
    if (commOp_ == flagcxCommOpAllReduce ||
        commOp_ == flagcxCommOpReduceScatter || commOp_ == flagcxCommOpReduce) {
      int firstCluster = commOp_ == flagcxCommOpReduce ? rootClusterId_ : 0;
      int lastCluster =
          commOp_ == flagcxCommOpReduce ? rootClusterId_ + 1 : comm_->nclusters;
      for (int c = firstCluster; c < lastCluster; ++c) {
        if (comm_->clusterSizes[c] < comm_->nclusters) {
          WARN("C2C single-NIC reduction requires one local slot per "
               "cluster: cluster=%d localRanks=%d clusters=%d",
               c, comm_->clusterSizes[c], comm_->nclusters);
          return flagcxNotSupported;
        }
      }
    }

    // setup preHomoFuncs
    flagcxCommOp_t preHomoFuncCommOp = getC2cHomoCommOp(0, 2);
    if (preHomoFuncCommOp == flagcxCommOpReduce) {
      if (totalCount_ > 0) {
        preHomoFuncSteps_[0].emplace_back(
            clusterInterRankList_[clusterId_][0] - (rank_ - homoMyRank_), 0,
            recvType, 0, 0, totalCount_, 0, preHomoFuncCommOp);
      }
    } else if (preHomoFuncCommOp == flagcxCommOpGather) {
      preHomoFuncSteps_[0].emplace_back(
          clusterInterRankList_[clusterId_][0] - (rank_ - homoMyRank_), 0,
          recvType, 0, clusterOffset_ * sendCount_, sendCount_, 0,
          preHomoFuncCommOp);
    } else if (preHomoFuncCommOp == flagcxCommNoOp) {
      preHomoFuncSteps_[0].emplace_back(-1, 0, recvType, 0, 0, totalCount_, 0,
                                        preHomoFuncCommOp);
    }

    // setup heteroFuncs
    if (commOp_ == flagcxCommOpAllReduce ||
        commOp_ == flagcxCommOpReduceScatter || commOp_ == flagcxCommOpReduce) {
      flagcxC2cHeteroFunc heteroFunc = flagcxC2cHeteroFunc();
      for (size_t j = 0; j < clusterInterRankList_.size(); ++j) {
        if (clusterId_ == j) {
          continue;
        }
        if (isRootCluster_ || commOp_ != flagcxCommOpReduce) {
          int homoRankToRecvFromCluster = flagcxC2cGetPeerHomoRank(
              comm_->globalRank2HomoRank[clusterInterRankList_[clusterId_][0]],
              j, clusterId_, homoRanks_);
          if (homoRankToRecvFromCluster < 0) {
            WARN("C2C single-NIC reduction cannot assign receive slot: "
                 "sourceCluster=%zu destinationCluster=%d homoRanks=%d",
                 j, clusterId_, homoRanks_);
            return flagcxNotSupported;
          }
          if (homoMyRank_ == homoRankToRecvFromCluster) {
            heteroFunc.addP2pOp(rank_, clusterInterRankList_[j][0], 0,
                                totalCount_, 1);
          }
        }
        if (!isRootCluster_ || commOp_ != flagcxCommOpReduce) {
          int homoRankToSendToCluster = flagcxC2cGetPeerHomoRank(
              comm_->globalRank2HomoRank[clusterInterRankList_[j][0]],
              clusterId_, j, comm_->clusterSizes[j]);
          if (homoRankToSendToCluster < 0) {
            WARN("C2C single-NIC reduction cannot assign send destination: "
                 "sourceCluster=%d destinationCluster=%zu homoRanks=%d",
                 clusterId_, j, comm_->clusterSizes[j]);
            return flagcxNotSupported;
          }
          int globalRankToSendToCluster =
              homoRankToSendToCluster -
              comm_->globalRank2HomoRank[clusterInterRankList_[j][0]] +
              clusterInterRankList_[j][0];
          if (homoMyRank_ ==
              comm_
                  ->globalRank2HomoRank[clusterInterRankList_[clusterId_][0]]) {
            if ((commOp_ == flagcxCommOpReduce &&
                 comm_->clusterIds[globalRankToSendToCluster] ==
                     rootClusterId_) ||
                (commOp_ == flagcxCommOpAllReduce ||
                 commOp_ == flagcxCommOpReduceScatter)) {
              heteroFunc.addP2pOp(rank_, globalRankToSendToCluster, 0,
                                  totalCount_, 0);
            }
          }
        }
      }
      heteroFuncSteps_[0].push_back(std::move(heteroFunc));
    } else if (commOp_ == flagcxCommOpAllGather) {
      std::vector<flagcxC2cHeteroFunc> heteroFuncStep;
      for (size_t i = 0; i < nPipePreSteps_ + nSeqInterSteps_ + nPipePostSteps_;
           ++i) {
        heteroFuncStep.emplace_back();
      }
      int recvOffset = 0;
      for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
        if (clusterId_ == i) {
          recvOffset += comm_->clusterSizes[i];
          continue;
        }
        if (!clusterInterRankList_[clusterId_].empty() &&
            rank_ == clusterInterRankList_[clusterId_][0]) {
          if (algorithm_ == flagcxAlgoPipeline) {
            size_t step =
                (clusterId_ + comm_->nclusters - 1 - i) % comm_->nclusters;
            size_t recvStep = comm_->nclusters - 2 - step;
            heteroFuncStep[step].addP2pOp(rank_, clusterInterRankList_[i][0],
                                          clusterOffset_ * sendCount_,
                                          clusterCount_ * sendCount_, 0);
            heteroFuncStep[recvStep].addP2pOp(
                rank_, clusterInterRankList_[i][0], recvOffset * sendCount_,
                comm_->clusterSizes[i] * sendCount_, 1);
          } else if (algorithm_ == flagcxAlgoSequential) {
            heteroFuncStep[0].addP2pOp(rank_, clusterInterRankList_[i][0],
                                       clusterOffset_ * sendCount_,
                                       clusterCount_ * sendCount_, 0);
            heteroFuncStep[0].addP2pOp(rank_, clusterInterRankList_[i][0],
                                       recvOffset * sendCount_,
                                       comm_->clusterSizes[i] * sendCount_, 1);
          }
        }
        recvOffset += comm_->clusterSizes[i];
      }
      for (size_t s = 0; s < heteroFuncStep.size(); ++s) {
        heteroFuncSteps_[s].push_back(std::move(heteroFuncStep[s]));
      }
    }

    // setup homoInterFuncs
    flagcxCommOp_t homoInterFuncCommOp = getC2cHomoCommOp(1, 2);
    if (homoInterFuncCommOp == flagcxCommOpAllReduce) {
      homoInterFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0,
                                          totalCount_,
                                          0, // use homoComm
                                          homoInterFuncCommOp);
    } else if (homoInterFuncCommOp == flagcxCommOpReduce) {
      homoInterFuncSteps_[0].emplace_back(-1, sendType, 1, 0, 0, totalCount_,
                                          0, // use homoComm
                                          homoInterFuncCommOp);
    } else if (homoInterFuncCommOp == flagcxCommNoOp) {
      homoInterFuncSteps_[0].emplace_back(-1, sendType, recvType, 0, 0,
                                          totalCount_, 1, homoInterFuncCommOp);
    }

    // setup postHomoFuncs
    flagcxCommOp_t postHomoFuncCommOp = getC2cHomoCommOp(2, 2);
    if (postHomoFuncCommOp == flagcxCommOpReduceScatter) {
      postHomoFuncSteps_[0].emplace_back(-1, sendType, 1,
                                         clusterOffset_ * recvCount_, 0,
                                         recvCount_, 2, postHomoFuncCommOp);
    } else if (postHomoFuncCommOp == flagcxCommOpBroadcast) {
      size_t clusterOffset = 0;
      for (size_t i = 0; i < clusterInterRankList_.size(); ++i) {
        if (nPipePostSteps_ + nSeqPostSteps_ > 1) {
          size_t step = (i + comm_->nclusters - clusterId_) % comm_->nclusters;
          postHomoFuncSteps_[step].emplace_back(
              clusterInterRankList_[clusterId_][0] - (rank_ - homoMyRank_),
              sendType, 1, clusterOffset * sendCount_,
              clusterOffset * sendCount_, comm_->clusterSizes[i] * sendCount_,
              2, postHomoFuncCommOp);
        } else {
          postHomoFuncSteps_[0].emplace_back(
              clusterInterRankList_[clusterId_][0] - (rank_ - homoMyRank_),
              sendType, 1, clusterOffset * sendCount_,
              clusterOffset * sendCount_, comm_->clusterSizes[i] * sendCount_,
              2, postHomoFuncCommOp);
        }
        clusterOffset += comm_->clusterSizes[i];
      }
    }
  }
  if (getenv("FLAGCX_C2C_ALGO_EXPORT_PREFIX")) {
    exportXml(getenv("FLAGCX_C2C_ALGO_EXPORT_PREFIX"));
  } else if (getenv("FLAGCX_C2C_ALGO_EXPORT_PATH")) {
    const char *algoPath = getenv("FLAGCX_C2C_ALGO_EXPORT_PATH");
    size_t algoHash =
        genC2cAlgoHash(sendCount_, recvCount_, rootClusterId_, commOp_, redOp_);
    char prefix[128];
    snprintf(prefix, sizeof(prefix), "%s/%lu", algoPath, algoHash);
    exportXml(prefix);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxC2cPlanner::execute(const void *sendbuff, void *recvbuff,
                                         flagcxDataType_t datatype, int root,
                                         flagcxStream_t stream,
                                         size_t *sendCounts, size_t *sDispls,
                                         size_t *recvCounts, size_t *rDispls) {
  // Planner stages synchronize before continuing, but an outer group defers
  // their Hetero work until after execute returns.
  // C2C planners do not support an outer group. A native group opened with
  // NULL or another Comm also postpones the SDK's nested submissions.
  if (flagcxGroupIsOpen())
    return flagcxInvalidUsage;

  // redOp validation
  if (redOp_ != flagcxRedNoOp) {
    if (redOp_ != flagcxSum && redOp_ != flagcxMax && redOp_ != flagcxMin) {
      WARN("Unsupported reduction operation %d", redOp_);
      return flagcxNotSupported;
    }
  }

  // root validation
  if (root != -1 && (root < 0 || root >= comm_->nranks ||
                     comm_->clusterIds[root] != rootClusterId_)) {
    WARN("Sorry, the input root rank is not valid: root=%d rootClusterId=%d",
         root, rootClusterId_);
    return flagcxInvalidArgument;
  }

  // commOp validation
  // abort if nclusters > n-inter-ranks
  if (commOp_ == flagcxCommOpAllReduce ||
      commOp_ == flagcxCommOpReduceScatter) {
    int clusterCountValid_ = 1;
    for (int i = 0; i < comm_->nclusters; ++i) {
      int interRanks = int(clusterInterRankList_[i].size());
      if (comm_->nclusters > interRanks && comm_->nclusters > 2 &&
          interRanks > 1) {
        clusterCountValid_ = 0;
        break;
      }
    }
    if (!clusterCountValid_) {
      WARN("Unsupported communication operation %d since cluster count is "
           "larger than inter-rank count",
           commOp_);
      return flagcxNotSupported;
    }
  }
  // sendrecv counts and displs validation and initialization
  if (commOp_ == flagcxCommOpAlltoAllv) {
    if (sendCounts == nullptr || sDispls == nullptr || recvCounts == nullptr ||
        rDispls == nullptr) {
      WARN("Sorry, sendrecv counts and displacements need to be set for "
           "AlltoAllv operation");
      return flagcxInvalidArgument;
    }
    sendCounts_ = sendCounts;
    sDispls_ = sDispls;
    recvCounts_ = recvCounts;
    rDispls_ = rDispls;
  }

  int importAlgoFromXmlFile = 0;
  const char *algorithm = getenv("FLAGCX_C2C_ALGO");
  if (algorithm != NULL && (strcmp(algorithm, "XML_INPUT") == 0 ||
                            strcmp(algorithm, "Xml_input") == 0)) {
    const char *algoPath = getenv("FLAGCX_C2C_ALGO_IMPORT_PATH");
    const char *algoPrefix = getenv("FLAGCX_C2C_ALGO_IMPORT_PREFIX");
    if (algoPrefix) {
      FLAGCXCHECK(importXml(algoPrefix));
      importAlgoFromXmlFile = 1;
    } else if (algoPath) {
      size_t algoHash = genC2cAlgoHash(sendCount_, recvCount_, rootClusterId_,
                                       commOp_, redOp_);
      char prefix[128];
      snprintf(prefix, sizeof(prefix), "%s/%lu", algoPath, algoHash);
      FLAGCXCHECK(importXml(prefix));
      importAlgoFromXmlFile = 1;
    }
  }

  if (!strategyFound_ && !importAlgoFromXmlFile) {
    TRACE_CALL("Unable to load existing algorithm. Calling `findStrategy`...");
    FLAGCXCHECK(findStrategy());
    strategyFound_ = 1;
  }

  {
    flagcxResult_t cleanupStatus = (flagcxC2cDrainPendingResources(comm_));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  struct flagcxC2cResources *owner = NULL;
  FLAGCXCHECK(flagcxCalloc(&owner, 1));
  owner->userStream = stream;
  scratchBuffer_ = nullptr;
  flagcxStream_t hetStream = nullptr;
  const int homoRoot = root >= 0 ? comm_->globalRank2HomoRank[root] : -1;
  flagcxResult_t result = [&]() -> flagcxResult_t {
    // init scratch buffer if need
    if (commOp_ == flagcxCommOpReduceScatter ||
        (commOp_ == flagcxCommOpReduce && comm_->nclusters > 1) ||
        (commOp_ == flagcxCommOpScatter &&
         (isRootCluster_ || !eachNicPerRank_)) ||
        (commOp_ == flagcxCommOpGather &&
         ((eachNicPerRank_ && isRootCluster_) ||
          (!eachNicPerRank_ && rank_ != rootRank_)))) {
      FLAGCXCHECK(deviceAdaptor->deviceMalloc(
          &scratchBuffer_, totalCount_ * getFlagcxDataTypeSize(datatype),
          flagcxMemDevice, stream));
    } else {
      scratchBuffer_ = nullptr;
    }

    // In general multi-NIC scatter, the root sends the full input to the other
    // inter-ranks before the local post-scatter. If the root is itself
    // inter-rank 0, that send intentionally skips self, so seed its scratch
    // buffer here.
    if (flagcxC2cNeedsScatterRootScratchSeed(commOp_, eachNicPerRank_, rank_,
                                             rootRank_, homoInterMyRank_)) {
      FLAGCXCHECK(deviceAdaptor->deviceMemcpy(
          scratchBuffer_, const_cast<void *>(sendbuff),
          totalCount_ * getFlagcxDataTypeSize(datatype),
          flagcxMemcpyDeviceToDevice, stream, nullptr));
    }

    void *recvTmpBuff = (scratchBuffer_ == nullptr) ? recvbuff : scratchBuffer_;
    void *sendTmpBuff =
        (commOp_ == flagcxCommOpAlltoAll || commOp_ == flagcxCommOpAlltoAllv ||
         (commOp_ == flagcxCommOpScatter && rank_ == rootRank_) ||
         (commOp_ == flagcxCommOpGather && eachNicPerRank_) ||
         (commOp_ == flagcxCommOpAllGather && eachNicPerRank_ && multiNic_))
            ? const_cast<void *>(sendbuff)
            : recvTmpBuff;

    FLAGCXCHECK(deviceAdaptor->streamCreate(&hetStream));

    // execute sequential preHomoFunc steps
    FLAGCXCHECK(flagcxRunnerRunGroup(
        [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
        [&]() {
          for (int s = 0; s < nSeqPreSteps_; ++s) {
            for (size_t i = 0; i < preHomoFuncSteps_[s].size(); ++i) {
              flagcxResult_t stepResult = preHomoFuncSteps_[s][i].run(
                  sendbuff, recvbuff, scratchBuffer_, datatype, redOp_,
                  homoRoot, comm_, stream, sendCounts_, sDispls_, recvCounts_,
                  rDispls_);
              if (!flagcxRunnerResultAccepted(stepResult))
                return stepResult;
            }
          }
          return flagcxSuccess;
        },
        [&]() { return finishC2cNativeGroup(owner, comm_); }));
    FLAGCXCHECK(deviceAdaptor->streamSynchronize(stream));

    if (refreshFunc_.bufftype_ == -1) {
      refreshFunc_.bufftype_ = scratchBuffer_ == nullptr ? 1 : 2;
      if ((commOp_ == flagcxCommOpReduceScatter ||
           commOp_ == flagcxCommOpAllReduce) &&
          (algorithm_ == flagcxAlgoPipeline ||
           (algorithm_ == flagcxAlgoInput &&
            (nPipePreSteps_ > 0 || nPipePostSteps_ > 0)))) {
        size_t rankCount = (commOp_ == flagcxCommOpReduceScatter)
                               ? recvCount_
                               : (totalCount_ / comm_->nranks);
        size_t localSliceStart =
            static_cast<size_t>(clusterOffset_) * rankCount;
        size_t localSliceLen =
            static_cast<size_t>(comm_->clusterSizes[clusterId_]) * rankCount;
        refreshFunc_.start_ = localSliceStart;
        if ((refreshFunc_.offset_ == 0 && refreshFunc_.count_ == 0) ||
            refreshFunc_.start_ > totalCount_ ||
            refreshFunc_.totalCount_ > totalCount_ - refreshFunc_.start_) {
          refreshFunc_.totalCount_ = localSliceLen;
          if (refreshFunc_.offset_ > localSliceLen) {
            refreshFunc_.offset_ = 0;
            refreshFunc_.count_ = 0;
          } else if (refreshFunc_.count_ >
                     localSliceLen - refreshFunc_.offset_) {
            refreshFunc_.count_ = localSliceLen - refreshFunc_.offset_;
          }
        }
      }
    }
    FLAGCXCHECK(refreshFunc_.run(recvbuff, scratchBuffer_, datatype, stream));
    FLAGCXCHECK(deviceAdaptor->streamSynchronize(stream));

    // execute pipelined preHomoFunc and heteroFunc steps
    for (int s = 0; s < nPipePreSteps_; ++s) {
      FLAGCXCHECK(flagcxRunnerRunGroup(
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
          [&]() {
            for (size_t i = 0; i < preHomoFuncSteps_[nSeqPreSteps_ + s].size();
                 ++i) {
              flagcxResult_t stepResult =
                  preHomoFuncSteps_[nSeqPreSteps_ + s][i].run(
                      sendbuff, recvbuff, scratchBuffer_, datatype, redOp_,
                      homoRoot, comm_, stream, sendCounts_, sDispls_,
                      recvCounts_, rDispls_);
              if (!flagcxRunnerResultAccepted(stepResult))
                return stepResult;
            }
            return flagcxSuccess;
          },
          [&]() { return finishC2cNativeGroup(owner, comm_); }));

      for (size_t i = 0; i < heteroFuncSteps_[s].size(); ++i) {
        flagcxResult_t stepResult = heteroFuncSteps_[s][i].run(
            sendTmpBuff, recvTmpBuff, datatype, comm_, hetStream);
        if (!flagcxRunnerResultAccepted(stepResult))
          return stepResult;

        if (homoInterFuncSteps_[s].size() > i) {
          stepResult = deviceAdaptor->streamSynchronize(hetStream);
          if (stepResult != flagcxSuccess)
            return stepResult;
          stepResult = homoInterFuncSteps_[s][i].run(
              sendbuff, recvbuff, scratchBuffer_, datatype, redOp_, homoRoot,
              comm_, hetStream);
          if (!flagcxRunnerResultAccepted(stepResult))
            return stepResult;
          stepResult =
              refreshFunc_.run(recvbuff, scratchBuffer_, datatype, hetStream);
          if (stepResult != flagcxSuccess)
            return stepResult;
        }
      }
      FLAGCXCHECK(deviceAdaptor->streamSynchronize(stream));
      FLAGCXCHECK(deviceAdaptor->streamSynchronize(hetStream));
    }

    // execute sequential heteroFunc steps
    for (int s = 0; s < nSeqInterSteps_; ++s) {
      for (size_t i = 0; i < heteroFuncSteps_[nPipePreSteps_ + s].size(); ++i) {
        if (algorithm_ == flagcxAlgoSequential ||
            (nPipePreSteps_ == 0 && nPipePostSteps_ == 0)) {
          FLAGCXCHECK(
              refreshFunc_.run(recvbuff, scratchBuffer_, datatype, stream));
        }

        FLAGCXCHECK(heteroFuncSteps_[nPipePreSteps_ + s][i].run(
            sendTmpBuff, recvTmpBuff, datatype, comm_, stream));

        if (homoInterFuncSteps_[nPipePreSteps_ + s].size() > i) {
          FLAGCXCHECK(deviceAdaptor->streamSynchronize(stream));
          FLAGCXCHECK(homoInterFuncSteps_[nPipePreSteps_ + s][i].run(
              sendbuff, recvbuff, scratchBuffer_, datatype, redOp_, homoRoot,
              comm_, stream));
          if ((algorithm_ == flagcxAlgoPipeline ||
               algorithm_ == flagcxAlgoInput) &&
              (nPipePreSteps_ > 0 || nPipePostSteps_ > 0)) {
            FLAGCXCHECK(
                refreshFunc_.run(recvbuff, scratchBuffer_, datatype, stream));
          }
        }
      }
    }
    FLAGCXCHECK(deviceAdaptor->streamSynchronize(stream));

    // execute pipelined heteroFunc and postHomoFunc steps
    for (int s = 0; s < nPipePostSteps_; ++s) {
      FLAGCXCHECK(flagcxRunnerRunGroup(
          [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
          [&]() {
            for (size_t i = 0; i < postHomoFuncSteps_[s].size(); ++i) {
              flagcxResult_t stepResult = postHomoFuncSteps_[s][i].run(
                  sendbuff, recvbuff, scratchBuffer_, datatype, redOp_,
                  homoRoot, comm_, stream);
              if (!flagcxRunnerResultAccepted(stepResult))
                return stepResult;
            }
            return flagcxSuccess;
          },
          [&]() { return finishC2cNativeGroup(owner, comm_); }));

      const int step = nPipePreSteps_ + nSeqInterSteps_ + s;
      for (size_t i = 0; i < heteroFuncSteps_[step].size(); ++i) {
        flagcxResult_t stepResult = heteroFuncSteps_[step][i].run(
            sendTmpBuff, recvTmpBuff, datatype, comm_, hetStream);
        if (!flagcxRunnerResultAccepted(stepResult))
          return stepResult;
        if (homoInterFuncSteps_[step].size() > i) {
          stepResult = deviceAdaptor->streamSynchronize(hetStream);
          if (stepResult != flagcxSuccess)
            return stepResult;
          stepResult = homoInterFuncSteps_[step][i].run(
              sendbuff, recvbuff, scratchBuffer_, datatype, redOp_, homoRoot,
              comm_, hetStream);
          if (!flagcxRunnerResultAccepted(stepResult))
            return stepResult;
        }
      }

      FLAGCXCHECK(deviceAdaptor->streamSynchronize(stream));
      FLAGCXCHECK(deviceAdaptor->streamSynchronize(hetStream));
    }

    // execute sequential postHomoFunc steps
    FLAGCXCHECK(flagcxRunnerRunGroup(
        [&]() { return cclAdaptors[flagcxCCLAdaptorDevice]->groupStart(); },
        [&]() {
          for (int s = 0; s < nSeqPostSteps_; ++s) {
            for (size_t i = 0;
                 i < postHomoFuncSteps_[nPipePostSteps_ + s].size(); ++i) {
              if (algorithm_ == flagcxAlgoSequential ||
                  (nPipePreSteps_ == 0 && nPipePostSteps_ == 0)) {
                flagcxResult_t stepResult = refreshFunc_.run(
                    recvbuff, scratchBuffer_, datatype, stream);
                if (stepResult != flagcxSuccess)
                  return stepResult;
              }
              flagcxResult_t stepResult =
                  postHomoFuncSteps_[nPipePostSteps_ + s][i].run(
                      sendbuff, recvbuff, scratchBuffer_, datatype, redOp_,
                      homoRoot, comm_, stream);
              if (!flagcxRunnerResultAccepted(stepResult))
                return stepResult;
            }
          }
          return flagcxSuccess;
        },
        [&]() { return finishC2cNativeGroup(owner, comm_); }));

    return flagcxSuccess;
  }();

  owner->scratch = scratchBuffer_;
  owner->privateStream = hetStream;
  owner->needDrain = result != flagcxSuccess || owner->scratch != NULL;
  flagcxResult_t cleanup = releaseC2cResources(owner, comm_);
  scratchBuffer_ = NULL;
  if (cleanup != flagcxSuccess) {
    owner->next = comm_->pendingC2cResources;
    comm_->pendingC2cResources = owner;
  } else {
    free(owner);
  }
  if (result == flagcxSuccess)
    result = cleanup;
  return result;
}
