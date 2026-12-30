#include <gtest/gtest.h>

#include "c2c_algo.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

class ScopedEnvVar {
public:
  ScopedEnvVar(const char *name, const char *value) : name_(name) {
    const char *prev = getenv(name);
    if (prev != nullptr) {
      hadPrev_ = true;
      prevVal_ = prev;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }

  ~ScopedEnvVar() {
    if (hadPrev_) {
      setenv(name_.c_str(), prevVal_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

private:
  std::string name_;
  bool hadPrev_ = false;
  std::string prevVal_;
};

class ScopedC2cEnv {
public:
  explicit ScopedC2cEnv(const char *algo, const char *granularity = nullptr)
      : algo_("FLAGCX_C2C_ALGO", algo),
        granularity_("FLAGCX_C2C_SEARCH_GRANULARITY", granularity),
        exportPrefix_("FLAGCX_C2C_ALGO_EXPORT_PREFIX", nullptr),
        exportPath_("FLAGCX_C2C_ALGO_EXPORT_PATH", nullptr),
        importPrefix_("FLAGCX_C2C_ALGO_IMPORT_PREFIX", nullptr),
        importPath_("FLAGCX_C2C_ALGO_IMPORT_PATH", nullptr) {}

private:
  ScopedEnvVar algo_;
  ScopedEnvVar granularity_;
  ScopedEnvVar exportPrefix_;
  ScopedEnvVar exportPath_;
  ScopedEnvVar importPrefix_;
  ScopedEnvVar importPath_;
};

class ScopedFileRemover {
public:
  explicit ScopedFileRemover(std::string path) : path_(std::move(path)) {}
  ScopedFileRemover(const ScopedFileRemover &) = delete;
  ScopedFileRemover &operator=(const ScopedFileRemover &) = delete;
  ScopedFileRemover(ScopedFileRemover &&other) noexcept
      : path_(std::move(other.path_)) {
    other.path_.clear();
  }
  ScopedFileRemover &operator=(ScopedFileRemover &&other) noexcept {
    if (this != &other) {
      if (!path_.empty()) {
        std::remove(path_.c_str());
      }
      path_ = std::move(other.path_);
      other.path_.clear();
    }
    return *this;
  }
  ~ScopedFileRemover() {
    if (!path_.empty()) {
      std::remove(path_.c_str());
    }
  }

private:
  std::string path_;
};

struct TestComm {
  flagcxComm comm{};
  std::vector<int> clusterIds;
  std::vector<int> clusterSizes;
  std::vector<int> globalRank2HomoRank;

  TestComm(int rank, const std::vector<int> &sizes,
           const std::vector<std::vector<int>> &interRanks)
      : clusterSizes(sizes) {
    int nranks = 0;
    for (int s : sizes) {
      nranks += s;
    }
    clusterIds.resize(nranks);
    globalRank2HomoRank.resize(nranks);
    int offset = 0;
    for (size_t c = 0; c < sizes.size(); ++c) {
      for (int l = 0; l < sizes[c]; ++l) {
        clusterIds[offset + l] = static_cast<int>(c);
        globalRank2HomoRank[offset + l] = l;
      }
      offset += sizes[c];
    }

    comm.rank = rank;
    comm.nranks = nranks;
    comm.nclusters = static_cast<int>(sizes.size());
    comm.clusterIds = clusterIds.data();
    comm.clusterSizes = clusterSizes.data();
    comm.globalRank2HomoRank = globalRank2HomoRank.data();
    comm.clusterInterRankList = interRanks;

    int cid = clusterIds[rank];
    comm.homoRank = globalRank2HomoRank[rank];
    comm.homoRanks = clusterSizes[cid];
    comm.homoRootRank = 0;
    comm.homoInterRootRank = 0;
    comm.homoInterMyRank = -1;
    comm.homoInterRanks = static_cast<int>(interRanks[cid].size());
    for (size_t i = 0; i < interRanks[cid].size(); ++i) {
      if (interRanks[cid][i] == rank) {
        comm.homoInterMyRank = static_cast<int>(i);
      }
    }
  }

  flagcxComm_t get() { return &comm; }
};

struct ParsedHomoOp {
  int rootRank = -1;
  int sendType = 0;
  int recvType = 0;
  size_t sendOffset = 0;
  size_t recvOffset = 0;
  size_t count = 0;
  int homoType = 0;
  int commOp = 0;
};

struct ParsedP2pOp {
  int rank = -1;
  int peerRank = -1;
  size_t offset = 0;
  size_t count = 0;
  int isRecv = 0;
};

struct ParsedHeteroFunc {
  std::vector<ParsedP2pOp> p2pOps;
};

struct ParsedRefreshFunc {
  int buffType = -1;
  size_t start = 0;
  size_t offset = 0;
  size_t count = 0;
  size_t totalCount = 0;
  int redOp = 0;
};

struct ParsedPlan {
  size_t nChunks = 0;
  int nSeqPreSteps = 0;
  int nPipePreSteps = 0;
  int nSeqInterSteps = 0;
  int nPipePostSteps = 0;
  int nSeqPostSteps = 0;
  ParsedRefreshFunc refreshFunc;
  std::vector<std::vector<ParsedHomoOp>> preHomoSteps;
  std::vector<std::vector<ParsedHeteroFunc>> heteroSteps;
  std::vector<std::vector<ParsedHomoOp>> homoInterSteps;
  std::vector<std::vector<ParsedHomoOp>> postHomoSteps;
};

bool extractTagValue(const std::string &line, const std::string &tag,
                     std::string &out) {
  const std::string open = "<" + tag + ">";
  const std::string close = "</" + tag + ">";
  size_t start = line.find(open);
  if (start == std::string::npos) {
    return false;
  }
  start += open.size();
  size_t end = line.find(close, start);
  if (end == std::string::npos) {
    return false;
  }
  out = line.substr(start, end - start);
  return true;
}

int parseTagInt(const std::string &line, const std::string &tag) {
  std::string val;
  return extractTagValue(line, tag, val) ? std::stoi(val) : 0;
}

size_t parseTagSize(const std::string &line, const std::string &tag) {
  std::string val;
  return extractTagValue(line, tag, val) ? std::stoull(val) : 0u;
}

ParsedPlan parseExportedXml(const std::string &path, size_t totalCount) {
  ParsedPlan plan;
  std::ifstream in(path);
  EXPECT_TRUE(in.is_open()) << "Failed to open exported XML: " << path;
  if (!in.is_open()) {
    return plan;
  }

  std::string section;
  int curStep = -1;
  bool inRefreshFunc = false;
  bool inHomoFunc = false;
  bool inHeteroFunc = false;
  bool inP2pOp = false;
  ParsedHomoOp curHomo;
  ParsedHeteroFunc curHetero;
  ParsedP2pOp curP2p;
  size_t chunkSize = 1;

  std::string line;
  while (std::getline(in, line)) {
    const char *s = line.c_str();
    if (strstr(s, "<nChunks>")) {
      plan.nChunks = parseTagSize(line, "nChunks");
      chunkSize = (plan.nChunks > 0) ? (totalCount / plan.nChunks) : 1;
    } else if (strstr(s, "<nSeqPreSteps>")) {
      plan.nSeqPreSteps = parseTagInt(line, "nSeqPreSteps");
    } else if (strstr(s, "<nPipePreSteps>")) {
      plan.nPipePreSteps = parseTagInt(line, "nPipePreSteps");
    } else if (strstr(s, "<nSeqInterSteps>")) {
      plan.nSeqInterSteps = parseTagInt(line, "nSeqInterSteps");
    } else if (strstr(s, "<nPipePostSteps>")) {
      plan.nPipePostSteps = parseTagInt(line, "nPipePostSteps");
    } else if (strstr(s, "<nSeqPostSteps>")) {
      plan.nSeqPostSteps = parseTagInt(line, "nSeqPostSteps");
    } else if (strstr(s, "<RefreshFunc>")) {
      inRefreshFunc = true;
    } else if (strstr(s, "</RefreshFunc>")) {
      inRefreshFunc = false;
    } else if (inRefreshFunc) {
      if (strstr(s, "<buffType>")) {
        plan.refreshFunc.buffType = parseTagInt(line, "buffType");
      } else if (strstr(s, "<start>")) {
        plan.refreshFunc.start = parseTagSize(line, "start") * chunkSize;
      } else if (strstr(s, "<offset>")) {
        plan.refreshFunc.offset = parseTagSize(line, "offset") * chunkSize;
      } else if (strstr(s, "<count>")) {
        plan.refreshFunc.count = parseTagSize(line, "count") * chunkSize;
      } else if (strstr(s, "<totalCount>")) {
        plan.refreshFunc.totalCount =
            parseTagSize(line, "totalCount") * chunkSize;
      } else if (strstr(s, "<redOp>")) {
        plan.refreshFunc.redOp = parseTagInt(line, "redOp");
      }
    } else if (strstr(s, "<PreHomoFuncSteps>")) {
      section = "pre";
    } else if (strstr(s, "</PreHomoFuncSteps>")) {
      section.clear();
    } else if (strstr(s, "<HeteroFuncSteps>")) {
      section = "hetero";
    } else if (strstr(s, "</HeteroFuncSteps>")) {
      section.clear();
    } else if (strstr(s, "<HomoInterFuncSteps>")) {
      section = "inter";
    } else if (strstr(s, "</HomoInterFuncSteps>")) {
      section.clear();
    } else if (strstr(s, "<PostHomoFuncSteps>")) {
      section = "post";
    } else if (strstr(s, "</PostHomoFuncSteps>")) {
      section.clear();
    } else if (strstr(s, "<Step/>")) {
      if (section == "pre") {
        plan.preHomoSteps.emplace_back();
      } else if (section == "hetero") {
        plan.heteroSteps.emplace_back();
      } else if (section == "inter") {
        plan.homoInterSteps.emplace_back();
      } else if (section == "post") {
        plan.postHomoSteps.emplace_back();
      }
      curStep = -1;
    } else if (strstr(s, "<Step>")) {
      if (section == "pre") {
        plan.preHomoSteps.emplace_back();
        curStep = static_cast<int>(plan.preHomoSteps.size()) - 1;
      } else if (section == "hetero") {
        plan.heteroSteps.emplace_back();
        curStep = static_cast<int>(plan.heteroSteps.size()) - 1;
      } else if (section == "inter") {
        plan.homoInterSteps.emplace_back();
        curStep = static_cast<int>(plan.homoInterSteps.size()) - 1;
      } else if (section == "post") {
        plan.postHomoSteps.emplace_back();
        curStep = static_cast<int>(plan.postHomoSteps.size()) - 1;
      }
    } else if (strstr(s, "</Step>")) {
      curStep = -1;
    } else if (strstr(s, "<HomoFunc>")) {
      inHomoFunc = true;
      curHomo = ParsedHomoOp{};
    } else if (strstr(s, "</HomoFunc>")) {
      inHomoFunc = false;
      if (curStep >= 0) {
        if (section == "pre") {
          plan.preHomoSteps[curStep].push_back(curHomo);
        } else if (section == "inter") {
          plan.homoInterSteps[curStep].push_back(curHomo);
        } else if (section == "post") {
          plan.postHomoSteps[curStep].push_back(curHomo);
        }
      }
    } else if (strstr(s, "<HeteroFunc>")) {
      inHeteroFunc = true;
      curHetero = ParsedHeteroFunc{};
    } else if (strstr(s, "</HeteroFunc>")) {
      inHeteroFunc = false;
      if (curStep >= 0 && section == "hetero") {
        plan.heteroSteps[curStep].push_back(curHetero);
      }
    } else if (strstr(s, "<P2pOp>")) {
      inP2pOp = true;
      curP2p = ParsedP2pOp{};
    } else if (strstr(s, "</P2pOp>")) {
      inP2pOp = false;
      if (inHeteroFunc) {
        curHetero.p2pOps.push_back(curP2p);
      }
    } else if (inHomoFunc) {
      if (strstr(s, "<rootRank>")) {
        curHomo.rootRank = parseTagInt(line, "rootRank");
      } else if (strstr(s, "<sendType>")) {
        curHomo.sendType = parseTagInt(line, "sendType");
      } else if (strstr(s, "<recvType>")) {
        curHomo.recvType = parseTagInt(line, "recvType");
      } else if (strstr(s, "<sendOffset>")) {
        curHomo.sendOffset = parseTagSize(line, "sendOffset") * chunkSize;
      } else if (strstr(s, "<recvOffset>")) {
        curHomo.recvOffset = parseTagSize(line, "recvOffset") * chunkSize;
      } else if (strstr(s, "<count>")) {
        curHomo.count = parseTagSize(line, "count") * chunkSize;
      } else if (strstr(s, "<homoType>")) {
        curHomo.homoType = parseTagInt(line, "homoType");
      } else if (strstr(s, "<commOp>")) {
        curHomo.commOp = parseTagInt(line, "commOp");
      }
    } else if (inP2pOp) {
      if (strstr(s, "<rank>")) {
        curP2p.rank = parseTagInt(line, "rank");
      } else if (strstr(s, "<peerRank>")) {
        curP2p.peerRank = parseTagInt(line, "peerRank");
      } else if (strstr(s, "<offset>")) {
        curP2p.offset = parseTagSize(line, "offset") * chunkSize;
      } else if (strstr(s, "<count>")) {
        curP2p.count = parseTagSize(line, "count") * chunkSize;
      } else if (strstr(s, "<isRecv>")) {
        curP2p.isRecv = parseTagInt(line, "isRecv");
      }
    }
  }
  return plan;
}

ParsedPlan exportAndParse(flagcxC2cPlanner &planner, int rank,
                          size_t totalCount, const std::string &tag) {
  std::ostringstream prefix;
  prefix << "/tmp/flagcx_c2c_ut_" << getpid() << "_" << tag;
  std::string path = prefix.str() + "_" + std::to_string(rank) + ".xml";
  ScopedFileRemover cleanup(path);
  EXPECT_EQ(planner.exportXml(prefix.str().c_str()), flagcxSuccess);
  return parseExportedXml(path, totalCount);
}

using P2pEdgeMap =
    std::map<std::pair<int, int>, std::multiset<std::pair<size_t, size_t>>>;

void verifyHeteroStepSymmetry(const std::vector<ParsedPlan> &plans,
                              const std::vector<int> &allInterRanks,
                              size_t numSteps, const std::string &label) {
  for (size_t s = 0; s < numSteps; ++s) {
    P2pEdgeMap sends;
    P2pEdgeMap recvs;
    for (int r : allInterRanks) {
      ASSERT_EQ(plans[r].heteroSteps.size(), numSteps);
      for (const auto &hf : plans[r].heteroSteps[s]) {
        for (const auto &op : hf.p2pOps) {
          if (op.isRecv == 0) {
            sends[{op.rank, op.peerRank}].insert({op.offset, op.count});
          } else {
            recvs[{op.peerRank, op.rank}].insert({op.offset, op.count});
          }
        }
      }
    }
    EXPECT_EQ(sends, recvs)
        << label << ": send/recv mismatch at hetero step " << s;
  }
}

// ============================================================================
// Deterministic multi-rank execution simulator mirroring
// flagcxC2cPlanner::execute with poisoned buffers, strict element-range bounds
// checks, stream-concurrency race detection (userStream vs hetStream), and
// exact output-value checks.
// ============================================================================
struct AccessKey {
  int rank;
  int bufKind; // 0 = send, 1 = recv, 2 = scratch
  size_t idx;
  bool operator<(const AccessKey &o) const {
    return std::tie(rank, bufKind, idx) < std::tie(o.rank, o.bufKind, o.idx);
  }
};

struct StreamAccessLog {
  std::set<AccessKey> reads;
  std::set<AccessKey> writes;

  void recordRead(int rank, int bufKind, size_t offset, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      reads.insert({rank, bufKind, offset + i});
    }
  }
  void recordWrite(int rank, int bufKind, size_t offset, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      writes.insert({rank, bufKind, offset + i});
    }
  }
};

void assertNoStreamHazard(const StreamAccessLog &userLog,
                          const StreamAccessLog &hetLog,
                          const std::string &label) {
  for (const auto &w : userLog.writes) {
    EXPECT_EQ(hetLog.writes.count(w), 0u)
        << label << ": W/W stream hazard on rank=" << w.rank
        << " buf=" << w.bufKind << " idx=" << w.idx;
    EXPECT_EQ(hetLog.reads.count(w), 0u)
        << label << ": W/R stream hazard on rank=" << w.rank
        << " buf=" << w.bufKind << " idx=" << w.idx;
  }
  for (const auto &w : hetLog.writes) {
    EXPECT_EQ(userLog.reads.count(w), 0u)
        << label << ": R/W stream hazard on rank=" << w.rank
        << " buf=" << w.bufKind << " idx=" << w.idx;
  }
}

int64_t reduceCombine(int64_t a, int64_t b, flagcxRedOp_t redOp) {
  switch (redOp) {
    case flagcxSum:
      return a + b;
    case flagcxMax:
      return std::max(a, b);
    case flagcxMin:
      return std::min(a, b);
    default:
      return a + b;
  }
}

struct SimConfig {
  std::vector<int> sizes;
  std::vector<std::vector<int>> interRanks;
  size_t sendCount = 0;
  size_t recvCount = 0;
  int rootRank = -1;
  flagcxCommOp_t commOp = flagcxCommOpAllReduce;
  flagcxRedOp_t redOp = flagcxRedNoOp;
  const char *algoEnv = nullptr;
  const char *granularityEnv = nullptr;
  bool inPlace = false;
  bool nullNonRootRecv = false;
  bool useCustomInput = false;
  int64_t customInputVal = 0;
  bool zeroInitRecv = false;
  std::string label;
};

struct SimResult {
  std::vector<ParsedPlan> plans;
  std::vector<std::vector<int64_t>> recvBufs;
  std::vector<std::vector<std::string>> clusterTrace;
};

void computeTopoFlags(const SimConfig &cfg, int rank, bool &multiNic,
                      bool &eachNicPerRank, bool &isRootCluster,
                      int &clusterOffset, int &homoInterMyRank) {
  const int nclusters = static_cast<int>(cfg.sizes.size());
  int nranks = 0;
  for (int s : cfg.sizes) {
    nranks += s;
  }
  int cid = 0;
  clusterOffset = 0;
  {
    int acc = 0;
    for (int c = 0; c < nclusters; ++c) {
      if (rank >= acc && rank < acc + cfg.sizes[c]) {
        cid = c;
        clusterOffset = acc;
        break;
      }
      acc += cfg.sizes[c];
    }
  }
  int rootCid = -1;
  if (cfg.rootRank >= 0 && cfg.rootRank < nranks) {
    int acc = 0;
    for (int c = 0; c < nclusters; ++c) {
      if (cfg.rootRank >= acc && cfg.rootRank < acc + cfg.sizes[c]) {
        rootCid = c;
        break;
      }
      acc += cfg.sizes[c];
    }
  }
  isRootCluster = (rootCid >= 0 && rootCid == cid);

  homoInterMyRank = -1;
  for (size_t i = 0; i < cfg.interRanks[cid].size(); ++i) {
    if (cfg.interRanks[cid][i] == rank) {
      homoInterMyRank = static_cast<int>(i);
    }
  }

  const size_t totalCount = std::max(cfg.sendCount, cfg.recvCount);
  if (cfg.commOp == flagcxCommOpAllReduce ||
      cfg.commOp == flagcxCommOpReduceScatter ||
      cfg.commOp == flagcxCommOpReduce) {
    multiNic = true;
    for (int c = 0; c < nclusters; ++c) {
      if (cfg.interRanks[c].size() == 1) {
        multiNic = false;
        break;
      }
    }
  } else {
    multiNic = false;
    for (int c = 0; c < nclusters; ++c) {
      if (cfg.interRanks[c].size() != 1) {
        multiNic = true;
        break;
      }
    }
  }
  for (int c = 0; c < nclusters; ++c) {
    if (cfg.interRanks[c].size() > totalCount) {
      multiNic = false;
      break;
    }
  }
  eachNicPerRank = true;
  for (int c = 0; c < nclusters; ++c) {
    if (cfg.interRanks[c].size() != static_cast<size_t>(cfg.sizes[c])) {
      eachNicPerRank = false;
      break;
    }
  }
  if (eachNicPerRank) {
    for (int c = 0; c < nclusters; ++c) {
      if (cfg.sizes[cid] != cfg.sizes[c]) {
        eachNicPerRank = false;
        multiNic = false;
        break;
      }
    }
  }
  if (cfg.commOp == flagcxCommOpBroadcast ||
      cfg.commOp == flagcxCommOpAlltoAll ||
      cfg.commOp == flagcxCommOpAlltoAllv ||
      cfg.commOp == flagcxCommOpScatter || cfg.commOp == flagcxCommOpGather) {
    multiNic = true;
  }
  if (cfg.commOp == flagcxCommOpAlltoAll ||
      cfg.commOp == flagcxCommOpAlltoAllv) {
    eachNicPerRank = true;
  }
}

void simulatePlansAndVerify(const SimConfig &cfg,
                            const std::vector<ParsedPlan> &inputPlans,
                            SimResult *outResult = nullptr) {
  static constexpr int64_t kPoisonRecv = -7777777LL;
  static constexpr int64_t kPoisonScratch = -8888888LL;

  const int nclusters = static_cast<int>(cfg.sizes.size());
  int nranks = 0;
  for (int s : cfg.sizes) {
    nranks += s;
  }
  ASSERT_EQ(inputPlans.size(), static_cast<size_t>(nranks));
  const size_t totalCount = std::max(cfg.sendCount, cfg.recvCount);

  std::vector<int> clusterOf(nranks, 0);
  std::vector<int> homoRankOf(nranks, 0);
  std::vector<std::vector<int>> clusterMembers(nclusters);
  {
    int off = 0;
    for (int c = 0; c < nclusters; ++c) {
      for (int l = 0; l < cfg.sizes[c]; ++l) {
        clusterOf[off + l] = c;
        homoRankOf[off + l] = l;
        clusterMembers[c].push_back(off + l);
      }
      off += cfg.sizes[c];
    }
  }
  const int homoRoot = (cfg.rootRank >= 0 && cfg.rootRank < nranks)
                           ? homoRankOf[cfg.rootRank]
                           : -1;

  struct RankState {
    std::vector<int64_t> sendBuf;
    std::vector<int64_t> recvBuf;
    std::vector<int64_t> scratchBuf;
    bool hasScratch = false;
    bool nullRecv = false;
    bool multiNic = false;
    bool eachNicPerRank = false;
    bool isRootCluster = false;
    int clusterOffset = 0;
    int homoInterMyRank = -1;
    ParsedPlan plan;
  };

  std::vector<RankState> ranks(nranks);
  const bool isReduction = (cfg.commOp == flagcxCommOpAllReduce ||
                            cfg.commOp == flagcxCommOpReduceScatter ||
                            cfg.commOp == flagcxCommOpReduce);
  for (int r = 0; r < nranks; ++r) {
    auto &st = ranks[r];
    st.plan = inputPlans[r];
    computeTopoFlags(cfg, r, st.multiNic, st.eachNicPerRank, st.isRootCluster,
                     st.clusterOffset, st.homoInterMyRank);
    st.sendBuf.resize(cfg.sendCount);
    for (size_t k = 0; k < cfg.sendCount; ++k) {
      if (cfg.useCustomInput) {
        st.sendBuf[k] = cfg.customInputVal;
      } else if (isReduction) {
        st.sendBuf[k] = static_cast<int64_t>(clusterOf[r] + 1) * 1000000LL +
                        static_cast<int64_t>(r + 1) * 1000LL +
                        static_cast<int64_t>(k + 1) * 7LL;
      } else {
        st.sendBuf[k] =
            static_cast<int64_t>(r + 1) * 10000LL + static_cast<int64_t>(k + 1);
      }
    }
    st.nullRecv = cfg.nullNonRootRecv && (r != cfg.rootRank);
    if (st.nullRecv) {
      ASSERT_FALSE(cfg.inPlace);
      st.recvBuf.clear();
    } else if (cfg.inPlace) {
      ASSERT_EQ(cfg.sendCount, cfg.recvCount);
      st.recvBuf = st.sendBuf;
    } else {
      st.recvBuf.assign(cfg.recvCount, cfg.zeroInitRecv ? 0LL : kPoisonRecv);
    }

    st.hasScratch = (cfg.commOp == flagcxCommOpReduceScatter ||
                     (cfg.commOp == flagcxCommOpReduce && nclusters > 1) ||
                     (cfg.commOp == flagcxCommOpScatter &&
                      (st.isRootCluster || !st.eachNicPerRank)) ||
                     (cfg.commOp == flagcxCommOpGather &&
                      ((st.eachNicPerRank && st.isRootCluster) ||
                       (!st.eachNicPerRank && r != cfg.rootRank))));
    if (st.hasScratch) {
      st.scratchBuf.assign(totalCount, kPoisonScratch);
    }

    if (flagcxC2cNeedsScatterRootScratchSeed(cfg.commOp, st.eachNicPerRank, r,
                                             cfg.rootRank,
                                             st.homoInterMyRank)) {
      ASSERT_TRUE(st.hasScratch);
      ASSERT_EQ(st.sendBuf.size(), st.scratchBuf.size());
      st.scratchBuf = st.sendBuf;
    }

    // Validate exported step table sizes match header counts.
    ASSERT_EQ(st.plan.preHomoSteps.size(),
              static_cast<size_t>(st.plan.nSeqPreSteps + st.plan.nPipePreSteps))
        << cfg.label << " rank=" << r;
    ASSERT_EQ(st.plan.heteroSteps.size(),
              static_cast<size_t>(st.plan.nSeqInterSteps +
                                  st.plan.nPipePreSteps +
                                  st.plan.nPipePostSteps))
        << cfg.label << " rank=" << r;
    ASSERT_EQ(st.plan.homoInterSteps.size(),
              static_cast<size_t>(st.plan.nSeqInterSteps +
                                  st.plan.nPipePreSteps +
                                  st.plan.nPipePostSteps))
        << cfg.label << " rank=" << r;
    ASSERT_EQ(
        st.plan.postHomoSteps.size(),
        static_cast<size_t>(st.plan.nPipePostSteps + st.plan.nSeqPostSteps))
        << cfg.label << " rank=" << r;
  }

  auto getBuf = [&](int r, int bufType) -> std::vector<int64_t> & {
    if (bufType == 0) {
      return cfg.inPlace ? ranks[r].recvBuf : ranks[r].sendBuf;
    }
    if (bufType == 1) {
      EXPECT_FALSE(ranks[r].nullRecv)
          << cfg.label << " rank=" << r << " accessed NULL recvbuff";
      return ranks[r].recvBuf;
    }
    EXPECT_TRUE(ranks[r].hasScratch)
        << cfg.label << " rank=" << r << " accessed unallocated scratch";
    return ranks[r].scratchBuf;
  };
  auto effectiveBufKind = [&](int bufType) -> int {
    return (cfg.inPlace && bufType == 0) ? 1 : bufType;
  };
  auto sendTmpType = [&](int r) -> int {
    const auto &st = ranks[r];
    if (cfg.commOp == flagcxCommOpAlltoAll ||
        cfg.commOp == flagcxCommOpAlltoAllv ||
        (cfg.commOp == flagcxCommOpScatter && r == cfg.rootRank) ||
        (cfg.commOp == flagcxCommOpGather && st.eachNicPerRank) ||
        (cfg.commOp == flagcxCommOpAllGather && st.eachNicPerRank &&
         st.multiNic)) {
      return 0;
    }
    return st.hasScratch ? 2 : 1;
  };
  auto recvTmpType = [&](int r) -> int { return ranks[r].hasScratch ? 2 : 1; };

  auto runRefresh = [&](int r, StreamAccessLog &log) {
    auto &rf = ranks[r].plan.refreshFunc;
    int64_t identityVal = 0;
    if (rf.redOp == static_cast<int>(flagcxSum)) {
      identityVal = 0;
    } else if (rf.redOp == static_cast<int>(flagcxMin)) {
      identityVal = std::numeric_limits<int64_t>::max();
    } else if (rf.redOp == static_cast<int>(flagcxMax)) {
      identityVal = std::numeric_limits<int64_t>::min();
    } else {
      return;
    }
    ASSERT_LE(rf.offset, rf.totalCount)
        << cfg.label << " refresh offset OOB rank=" << r;
    ASSERT_LE(rf.count, rf.totalCount - rf.offset)
        << cfg.label << " refresh count OOB rank=" << r;
    if (rf.offset == 0 && rf.count == rf.totalCount) {
      return;
    }
    const int bt = (rf.buffType == 1) ? 1 : 2;
    auto &buf = getBuf(r, bt);
    ASSERT_LE(rf.start, buf.size())
        << cfg.label << " refresh start OOB rank=" << r;
    ASSERT_LE(rf.totalCount, buf.size() - rf.start)
        << cfg.label << " refresh range OOB rank=" << r << " start=" << rf.start
        << " total=" << rf.totalCount << " cap=" << buf.size();
    if (rf.offset > 0) {
      for (size_t i = 0; i < rf.offset; ++i) {
        buf[rf.start + i] = identityVal;
      }
      log.recordWrite(r, effectiveBufKind(bt), rf.start, rf.offset);
    }
    const size_t tailOff = rf.offset + rf.count;
    if (tailOff < rf.totalCount) {
      const size_t tailLen = rf.totalCount - tailOff;
      for (size_t i = 0; i < tailLen; ++i) {
        buf[rf.start + tailOff + i] = identityVal;
      }
      log.recordWrite(r, effectiveBufKind(bt), rf.start + tailOff, tailLen);
    }
  };

  auto runHomoOpGroup = [&](const std::vector<int> &members,
                            const std::vector<ParsedHomoOp> &ops,
                            StreamAccessLog &log, const std::string &stage) {
    ASSERT_EQ(members.size(), ops.size());
    if (members.empty()) {
      return;
    }
    const int commOp = ops[0].commOp;
    const size_t count = ops[0].count;
    const int rootHomo = (ops[0].rootRank == -1) ? homoRoot : ops[0].rootRank;
    for (size_t i = 0; i < members.size(); ++i) {
      ASSERT_EQ(ops[i].commOp, commOp)
          << cfg.label << " " << stage << " commOp mismatch in collective";
      ASSERT_EQ(ops[i].count, count)
          << cfg.label << " " << stage << " count mismatch in collective";
    }
    if (commOp == static_cast<int>(flagcxCommNoOp) || count == 0) {
      return;
    }
    const size_t n = members.size();

    if (commOp == static_cast<int>(flagcxCommOpAllReduce)) {
      std::vector<int64_t> acc(count, 0);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &sb = getBuf(r, ops[i].sendType);
        ASSERT_LE(ops[i].sendOffset + count, sb.size())
            << cfg.label << " " << stage << " AllReduce send OOB rank=" << r;
        log.recordRead(r, effectiveBufKind(ops[i].sendType), ops[i].sendOffset,
                       count);
        for (size_t k = 0; k < count; ++k) {
          int64_t v = sb[ops[i].sendOffset + k];
          acc[k] = (i == 0) ? v : reduceCombine(acc[k], v, cfg.redOp);
        }
      }
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &rb = getBuf(r, ops[i].recvType);
        ASSERT_LE(ops[i].recvOffset + count, rb.size())
            << cfg.label << " " << stage << " AllReduce recv OOB rank=" << r;
        for (size_t k = 0; k < count; ++k) {
          rb[ops[i].recvOffset + k] = acc[k];
        }
        log.recordWrite(r, effectiveBufKind(ops[i].recvType), ops[i].recvOffset,
                        count);
      }
    } else if (commOp == static_cast<int>(flagcxCommOpReduce)) {
      ASSERT_GE(rootHomo, 0);
      ASSERT_LT(static_cast<size_t>(rootHomo), n);
      std::vector<int64_t> acc(count, 0);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &sb = getBuf(r, ops[i].sendType);
        ASSERT_LE(ops[i].sendOffset + count, sb.size())
            << cfg.label << " " << stage << " Reduce send OOB rank=" << r;
        log.recordRead(r, effectiveBufKind(ops[i].sendType), ops[i].sendOffset,
                       count);
        for (size_t k = 0; k < count; ++k) {
          int64_t v = sb[ops[i].sendOffset + k];
          acc[k] = (i == 0) ? v : reduceCombine(acc[k], v, cfg.redOp);
        }
      }
      int rootMember = members[rootHomo];
      auto &rb = getBuf(rootMember, ops[rootHomo].recvType);
      ASSERT_LE(ops[rootHomo].recvOffset + count, rb.size())
          << cfg.label << " " << stage
          << " Reduce recv OOB rank=" << rootMember;
      for (size_t k = 0; k < count; ++k) {
        rb[ops[rootHomo].recvOffset + k] = acc[k];
      }
      log.recordWrite(rootMember, effectiveBufKind(ops[rootHomo].recvType),
                      ops[rootHomo].recvOffset, count);
    } else if (commOp == static_cast<int>(flagcxCommOpReduceScatter)) {
      const size_t total = count * n;
      std::vector<int64_t> acc(total, 0);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &sb = getBuf(r, ops[i].sendType);
        ASSERT_LE(ops[i].sendOffset + total, sb.size())
            << cfg.label << " " << stage
            << " ReduceScatter send OOB rank=" << r;
        log.recordRead(r, effectiveBufKind(ops[i].sendType), ops[i].sendOffset,
                       total);
        for (size_t k = 0; k < total; ++k) {
          int64_t v = sb[ops[i].sendOffset + k];
          acc[k] = (i == 0) ? v : reduceCombine(acc[k], v, cfg.redOp);
        }
      }
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &rb = getBuf(r, ops[i].recvType);
        ASSERT_LE(ops[i].recvOffset + count, rb.size())
            << cfg.label << " " << stage
            << " ReduceScatter recv OOB rank=" << r;
        for (size_t k = 0; k < count; ++k) {
          rb[ops[i].recvOffset + k] = acc[i * count + k];
        }
        log.recordWrite(r, effectiveBufKind(ops[i].recvType), ops[i].recvOffset,
                        count);
      }
    } else if (commOp == static_cast<int>(flagcxCommOpAllGather)) {
      std::vector<int64_t> gathered(count * n, 0);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &sb = getBuf(r, ops[i].sendType);
        ASSERT_LE(ops[i].sendOffset + count, sb.size())
            << cfg.label << " " << stage << " AllGather send OOB rank=" << r;
        log.recordRead(r, effectiveBufKind(ops[i].sendType), ops[i].sendOffset,
                       count);
        for (size_t k = 0; k < count; ++k) {
          gathered[i * count + k] = sb[ops[i].sendOffset + k];
        }
      }
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &rb = getBuf(r, ops[i].recvType);
        ASSERT_LE(ops[i].recvOffset + count * n, rb.size())
            << cfg.label << " " << stage << " AllGather recv OOB rank=" << r;
        for (size_t k = 0; k < count * n; ++k) {
          rb[ops[i].recvOffset + k] = gathered[k];
        }
        log.recordWrite(r, effectiveBufKind(ops[i].recvType), ops[i].recvOffset,
                        count * n);
      }
    } else if (commOp == static_cast<int>(flagcxCommOpGather)) {
      ASSERT_GE(rootHomo, 0);
      ASSERT_LT(static_cast<size_t>(rootHomo), n);
      std::vector<int64_t> gathered(count * n, 0);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &sb = getBuf(r, ops[i].sendType);
        ASSERT_LE(ops[i].sendOffset + count, sb.size())
            << cfg.label << " " << stage << " Gather send OOB rank=" << r;
        log.recordRead(r, effectiveBufKind(ops[i].sendType), ops[i].sendOffset,
                       count);
        for (size_t k = 0; k < count; ++k) {
          gathered[i * count + k] = sb[ops[i].sendOffset + k];
        }
      }
      int rootMember = members[rootHomo];
      auto &rb = getBuf(rootMember, ops[rootHomo].recvType);
      ASSERT_LE(ops[rootHomo].recvOffset + count * n, rb.size())
          << cfg.label << " " << stage
          << " Gather recv OOB rank=" << rootMember;
      for (size_t k = 0; k < count * n; ++k) {
        rb[ops[rootHomo].recvOffset + k] = gathered[k];
      }
      log.recordWrite(rootMember, effectiveBufKind(ops[rootHomo].recvType),
                      ops[rootHomo].recvOffset, count * n);
    } else if (commOp == static_cast<int>(flagcxCommOpScatter)) {
      ASSERT_GE(rootHomo, 0);
      ASSERT_LT(static_cast<size_t>(rootHomo), n);
      int rootMember = members[rootHomo];
      auto &sb = getBuf(rootMember, ops[rootHomo].sendType);
      ASSERT_LE(ops[rootHomo].sendOffset + count * n, sb.size())
          << cfg.label << " " << stage
          << " Scatter send OOB rank=" << rootMember;
      log.recordRead(rootMember, effectiveBufKind(ops[rootHomo].sendType),
                     ops[rootHomo].sendOffset, count * n);
      std::vector<int64_t> snapshot(sb.begin() + ops[rootHomo].sendOffset,
                                    sb.begin() + ops[rootHomo].sendOffset +
                                        count * n);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &rb = getBuf(r, ops[i].recvType);
        ASSERT_LE(ops[i].recvOffset + count, rb.size())
            << cfg.label << " " << stage << " Scatter recv OOB rank=" << r;
        for (size_t k = 0; k < count; ++k) {
          rb[ops[i].recvOffset + k] = snapshot[i * count + k];
        }
        log.recordWrite(r, effectiveBufKind(ops[i].recvType), ops[i].recvOffset,
                        count);
      }
    } else if (commOp == static_cast<int>(flagcxCommOpBroadcast)) {
      ASSERT_GE(rootHomo, 0);
      ASSERT_LT(static_cast<size_t>(rootHomo), n);
      int rootMember = members[rootHomo];
      auto &sb = getBuf(rootMember, ops[rootHomo].sendType);
      ASSERT_LE(ops[rootHomo].sendOffset + count, sb.size())
          << cfg.label << " " << stage
          << " Broadcast send OOB rank=" << rootMember;
      log.recordRead(rootMember, effectiveBufKind(ops[rootHomo].sendType),
                     ops[rootHomo].sendOffset, count);
      std::vector<int64_t> payload(sb.begin() + ops[rootHomo].sendOffset,
                                   sb.begin() + ops[rootHomo].sendOffset +
                                       count);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        if (r == rootMember &&
            effectiveBufKind(ops[i].recvType) ==
                effectiveBufKind(ops[rootHomo].sendType) &&
            ops[i].recvOffset == ops[rootHomo].sendOffset) {
          continue; // In-place broadcast on root does not write root's buffer.
        }
        auto &rb = getBuf(r, ops[i].recvType);
        ASSERT_LE(ops[i].recvOffset + count, rb.size())
            << cfg.label << " " << stage << " Broadcast recv OOB rank=" << r;
        for (size_t k = 0; k < count; ++k) {
          rb[ops[i].recvOffset + k] = payload[k];
        }
        log.recordWrite(r, effectiveBufKind(ops[i].recvType), ops[i].recvOffset,
                        count);
      }
    } else if (commOp == static_cast<int>(flagcxCommOpAlltoAll)) {
      std::vector<std::vector<int64_t>> snapshots(n);
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &sb = getBuf(r, ops[i].sendType);
        ASSERT_LE(ops[i].sendOffset + count * n, sb.size());
        log.recordRead(r, effectiveBufKind(ops[i].sendType), ops[i].sendOffset,
                       count * n);
        snapshots[i].assign(sb.begin() + ops[i].sendOffset,
                            sb.begin() + ops[i].sendOffset + count * n);
      }
      for (size_t i = 0; i < n; ++i) {
        int r = members[i];
        auto &rb = getBuf(r, ops[i].recvType);
        ASSERT_LE(ops[i].recvOffset + count * n, rb.size());
        for (size_t j = 0; j < n; ++j) {
          for (size_t k = 0; k < count; ++k) {
            rb[ops[i].recvOffset + j * count + k] = snapshots[j][i * count + k];
          }
        }
        log.recordWrite(r, effectiveBufKind(ops[i].recvType), ops[i].recvOffset,
                        count * n);
      }
    } else {
      FAIL() << cfg.label << " unsupported simulated homo commOp=" << commOp;
    }
  };

  auto runClusterHomoStep = [&](int c, bool isPost, int stepIdx,
                                StreamAccessLog &log,
                                const std::string &stage) {
    const auto &members = clusterMembers[c];
    size_t maxOps = 0;
    for (int r : members) {
      const auto &vec = isPost ? ranks[r].plan.postHomoSteps[stepIdx]
                               : ranks[r].plan.preHomoSteps[stepIdx];
      maxOps = std::max(maxOps, vec.size());
    }
    for (size_t opIdx = 0; opIdx < maxOps; ++opIdx) {
      std::vector<ParsedHomoOp> ops;
      ops.reserve(members.size());
      for (int r : members) {
        const auto &vec = isPost ? ranks[r].plan.postHomoSteps[stepIdx]
                                 : ranks[r].plan.preHomoSteps[stepIdx];
        ASSERT_LT(opIdx, vec.size())
            << cfg.label << " " << stage
            << " mismatched homo op count within cluster " << c;
        ops.push_back(vec[opIdx]);
      }
      runHomoOpGroup(members, ops, log, stage);
    }
  };

  // Cooperative per-cluster execution engine mirroring
  // flagcxC2cPlanner::execute on each cluster independently, connected by
  // ordered per-(src,dst) P2P channels. This accurately simulates BOTH
  // symmetric schedules (AllReduce, ReduceScatter, AllGather) AND asymmetric
  // root/non-root schedules (Scatter, Gather), while detecting deadlocks,
  // unmatched P2P ops, OOB accesses, and userStream vs hetStream hazards within
  // every cluster.
  struct WireMsg {
    std::vector<int64_t> data;
  };
  struct PendingWireSend {
    int srcRank = 0;
    int dstRank = 0;
    WireMsg msg;
  };
  std::map<std::pair<int, int>, std::deque<WireMsg>> wire;
  std::vector<std::vector<std::string>> clusterTrace(nclusters);

  struct ClusterCursor {
    int stage = 0; // 0:seqPre, 1:initRefresh, 2:pipePre, 3:seqInter,
                   // 4:pipePost, 5:seqPost, 6:done
    int s = 0;
    size_t idx = 0;
    bool pipePreUserRan = false;
    bool pipePostUserRan = false;
    bool sendsPosted = false;
    int heteroGroupDepth = 0;
    std::vector<PendingWireSend> pendingHeteroSends;
    StreamAccessLog pipeUserLog;
    StreamAccessLog pipeHetLog;
  };
  std::vector<ClusterCursor> cursors(nclusters);

  auto heteroGroupStart = [&](int c) { cursors[c].heteroGroupDepth++; };
  auto heteroGroupEnd = [&](int c, int stepIdx, size_t idx) {
    ASSERT_GT(cursors[c].heteroGroupDepth, 0);
    cursors[c].heteroGroupDepth--;
    if (cursors[c].heteroGroupDepth == 0) {
      for (auto &ps : cursors[c].pendingHeteroSends) {
        wire[{ps.srcRank, ps.dstRank}].push_back(std::move(ps.msg));
      }
      cursors[c].pendingHeteroSends.clear();
      clusterTrace[c].push_back("heteroGroupLaunch(" + std::to_string(stepIdx) +
                                "," + std::to_string(idx) + ")");
    }
  };

  auto isPipeAlgoForCluster = [&](int c) -> bool {
    int r0 = clusterMembers[c][0];
    const auto &p = ranks[r0].plan;
    return p.nPipePreSteps > 0 || p.nPipePostSteps > 0 ||
           (cfg.algoEnv != nullptr &&
            (strcmp(cfg.algoEnv, "RING_PIPELINED") == 0 ||
             strcmp(cfg.algoEnv, "Ring_pipelined") == 0) &&
            nclusters > 1 &&
            ((cfg.commOp == flagcxCommOpReduceScatter && ranks[r0].multiNic &&
              totalCount > 0 && totalCount % nranks == 0) ||
             (cfg.commOp == flagcxCommOpAllReduce && ranks[r0].multiNic &&
              totalCount > 0 && totalCount % nranks == 0)));
  };

  auto postClusterHeteroSends = [&](int c, int stepIdx, size_t idx,
                                    StreamAccessLog &log) {
    // Mirrors flagcxC2cHeteroFunc::run(): opens a hetero group, queues P2P
    // sends, and flushes them onto the wire ONLY when group depth reaches 0.
    heteroGroupStart(c);
    for (int r : clusterMembers[c]) {
      if (stepIdx >= static_cast<int>(ranks[r].plan.heteroSteps.size()) ||
          idx >= ranks[r].plan.heteroSteps[stepIdx].size()) {
        continue;
      }
      for (const auto &op : ranks[r].plan.heteroSteps[stepIdx][idx].p2pOps) {
        ASSERT_EQ(op.rank, r);
        if (op.isRecv == 0) {
          int sType = sendTmpType(r);
          auto &sb = getBuf(r, sType);
          ASSERT_LE(op.offset + op.count, sb.size())
              << cfg.label << " P2P send OOB rank=" << r;
          log.recordRead(r, effectiveBufKind(sType), op.offset, op.count);
          WireMsg msg;
          msg.data.assign(sb.begin() + op.offset,
                          sb.begin() + op.offset + op.count);
          cursors[c].pendingHeteroSends.push_back(
              {op.rank, op.peerRank, std::move(msg)});
        }
      }
    }
    heteroGroupEnd(c, stepIdx, idx);
  };

  auto canCompleteClusterHeteroRecvs = [&](int c, int stepIdx,
                                           size_t idx) -> bool {
    // Deferred launch (flagcx/core/group.cc): P2P ops cannot complete while an
    // enclosing hetero group is still open.
    if (cursors[c].heteroGroupDepth != 0) {
      return false;
    }
    std::map<std::pair<int, int>, size_t> needed;
    for (int r : clusterMembers[c]) {
      if (stepIdx >= static_cast<int>(ranks[r].plan.heteroSteps.size()) ||
          idx >= ranks[r].plan.heteroSteps[stepIdx].size()) {
        continue;
      }
      for (const auto &op : ranks[r].plan.heteroSteps[stepIdx][idx].p2pOps) {
        if (op.isRecv == 1) {
          needed[{op.peerRank, op.rank}] += 1;
        }
      }
    }
    for (const auto &kv : needed) {
      auto it = wire.find(kv.first);
      if (it == wire.end() || it->second.size() < kv.second) {
        return false;
      }
    }
    return true;
  };

  auto finishClusterHeteroRecvsAndInter = [&](int c, int stepIdx, size_t idx,
                                              StreamAccessLog &log,
                                              bool runPostRefresh) {
    ASSERT_EQ(cursors[c].heteroGroupDepth, 0)
        << cfg.label << " hetero group still open before consuming transfers";
    for (int r : clusterMembers[c]) {
      if (stepIdx >= static_cast<int>(ranks[r].plan.heteroSteps.size()) ||
          idx >= ranks[r].plan.heteroSteps[stepIdx].size()) {
        continue;
      }
      for (const auto &op : ranks[r].plan.heteroSteps[stepIdx][idx].p2pOps) {
        if (op.isRecv == 1) {
          auto &q = wire[{op.peerRank, op.rank}];
          ASSERT_FALSE(q.empty());
          WireMsg msg = std::move(q.front());
          q.pop_front();
          ASSERT_EQ(msg.data.size(), op.count)
              << cfg.label << " P2P count mismatch " << op.peerRank << "->"
              << op.rank;
          int rType = recvTmpType(r);
          auto &rb = getBuf(r, rType);
          ASSERT_LE(op.offset + op.count, rb.size())
              << cfg.label << " P2P recv OOB rank=" << r;
          for (size_t k = 0; k < op.count; ++k) {
            rb[op.offset + k] = msg.data[k];
          }
          log.recordWrite(r, effectiveBufKind(rType), op.offset, op.count);
        }
      }
    }

    // Run homoInterFuncSteps_[stepIdx][idx] if present on this cluster.
    const auto &members = clusterMembers[c];
    bool anyPresent = false;
    int homoType = -1;
    for (int r : members) {
      if (stepIdx < static_cast<int>(ranks[r].plan.homoInterSteps.size()) &&
          ranks[r].plan.homoInterSteps[stepIdx].size() > idx) {
        anyPresent = true;
        homoType = ranks[r].plan.homoInterSteps[stepIdx][idx].homoType;
      }
    }
    if (anyPresent) {
      clusterTrace[c].push_back("hetStreamSync(" + std::to_string(stepIdx) +
                                "," + std::to_string(idx) + ")");
      if (homoType == 1) {
        const auto &irMembers = cfg.interRanks[c];
        std::vector<ParsedHomoOp> ops;
        for (int r : irMembers) {
          ASSERT_GT(ranks[r].plan.homoInterSteps[stepIdx].size(), idx);
          ops.push_back(ranks[r].plan.homoInterSteps[stepIdx][idx]);
        }
        runHomoOpGroup(irMembers, ops, log,
                       "homoInter[" + std::to_string(stepIdx) + "]");
      } else {
        std::vector<ParsedHomoOp> ops;
        for (int r : members) {
          ASSERT_GT(ranks[r].plan.homoInterSteps[stepIdx].size(), idx);
          ops.push_back(ranks[r].plan.homoInterSteps[stepIdx][idx]);
        }
        runHomoOpGroup(members, ops, log,
                       "homoInter[" + std::to_string(stepIdx) + "]");
      }
      clusterTrace[c].push_back("homoInter(" + std::to_string(stepIdx) + "," +
                                std::to_string(idx) + ")");
      if (runPostRefresh) {
        for (int r : members) {
          if (ranks[r].plan.homoInterSteps[stepIdx].size() > idx) {
            runRefresh(r, log);
          }
        }
        clusterTrace[c].push_back("refresh(" + std::to_string(stepIdx) + "," +
                                  std::to_string(idx) + ")");
      }
    }
  };

  auto clusterMaxHeteroAt = [&](int c, int stepIdx) -> size_t {
    size_t m = 0;
    for (int r : clusterMembers[c]) {
      if (stepIdx < static_cast<int>(ranks[r].plan.heteroSteps.size())) {
        m = std::max(m, ranks[r].plan.heteroSteps[stepIdx].size());
      }
    }
    return m;
  };

  for (int iter = 0; iter < 10000; ++iter) {
    bool allDone = true;
    bool progressed = false;
    for (int c = 0; c < nclusters; ++c) {
      auto &cur = cursors[c];
      if (cur.stage == 6) {
        continue;
      }
      allDone = false;
      const auto &members = clusterMembers[c];
      const auto &p0 = ranks[members[0]].plan;
      const bool isPipe = isPipeAlgoForCluster(c);

      if (cur.stage == 0) { // seqPre
        StreamAccessLog log;
        for (int s = 0; s < p0.nSeqPreSteps; ++s) {
          runClusterHomoStep(c, false, s, log,
                             "seqPre[" + std::to_string(s) + "]");
        }
        cur.stage = 1;
        progressed = true;
      } else if (cur.stage == 1) { // initRefresh
        StreamAccessLog log;
        for (int r : members) {
          auto &rf = ranks[r].plan.refreshFunc;
          if (rf.buffType == -1) {
            rf.buffType = ranks[r].hasScratch ? 2 : 1;
            if ((cfg.commOp == flagcxCommOpReduceScatter ||
                 cfg.commOp == flagcxCommOpAllReduce) &&
                isPipe) {
              size_t rankCount = (cfg.commOp == flagcxCommOpReduceScatter)
                                     ? cfg.recvCount
                                     : (totalCount / nranks);
              rf.start =
                  static_cast<size_t>(ranks[r].clusterOffset) * rankCount;
              size_t localLen = static_cast<size_t>(cfg.sizes[c]) * rankCount;
              if ((rf.offset == 0 && rf.count == 0) ||
                  rf.start + rf.totalCount > totalCount) {
                rf.totalCount = localLen;
              }
            }
          }
          runRefresh(r, log);
        }
        cur.stage = 2;
        cur.s = 0;
        cur.idx = 0;
        cur.pipePreUserRan = false;
        cur.sendsPosted = false;
        progressed = true;
      } else if (cur.stage == 2) { // pipePre
        if (cur.s >= p0.nPipePreSteps) {
          cur.stage = 3;
          cur.s = 0;
          cur.idx = 0;
          cur.sendsPosted = false;
          progressed = true;
          continue;
        }
        if (!cur.pipePreUserRan) {
          cur.pipeUserLog = StreamAccessLog{};
          cur.pipeHetLog = StreamAccessLog{};
          runClusterHomoStep(c, false, p0.nSeqPreSteps + cur.s, cur.pipeUserLog,
                             "pipePre[" + std::to_string(cur.s) + "]");
          cur.pipePreUserRan = true;
          cur.idx = 0;
          cur.sendsPosted = false;
          progressed = true;
        }
        size_t maxH = clusterMaxHeteroAt(c, cur.s);
        if (cur.idx >= maxH) {
          assertNoStreamHazard(cur.pipeUserLog, cur.pipeHetLog,
                               cfg.label + " cluster=" + std::to_string(c) +
                                   " pipePre step " + std::to_string(cur.s));
          cur.s++;
          cur.pipePreUserRan = false;
          cur.idx = 0;
          cur.sendsPosted = false;
          progressed = true;
          continue;
        }
        if (!cur.sendsPosted) {
          postClusterHeteroSends(c, cur.s, cur.idx, cur.pipeHetLog);
          cur.sendsPosted = true;
          progressed = true;
        }
        if (canCompleteClusterHeteroRecvs(c, cur.s, cur.idx)) {
          finishClusterHeteroRecvsAndInter(c, cur.s, cur.idx, cur.pipeHetLog,
                                           /*runPostRefresh=*/true);
          cur.idx++;
          cur.sendsPosted = false;
          progressed = true;
        }
      } else if (cur.stage == 3) { // seqInter
        if (cur.s >= p0.nSeqInterSteps) {
          cur.stage = 4;
          cur.s = 0;
          cur.idx = 0;
          cur.pipePostUserRan = false;
          cur.sendsPosted = false;
          progressed = true;
          continue;
        }
        const int step = p0.nPipePreSteps + cur.s;
        size_t maxH = clusterMaxHeteroAt(c, step);
        if (cur.idx >= maxH) {
          cur.s++;
          cur.idx = 0;
          cur.sendsPosted = false;
          progressed = true;
          continue;
        }
        StreamAccessLog log;
        if (!cur.sendsPosted) {
          if (!isPipe || (p0.nPipePreSteps == 0 && p0.nPipePostSteps == 0)) {
            for (int r : members) {
              if (step < static_cast<int>(ranks[r].plan.heteroSteps.size()) &&
                  cur.idx < ranks[r].plan.heteroSteps[step].size()) {
                runRefresh(r, log);
              }
            }
          }
          postClusterHeteroSends(c, step, cur.idx, log);
          cur.sendsPosted = true;
          progressed = true;
        }
        if (canCompleteClusterHeteroRecvs(c, step, cur.idx)) {
          finishClusterHeteroRecvsAndInter(
              c, step, cur.idx, log,
              /*runPostRefresh=*/
              (isPipe && (p0.nPipePreSteps > 0 || p0.nPipePostSteps > 0)));
          cur.idx++;
          cur.sendsPosted = false;
          progressed = true;
        }
      } else if (cur.stage == 4) { // pipePost
        if (cur.s >= p0.nPipePostSteps) {
          cur.stage = 5;
          cur.s = 0;
          cur.idx = 0;
          progressed = true;
          continue;
        }
        if (!cur.pipePostUserRan) {
          cur.pipeUserLog = StreamAccessLog{};
          cur.pipeHetLog = StreamAccessLog{};
          runClusterHomoStep(c, true, cur.s, cur.pipeUserLog,
                             "pipePost[" + std::to_string(cur.s) + "]");
          cur.pipePostUserRan = true;
          cur.idx = 0;
          cur.sendsPosted = false;
          progressed = true;
        }
        const int step = p0.nPipePreSteps + p0.nSeqInterSteps + cur.s;
        size_t maxH = clusterMaxHeteroAt(c, step);
        if (cur.idx >= maxH) {
          assertNoStreamHazard(cur.pipeUserLog, cur.pipeHetLog,
                               cfg.label + " cluster=" + std::to_string(c) +
                                   " pipePost step " + std::to_string(cur.s));
          cur.s++;
          cur.pipePostUserRan = false;
          cur.idx = 0;
          cur.sendsPosted = false;
          progressed = true;
          continue;
        }
        if (!cur.sendsPosted) {
          postClusterHeteroSends(c, step, cur.idx, cur.pipeHetLog);
          cur.sendsPosted = true;
          progressed = true;
        }
        if (canCompleteClusterHeteroRecvs(c, step, cur.idx)) {
          finishClusterHeteroRecvsAndInter(c, step, cur.idx, cur.pipeHetLog,
                                           /*runPostRefresh=*/false);
          cur.idx++;
          cur.sendsPosted = false;
          progressed = true;
        }
      } else if (cur.stage == 5) { // seqPost
        StreamAccessLog log;
        for (int s = 0; s < p0.nSeqPostSteps; ++s) {
          const int stepIdx = p0.nPipePostSteps + s;
          size_t maxOps = p0.postHomoSteps[stepIdx].size();
          for (size_t opIdx = 0; opIdx < maxOps; ++opIdx) {
            if (!isPipe || (p0.nPipePreSteps == 0 && p0.nPipePostSteps == 0)) {
              for (int r : members) {
                runRefresh(r, log);
              }
            }
            std::vector<ParsedHomoOp> ops;
            for (int r : members) {
              ops.push_back(ranks[r].plan.postHomoSteps[stepIdx][opIdx]);
            }
            runHomoOpGroup(members, ops, log,
                           "seqPost[" + std::to_string(s) + "]");
          }
        }
        cur.stage = 6;
        progressed = true;
      }
    }
    if (allDone) {
      break;
    }
    ASSERT_TRUE(progressed) << cfg.label << ": simulated execution deadlocked";
  }

  for (int c = 0; c < nclusters; ++c) {
    ASSERT_EQ(cursors[c].stage, 6)
        << cfg.label << ": cluster " << c << " did not finish execution";
  }
  for (const auto &kv : wire) {
    EXPECT_TRUE(kv.second.empty())
        << cfg.label << ": unconsumed P2P message on edge " << kv.first.first
        << "->" << kv.first.second;
  }

  // Verify exact mathematical output values against textbook reference oracles.
  if (cfg.commOp == flagcxCommOpAllReduce) {
    std::vector<int64_t> expected(cfg.recvCount, 0);
    for (size_t k = 0; k < cfg.recvCount; ++k) {
      for (int r = 0; r < nranks; ++r) {
        expected[k] = (r == 0) ? ranks[r].sendBuf[k]
                               : reduceCombine(expected[k], ranks[r].sendBuf[k],
                                               cfg.redOp);
      }
    }
    for (int r = 0; r < nranks; ++r) {
      EXPECT_EQ(ranks[r].recvBuf, expected)
          << cfg.label << " AllReduce output mismatch on rank " << r;
    }
  } else if (cfg.commOp == flagcxCommOpReduceScatter) {
    std::vector<int64_t> full(totalCount, 0);
    for (size_t k = 0; k < totalCount; ++k) {
      for (int r = 0; r < nranks; ++r) {
        full[k] = (r == 0)
                      ? ranks[r].sendBuf[k]
                      : reduceCombine(full[k], ranks[r].sendBuf[k], cfg.redOp);
      }
    }
    for (int r = 0; r < nranks; ++r) {
      std::vector<int64_t> expected(full.begin() + r * cfg.recvCount,
                                    full.begin() + (r + 1) * cfg.recvCount);
      EXPECT_EQ(ranks[r].recvBuf, expected)
          << cfg.label << " ReduceScatter output mismatch on rank " << r;
    }
  } else if (cfg.commOp == flagcxCommOpReduce) {
    std::vector<int64_t> expected(cfg.recvCount, 0);
    for (size_t k = 0; k < cfg.recvCount; ++k) {
      for (int r = 0; r < nranks; ++r) {
        expected[k] = (r == 0) ? ranks[r].sendBuf[k]
                               : reduceCombine(expected[k], ranks[r].sendBuf[k],
                                               cfg.redOp);
      }
    }
    EXPECT_EQ(ranks[cfg.rootRank].recvBuf, expected)
        << cfg.label << " Reduce output mismatch on root rank " << cfg.rootRank;
  } else if (cfg.commOp == flagcxCommOpAllGather) {
    std::vector<int64_t> expected;
    expected.reserve(cfg.recvCount);
    for (int r = 0; r < nranks; ++r) {
      expected.insert(expected.end(), ranks[r].sendBuf.begin(),
                      ranks[r].sendBuf.end());
    }
    for (int r = 0; r < nranks; ++r) {
      EXPECT_EQ(ranks[r].recvBuf, expected)
          << cfg.label << " AllGather output mismatch on rank " << r;
    }
  } else if (cfg.commOp == flagcxCommOpGather) {
    std::vector<int64_t> expected;
    expected.reserve(cfg.recvCount);
    for (int r = 0; r < nranks; ++r) {
      expected.insert(expected.end(), ranks[r].sendBuf.begin(),
                      ranks[r].sendBuf.end());
    }
    EXPECT_EQ(ranks[cfg.rootRank].recvBuf, expected)
        << cfg.label << " Gather output mismatch on root rank " << cfg.rootRank;
  } else if (cfg.commOp == flagcxCommOpScatter) {
    for (int r = 0; r < nranks; ++r) {
      std::vector<int64_t> expected(
          ranks[cfg.rootRank].sendBuf.begin() + r * cfg.recvCount,
          ranks[cfg.rootRank].sendBuf.begin() + (r + 1) * cfg.recvCount);
      EXPECT_EQ(ranks[r].recvBuf, expected)
          << cfg.label << " Scatter output mismatch on rank " << r;
    }
  } else if (cfg.commOp == flagcxCommOpBroadcast) {
    for (int r = 0; r < nranks; ++r) {
      EXPECT_EQ(ranks[r].recvBuf, ranks[cfg.rootRank].sendBuf)
          << cfg.label << " Broadcast output mismatch on rank " << r;
    }
  }

  if (outResult != nullptr) {
    outResult->plans.resize(nranks);
    outResult->recvBufs.resize(nranks);
    for (int r = 0; r < nranks; ++r) {
      outResult->plans[r] = ranks[r].plan;
      outResult->recvBufs[r] = ranks[r].recvBuf;
    }
    outResult->clusterTrace = std::move(clusterTrace);
  }
}

SimResult planAndSimulate(const SimConfig &cfg) {
  ScopedC2cEnv envGuard(cfg.algoEnv, cfg.granularityEnv);
  int nranks = 0;
  for (int s : cfg.sizes) {
    nranks += s;
  }
  const size_t totalCount = std::max(cfg.sendCount, cfg.recvCount);
  std::vector<ParsedPlan> plans;
  plans.reserve(nranks);
  for (int r = 0; r < nranks; ++r) {
    TestComm tc(r, cfg.sizes, cfg.interRanks);
    flagcxC2cPlanner planner(cfg.sendCount, cfg.recvCount, cfg.rootRank,
                             tc.get(), cfg.commOp, cfg.redOp);
    EXPECT_EQ(planner.findStrategy(), flagcxSuccess)
        << cfg.label << " findStrategy failed on rank " << r;
    plans.push_back(exportAndParse(planner, r, totalCount, cfg.label));
  }
  SimResult result;
  simulatePlansAndVerify(cfg, plans, &result);
  return result;
}

// ============================================================================
// Direct real-execute() mock-adaptor fixture with strict byte-range checking
// on every deviceMemset/deviceMemcpy and real 1-rank collective execution.
// ============================================================================
class ScopedDirectExecuteMock {
public:
  struct MemsetRecord {
    const void *base = nullptr;
    size_t byteOffset = 0;
    size_t byteLen = 0;
    bool inBounds = false;
  };
  struct ExecTraceEvent {
    std::string kind;
    int groupDepth = 0;
    bool isHetStream = false;
  };

  ScopedDirectExecuteMock() {
    active_ = this;
    savedDevice_ = deviceAdaptor;
    savedCcl_ = cclAdaptors[flagcxCCLAdaptorDevice];

    device_.deviceMalloc = [](void **ptr, size_t bytes, flagcxMemType_t,
                              flagcxStream_t) {
      void *p = std::malloc(bytes > 0 ? bytes : 1);
      if (!p) {
        return flagcxSystemError;
      }
      // Poison allocated scratch memory with 0xCD (nonzero) to detect
      // missing initialization or skipped reductions.
      if (bytes > 0) {
        std::memset(p, 0xCD, bytes);
      }
      active_->allocations_[p] = bytes;
      *ptr = p;
      return flagcxSuccess;
    };
    device_.deviceFree = [](void *ptr, flagcxMemType_t, flagcxStream_t) {
      if (ptr != nullptr) {
        active_->allocations_.erase(ptr);
        std::free(ptr);
      }
      return flagcxSuccess;
    };
    device_.deviceMemset = [](void *ptr, int value, size_t size,
                              flagcxMemType_t, flagcxStream_t stream) {
      if (size == 0) {
        return flagcxSuccess;
      }
      active_->trace_.push_back(
          {"deviceMemset", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      const auto *target = static_cast<const unsigned char *>(ptr);
      bool found = false;
      for (const auto &kv : active_->allocations_) {
        const auto *base = static_cast<const unsigned char *>(kv.first);
        if (target >= base && target < base + kv.second) {
          size_t off = static_cast<size_t>(target - base);
          bool ok = (off <= kv.second && size <= kv.second - off);
          active_->memsets_.push_back({kv.first, off, size, ok});
          EXPECT_TRUE(ok) << "OOB deviceMemset: offset=" << off
                          << " size=" << size << " cap=" << kv.second;
          if (!ok) {
            return flagcxInvalidArgument;
          }
          std::memset(ptr, value, size);
          found = true;
          break;
        }
      }
      EXPECT_TRUE(found) << "deviceMemset on unregistered pointer";
      return found ? flagcxSuccess : flagcxInvalidArgument;
    };
    device_.deviceMemcpy = [](void *dst, void *src, size_t size,
                              flagcxMemcpyType_t, flagcxStream_t stream,
                              void *) {
      if (size == 0) {
        return flagcxSuccess;
      }
      active_->trace_.push_back(
          {"deviceMemcpy", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      const auto *target = static_cast<const unsigned char *>(dst);
      bool found = false;
      for (const auto &kv : active_->allocations_) {
        const auto *base = static_cast<const unsigned char *>(kv.first);
        if (target >= base && target < base + kv.second) {
          size_t off = static_cast<size_t>(target - base);
          bool ok = (off <= kv.second && size <= kv.second - off);
          EXPECT_TRUE(ok) << "OOB deviceMemcpy dst: offset=" << off
                          << " size=" << size << " cap=" << kv.second;
          if (!ok) {
            return flagcxInvalidArgument;
          }
          found = true;
          break;
        }
      }
      EXPECT_TRUE(found) << "deviceMemcpy dst on unregistered pointer";
      if (!found) {
        return flagcxInvalidArgument;
      }
      std::memcpy(dst, src, size);
      return flagcxSuccess;
    };
    device_.streamCreate = [](flagcxStream_t *stream) {
      *stream = reinterpret_cast<flagcxStream_t>(0x2000);
      return flagcxSuccess;
    };
    device_.streamSynchronize = [](flagcxStream_t stream) {
      active_->trace_.push_back(
          {"streamSynchronize", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      return flagcxSuccess;
    };
    device_.streamDestroy = [](flagcxStream_t) { return flagcxSuccess; };

    ccl_.groupStart = []() { return flagcxSuccess; };
    ccl_.groupEnd = []() { return flagcxSuccess; };
    ccl_.reduce = [](const void *sb, void *rb, size_t count,
                     flagcxDataType_t dtype, flagcxRedOp_t, int root,
                     flagcxInnerComm_t, flagcxStream_t stream) {
      ++active_->reduceCalls_;
      active_->trace_.push_back(
          {"ccl.reduce", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      if (active_->copyOnLocalCollective_ && count > 0 && sb != rb &&
          rb != nullptr) {
        std::memcpy(rb, sb, count * getFlagcxDataTypeSize(dtype));
      }
      if (active_->expectNonNullRootRecv_ && root == active_->myHomoRank_) {
        EXPECT_NE(rb, nullptr) << "Reduce wrote through NULL root recvbuff";
      }
      return flagcxSuccess;
    };
    ccl_.allReduce = [](const void *sb, void *rb, size_t count,
                        flagcxDataType_t dtype, flagcxRedOp_t,
                        flagcxInnerComm_t, flagcxStream_t stream) {
      ++active_->allReduceCalls_;
      active_->trace_.push_back(
          {"ccl.allReduce", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      if (active_->copyOnLocalCollective_ && count > 0 && sb != rb) {
        std::memcpy(rb, sb, count * getFlagcxDataTypeSize(dtype));
      }
      return flagcxSuccess;
    };
    ccl_.reduceScatter = [](const void *sb, void *rb, size_t count,
                            flagcxDataType_t dtype, flagcxRedOp_t,
                            flagcxInnerComm_t, flagcxStream_t stream) {
      ++active_->reduceScatterCalls_;
      active_->trace_.push_back(
          {"ccl.reduceScatter", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      if (active_->copyOnLocalCollective_ && count > 0 && sb != rb) {
        std::memcpy(rb, sb, count * getFlagcxDataTypeSize(dtype));
      }
      return flagcxSuccess;
    };
    ccl_.broadcast = [](const void *, void *, size_t, flagcxDataType_t, int,
                        flagcxInnerComm_t, flagcxStream_t stream) {
      ++active_->broadcastCalls_;
      active_->trace_.push_back(
          {"ccl.broadcast", flagcxGetGroupDepth(),
           stream == reinterpret_cast<flagcxStream_t>(0x2000)});
      return flagcxSuccess;
    };

    deviceAdaptor = &device_;
    cclAdaptors[flagcxCCLAdaptorDevice] = &ccl_;
  }

  ~ScopedDirectExecuteMock() {
    deviceAdaptor = savedDevice_;
    cclAdaptors[flagcxCCLAdaptorDevice] = savedCcl_;
    active_ = nullptr;
  }

  void registerBuffer(void *ptr, size_t bytes) { allocations_[ptr] = bytes; }
  void unregisterBuffer(const void *ptr) { allocations_.erase(ptr); }
  void setCopyOnLocalCollective(bool enable) {
    copyOnLocalCollective_ = enable;
  }
  void setNonNullRootRecvCheck(int myHomoRank, bool expectNonNullRoot) {
    myHomoRank_ = myHomoRank;
    expectNonNullRootRecv_ = expectNonNullRoot;
  }
  const std::vector<MemsetRecord> &memsets() const { return memsets_; }
  const std::vector<ExecTraceEvent> &trace() const { return trace_; }
  void clearMemsets() { memsets_.clear(); }
  void clearTrace() { trace_.clear(); }
  int reduceCalls() const { return reduceCalls_; }
  int allReduceCalls() const { return allReduceCalls_; }
  int reduceScatterCalls() const { return reduceScatterCalls_; }

private:
  inline static ScopedDirectExecuteMock *active_ = nullptr;
  flagcxDeviceAdaptor device_{};
  flagcxCCLAdaptor ccl_{};
  flagcxDeviceAdaptor *savedDevice_ = nullptr;
  flagcxCCLAdaptor *savedCcl_ = nullptr;
  std::map<const void *, size_t> allocations_;
  std::vector<MemsetRecord> memsets_;
  std::vector<ExecTraceEvent> trace_;
  bool copyOnLocalCollective_ = false;
  int myHomoRank_ = -1;
  bool expectNonNullRootRecv_ = false;
  int reduceCalls_ = 0;
  int allReduceCalls_ = 0;
  int reduceScatterCalls_ = 0;
  int broadcastCalls_ = 0;
};

} // namespace

TEST(C2cPlanner, NonRootedCollectivesDoNotUnderflowClusterIds) {
  ScopedC2cEnv envGuard(nullptr);
  TestComm tc(0, {2, 2}, {{0, 1}, {2, 3}});

  {
    flagcxC2cPlanner p(16, 16, -1, tc.get(), flagcxCommOpAllReduce, flagcxSum);
    EXPECT_EQ(p.findStrategy(), flagcxSuccess);
    EXPECT_EQ(p.execute(nullptr, nullptr, flagcxFloat, -2, nullptr),
              flagcxInvalidArgument);
    EXPECT_EQ(p.execute(nullptr, nullptr, flagcxFloat, 4, nullptr),
              flagcxInvalidArgument);
  }
  {
    flagcxC2cPlanner p(16, 4, -1, tc.get(), flagcxCommOpReduceScatter,
                       flagcxSum);
    EXPECT_EQ(p.findStrategy(), flagcxSuccess);
  }
  {
    flagcxC2cPlanner p(4, 16, -1, tc.get(), flagcxCommOpAllGather,
                       flagcxRedNoOp);
    EXPECT_EQ(p.findStrategy(), flagcxSuccess);
  }
  {
    flagcxC2cPlanner p(4, 4, -1, tc.get(), flagcxCommOpAlltoAll, flagcxRedNoOp);
    EXPECT_EQ(p.findStrategy(), flagcxSuccess);
  }
  {
    flagcxC2cPlanner p(1, 1, -1, tc.get(), flagcxCommOpAlltoAllv,
                       flagcxRedNoOp);
    EXPECT_EQ(p.execute(nullptr, nullptr, flagcxFloat, -1, nullptr),
              flagcxInvalidArgument);
  }
}

TEST(C2cPlanner, DefaultSequentialAllGatherThreeClustersBoundsAndValues) {
  SimConfig cfg;
  cfg.sizes = {2, 2, 2};
  cfg.interRanks = {{0, 1}, {2, 3}, {4, 5}};
  cfg.sendCount = 4;
  cfg.recvCount = 24;
  cfg.rootRank = -1;
  cfg.commOp = flagcxCommOpAllGather;
  cfg.redOp = flagcxRedNoOp;
  cfg.algoEnv = nullptr;
  cfg.label = "seq_ag_3c";
  SimResult res = planAndSimulate(cfg);

  for (int r = 0; r < 6; ++r) {
    ASSERT_EQ(res.plans[r].postHomoSteps.size(), 1u);
    for (const auto &op : res.plans[r].postHomoSteps[0]) {
      EXPECT_EQ(op.commOp, static_cast<int>(flagcxCommOpBroadcast));
      EXPECT_EQ(op.sendType, 1);
      EXPECT_LE(op.sendOffset + op.count, 24u);
    }
  }
}

TEST(C2cPlanner, PipelinedSingleNicAllGatherRingPairingAndValues) {
  for (int nclusters : {2, 3, 4}) {
    SimConfig cfg;
    cfg.sizes.assign(nclusters, 2);
    for (int c = 0; c < nclusters; ++c) {
      cfg.interRanks.push_back({c * 2});
    }
    cfg.sendCount = 4;
    cfg.recvCount = static_cast<size_t>(nclusters * 2) * cfg.sendCount;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllGather;
    cfg.redOp = flagcxRedNoOp;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = "pipe_1nic_ag_" + std::to_string(nclusters);
    SimResult res = planAndSimulate(cfg);

    const size_t expectedHeteroSteps = static_cast<size_t>(nclusters - 1);
    const size_t expectedPostSteps = static_cast<size_t>(nclusters);
    for (int r = 0; r < nclusters * 2; ++r) {
      ASSERT_EQ(res.plans[r].heteroSteps.size(), expectedHeteroSteps);
      ASSERT_EQ(res.plans[r].postHomoSteps.size(), expectedPostSteps);
      const int cid = r / 2;
      EXPECT_EQ(res.plans[r].postHomoSteps[0][0].sendOffset,
                static_cast<size_t>(cid * 2) * cfg.sendCount);
    }
  }
}

// Regression for Finding 2: one rank per cluster ({1,1} and {1,1,1}) has
// eachNicPerRank_ == 1 and multiNic_ == 0. Constructor must pick the
// single-NIC schedule so postHomoFuncSteps_ matches the nclusters loop.
TEST(C2cPlanner, SingleRankPerClusterAllGatherTwoAndThreeClusters) {
  for (const char *algo :
       {static_cast<const char *>(nullptr), "RING_PIPELINED"}) {
    for (int nclusters : {2, 3}) {
      SimConfig cfg;
      cfg.sizes.assign(nclusters, 1);
      for (int c = 0; c < nclusters; ++c) {
        cfg.interRanks.push_back({c});
      }
      cfg.sendCount = 4;
      cfg.recvCount = static_cast<size_t>(nclusters) * cfg.sendCount;
      cfg.rootRank = -1;
      cfg.commOp = flagcxCommOpAllGather;
      cfg.redOp = flagcxRedNoOp;
      cfg.algoEnv = algo;
      cfg.label = std::string("1rpc_ag_") + (algo ? "pipe_" : "seq_") +
                  std::to_string(nclusters);
      SimResult res = planAndSimulate(cfg);

      if (algo != nullptr) {
        for (int r = 0; r < nclusters; ++r) {
          EXPECT_EQ(res.plans[r].nSeqPreSteps, 1);
          EXPECT_EQ(res.plans[r].nPipePreSteps, 0);
          EXPECT_EQ(res.plans[r].nPipePostSteps, nclusters - 1);
          EXPECT_EQ(res.plans[r].postHomoSteps.size(),
                    static_cast<size_t>(nclusters));
        }
      }
    }
  }
}

TEST(C2cPlanner, PipelinedMultiNicAllGatherBothEachNicAndGeneralMultiNic) {
  struct Case {
    std::vector<int> sizes;
    std::vector<std::vector<int>> interRanks;
    const char *tag;
  };
  const std::vector<Case> cases = {
      {{2, 2, 2}, {{0, 1}, {2, 3}, {4, 5}}, "pipe_eachnic_ag"},
      {{4, 4, 4}, {{0, 1}, {4, 5}, {8, 9}}, "pipe_multinic_ag"},
  };
  for (const auto &c : cases) {
    int nranks = 0;
    for (int s : c.sizes) {
      nranks += s;
    }
    SimConfig cfg;
    cfg.sizes = c.sizes;
    cfg.interRanks = c.interRanks;
    cfg.sendCount = 4;
    cfg.recvCount = cfg.sendCount * nranks;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllGather;
    cfg.redOp = flagcxRedNoOp;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = c.tag;
    SimResult res = planAndSimulate(cfg);
    for (int r = 0; r < nranks; ++r) {
      ASSERT_EQ(res.plans[r].heteroSteps.size(), 2u);
      ASSERT_EQ(res.plans[r].postHomoSteps.size(), 2u);
    }
  }
}

// Regression for Finding 3: non-divisible counts (e.g. 4 and 9 across 8 ranks)
// must never drop payload elements, while divisible hetero-NIC counts (8 across
// 8 ranks with 3+2 NICs => minCount == 0) still run pipelined with exact
// output.
TEST(C2cPlanner, AllReduceArbitraryCountsAndHeteroNicFullCoverageAndValues) {
  // 8 ranks with eachNicPerRank_ == 1 and general multi-NIC under
  // RING_PIPELINED for counts 1, 3, 4, 9, 10 (all non-divisible by 8).
  struct Topo {
    std::vector<int> sizes;
    std::vector<std::vector<int>> interRanks;
    const char *name;
  };
  const std::vector<Topo> topos = {
      {{4, 4}, {{0, 1, 2, 3}, {4, 5, 6, 7}}, "eachnic8"},
      {{4, 4}, {{0, 1}, {4, 5}}, "genmnic8"},
      {{4, 4}, {{0, 1, 2}, {4, 5}}, "heteronic8"},
  };

  for (const auto &t : topos) {
    for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
      for (size_t count : {1u, 3u, 4u, 9u, 10u}) {
        SimConfig cfg;
        cfg.sizes = t.sizes;
        cfg.interRanks = t.interRanks;
        cfg.sendCount = count;
        cfg.recvCount = count;
        cfg.rootRank = -1;
        cfg.commOp = flagcxCommOpAllReduce;
        cfg.redOp = redOp;
        cfg.algoEnv = "RING_PIPELINED";
        cfg.label = std::string("ar_arb_") + t.name + "_op" +
                    std::to_string(static_cast<int>(redOp)) + "_" +
                    std::to_string(count);
        planAndSimulate(cfg);
      }
    }
  }

  // Regression for zero-filled output + constant 1 (Min) and -1 (Max) on
  // 8-rank count-9 eachNicPerRank_ AllReduce: untouched reduction slots MUST
  // be initialized to the operation identity so Min returns 1 (not 0) and Max
  // returns -1 (not 0).
  for (auto [redOp, inputVal, tag] :
       std::vector<std::tuple<flagcxRedOp_t, int64_t, const char *>>{
           {flagcxMin, 1LL, "ar_count9_min_ones"},
           {flagcxMax, -1LL, "ar_count9_max_negones"},
       }) {
    for (bool inPlace : {false, true}) {
      SimConfig cfg;
      cfg.sizes = {4, 4};
      cfg.interRanks = {{0, 1, 2, 3}, {4, 5, 6, 7}};
      cfg.sendCount = 9;
      cfg.recvCount = 9;
      cfg.rootRank = -1;
      cfg.commOp = flagcxCommOpAllReduce;
      cfg.redOp = redOp;
      cfg.algoEnv = "RING_PIPELINED";
      cfg.inPlace = inPlace;
      cfg.useCustomInput = true;
      cfg.customInputVal = inputVal;
      cfg.zeroInitRecv = true;
      cfg.label = std::string(tag) + (inPlace ? "_inplace" : "");
      SimResult res = planAndSimulate(cfg);
      for (int r = 0; r < 8; ++r) {
        EXPECT_EQ(res.recvBufs[r], std::vector<int64_t>(9, inputVal))
            << cfg.label << " rank=" << r;
      }
    }
  }

  // Non-divisible Reduce with eachNicPerRank_ == 1 (count = 9 across 4 NICs)
  // with NULL recvbuff on every non-root rank across Sum, Min, and Max.
  for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
    SimConfig cfg;
    cfg.sizes = {4, 4};
    cfg.interRanks = {{0, 1, 2, 3}, {4, 5, 6, 7}};
    cfg.sendCount = 9;
    cfg.recvCount = 9;
    cfg.rootRank = 5;
    cfg.commOp = flagcxCommOpReduce;
    cfg.redOp = redOp;
    cfg.algoEnv = nullptr;
    cfg.nullNonRootRecv = true;
    cfg.label = "reduce_eachnic_9_op" + std::to_string(static_cast<int>(redOp));
    planAndSimulate(cfg);
  }

  // Divisible count = 8 on hetero-NIC {4,4} {{0,1,2},{4,5}} (lcm = 6 >
  // clusterData = 4 => minCount == 0) stays in RING_PIPELINED AND produces
  // exact outputs on all 8 ranks.
  {
    SimConfig cfg;
    cfg.sizes = {4, 4};
    cfg.interRanks = {{0, 1, 2}, {4, 5}};
    cfg.sendCount = 8;
    cfg.recvCount = 8;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = "pipe_heteronic_ar_8";
    SimResult res = planAndSimulate(cfg);
    for (int r = 0; r < 8; ++r) {
      EXPECT_EQ(res.plans[r].nPipePostSteps, 1) << "rank=" << r;
    }
  }
}

TEST(C2cPlanner, PipelinedAllReduceRemainderCoversExactTailAndValues) {
  struct Case {
    std::vector<int> sizes;
    std::vector<std::vector<int>> interRanks;
    size_t totalCount;
    const char *tag;
  };
  const std::vector<Case> cases = {
      {{3, 3}, {{0, 1}, {3, 4}}, 6, "pipe_ar_rem_6"},
      {{5, 5}, {{0, 1, 2}, {5, 6}}, 30, "pipe_ar_rem_30"},
  };

  for (const auto &c : cases) {
    SimConfig cfg;
    cfg.sizes = c.sizes;
    cfg.interRanks = c.interRanks;
    cfg.sendCount = c.totalCount;
    cfg.recvCount = c.totalCount;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = c.tag;
    planAndSimulate(cfg);
  }
}

// Regression for Findings 1 & 5:
// - Non-inter-ranks (2, 6, 10) must have in-bounds refreshFunc covering ONLY
//   their local cluster slice [localStart, localStart + 24), never [24, 96) or
//   [48, 120), verified BOTH in multi-rank simulation AND direct execute()
//   (including legacy buffType == -1 XML).
// - General multi-NIC 3-cluster AllReduce & ReduceScatter must reduce the local
//   slice AFTER all remote receives arrive (at homoInter[nPipePreSteps_]) with
//   zero userStream/hetStream race and exact contributions from all 3 clusters.
TEST(C2cPlanner,
     PipelinedThreeClusterMultiNicRefreshBoundsReductionOrderAndValues) {
  const std::vector<int> sizes = {4, 4, 4};
  const std::vector<std::vector<int>> interRanks = {
      {0, 1, 3}, {4, 5, 7}, {8, 9, 11}};
  const std::set<int> validInterRanks = {0, 1, 3, 4, 5, 7, 8, 9, 11};
  const std::vector<int> allInterRanks(validInterRanks.begin(),
                                       validInterRanks.end());

  // 1. Out-of-place & in-place 72-element AllReduce, plus uneven 24-element
  // AllReduce (clusterData=8, myRes=2), plus 72-element ReduceScatter.
  for (bool inPlace : {false, true}) {
    SimConfig cfg;
    cfg.sizes = sizes;
    cfg.interRanks = interRanks;
    cfg.sendCount = 72;
    cfg.recvCount = 72;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.inPlace = inPlace;
    cfg.label = inPlace ? "pipe_ar_3c_72_inplace" : "pipe_ar_3c_72";
    SimResult res = planAndSimulate(cfg);

    verifyHeteroStepSymmetry(res.plans, allInterRanks,
                             res.plans[0].heteroSteps.size(), cfg.label);

    for (int r = 0; r < 12; ++r) {
      const size_t cid = static_cast<size_t>(r / 4);
      const size_t expectedStart = cid * 24u;
      const auto &rf = res.plans[r].refreshFunc;
      EXPECT_EQ(rf.buffType, 1) << "rank=" << r;
      EXPECT_EQ(rf.start, expectedStart) << "rank=" << r;
      EXPECT_EQ(rf.totalCount, 24u) << "rank=" << r;
      EXPECT_LE(rf.start + rf.totalCount, 72u) << "rank=" << r;
      EXPECT_LE(rf.offset + rf.count, rf.totalCount) << "rank=" << r;
      if (validInterRanks.count(r) == 0) {
        EXPECT_EQ(rf.offset, 0u) << "non-inter-rank=" << r;
        EXPECT_EQ(rf.count, 0u) << "non-inter-rank=" << r;
      }

      // Reduction on homoInterComm must be at step nPipePreSteps_ (1), NOT
      // step 0, and must cover only the local 24-element slice.
      ASSERT_EQ(res.plans[r].homoInterSteps.size(), 4u);
      EXPECT_TRUE(res.plans[r].homoInterSteps[0].empty()) << "rank=" << r;
      ASSERT_EQ(res.plans[r].homoInterSteps[1].size(), 1u) << "rank=" << r;
      EXPECT_EQ(res.plans[r].homoInterSteps[1][0].commOp,
                static_cast<int>(flagcxCommOpAllReduce));
      EXPECT_EQ(res.plans[r].homoInterSteps[1][0].sendOffset, expectedStart);
      EXPECT_EQ(res.plans[r].homoInterSteps[1][0].recvOffset, expectedStart);
      EXPECT_EQ(res.plans[r].homoInterSteps[1][0].count, 24u);
    }
  }

  // Uneven clusterData=8 across 3 inter-ranks (myCount=2, myRes=2).
  {
    SimConfig cfg;
    cfg.sizes = sizes;
    cfg.interRanks = interRanks;
    cfg.sendCount = 24;
    cfg.recvCount = 24;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = "pipe_ar_3c_24_uneven";
    planAndSimulate(cfg);
  }

  // 3-cluster general multi-NIC pipelined ReduceScatter (72 -> 6 per rank).
  {
    SimConfig cfg;
    cfg.sizes = sizes;
    cfg.interRanks = interRanks;
    cfg.sendCount = 72;
    cfg.recvCount = 6;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpReduceScatter;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = "pipe_rs_3c_72";
    SimResult res = planAndSimulate(cfg);
    for (int r = 0; r < 12; ++r) {
      const size_t expectedStart = static_cast<size_t>(r / 4) * 24u;
      EXPECT_EQ(res.plans[r].refreshFunc.buffType, 2);
      EXPECT_EQ(res.plans[r].refreshFunc.start, expectedStart);
      EXPECT_EQ(res.plans[r].refreshFunc.totalCount, 24u);
    }
  }

  // 3-cluster eachNicPerRank_ pipelined AllReduce & ReduceScatter (verifies
  // hetStream refreshFunc_ ordering without racing userStream preHomo).
  {
    SimConfig cfg;
    cfg.sizes = {3, 3, 3};
    cfg.interRanks = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};
    cfg.sendCount = 27;
    cfg.recvCount = 27;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = "RING_PIPELINED";
    cfg.label = "pipe_ar_3c_eachnic";
    planAndSimulate(cfg);

    cfg.recvCount = 3;
    cfg.commOp = flagcxCommOpReduceScatter;
    cfg.label = "pipe_rs_3c_eachnic";
    planAndSimulate(cfg);
  }

  // 3-cluster sequential AllReduce (out-of-place & in-place) & ReduceScatter:
  // verifies refreshFunc_ bounding-interval prevents size_t underflow and
  // preHomo Reduce deduplication prevents duplicate in-place reductions.
  for (bool inPlace : {false, true}) {
    SimConfig cfg;
    cfg.sizes = sizes;
    cfg.interRanks = interRanks;
    cfg.sendCount = 72;
    cfg.recvCount = 72;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = nullptr;
    cfg.inPlace = inPlace;
    cfg.label = inPlace ? "seq_ar_3c_inplace" : "seq_ar_3c";
    planAndSimulate(cfg);
  }
  {
    SimConfig cfg;
    cfg.sizes = sizes;
    cfg.interRanks = interRanks;
    cfg.sendCount = 72;
    cfg.recvCount = 6;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpReduceScatter;
    cfg.redOp = flagcxSum;
    cfg.algoEnv = nullptr;
    cfg.label = "seq_rs_3c";
    planAndSimulate(cfg);
  }

  // Direct execute() on non-inter-ranks 2, 6, 10: verify actual deviceMemset
  // byte ranges stay strictly within [localStart, localStart + 24) on BOTH
  // fresh findStrategy() and legacy buffType == -1 imported XML.
  for (int nonInterRank : {2, 6, 10}) {
    ScopedC2cEnv envGuard("RING_PIPELINED");
    ScopedDirectExecuteMock mock;
    TestComm tc(nonInterRank, sizes, interRanks);
    std::vector<float> sendBuf(72, 1.0f);
    std::vector<float> recvBuf(72, 42.0f);
    mock.registerBuffer(sendBuf.data(), sendBuf.size() * sizeof(float));
    mock.registerBuffer(recvBuf.data(), recvBuf.size() * sizeof(float));

    flagcxC2cPlanner planner(72, 72, -1, tc.get(), flagcxCommOpAllReduce,
                             flagcxSum);
    ASSERT_EQ(planner.execute(sendBuf.data(), recvBuf.data(), flagcxFloat, -1,
                              nullptr),
              flagcxSuccess);

    const size_t expectedByteStart =
        static_cast<size_t>(nonInterRank / 4) * 24u * sizeof(float);
    const size_t expectedByteLen = 24u * sizeof(float);
    ASSERT_FALSE(mock.memsets().empty())
        << "Expected refresh memset on rank " << nonInterRank;
    for (const auto &rec : mock.memsets()) {
      EXPECT_TRUE(rec.inBounds);
      EXPECT_EQ(rec.base, recvBuf.data());
      EXPECT_EQ(rec.byteOffset, expectedByteStart) << "rank=" << nonInterRank;
      EXPECT_EQ(rec.byteLen, expectedByteLen) << "rank=" << nonInterRank;
    }

    // Now test legacy XML containing buffType=-1, start=0, totalCount=72.
    std::ostringstream prefix;
    prefix << "/tmp/flagcx_c2c_legacy_rf_" << getpid() << "_" << nonInterRank;
    std::string xmlPath =
        prefix.str() + "_" + std::to_string(nonInterRank) + ".xml";
    ScopedFileRemover cleanup(xmlPath);
    ASSERT_EQ(planner.exportXml(prefix.str().c_str()), flagcxSuccess);

    std::ifstream in(xmlPath);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string content = ss.str();
    in.close();
    size_t rfBegin = content.find("<RefreshFunc>");
    size_t rfEnd = content.find("</RefreshFunc>");
    ASSERT_NE(rfBegin, std::string::npos);
    ASSERT_NE(rfEnd, std::string::npos);
    std::string legacyRf = "<RefreshFunc>\n"
                           "    <buffType>-1</buffType>\n"
                           "    <start>0</start>\n"
                           "    <offset>0</offset>\n"
                           "    <count>0</count>\n"
                           "    <totalCount>36</totalCount>\n"
                           "    <redOp>0</redOp>\n"
                           "  ";
    content.replace(rfBegin, rfEnd - rfBegin, legacyRf);
    // Replace nChunks with 36 so totalCount=36 chunks == 72 elements.
    size_t ncBegin = content.find("<nChunks>");
    size_t ncEnd = content.find("</nChunks>");
    ASSERT_NE(ncBegin, std::string::npos);
    ASSERT_NE(ncEnd, std::string::npos);
    // Re-read actual nChunks so legacy totalCount equals full nChunks.
    size_t actualChunks =
        parseTagSize(content.substr(ncBegin, ncEnd - ncBegin + 10), "nChunks");
    size_t tcPos = content.find("<totalCount>36</totalCount>", rfBegin);
    ASSERT_NE(tcPos, std::string::npos);
    content.replace(tcPos, strlen("<totalCount>36</totalCount>"),
                    "<totalCount>" + std::to_string(actualChunks) +
                        "</totalCount>");
    std::ofstream out(xmlPath, std::ios::trunc);
    out << content;
    out.close();

    mock.clearMemsets();
    ScopedEnvVar algoXml("FLAGCX_C2C_ALGO", "XML_INPUT");
    ScopedEnvVar importPrefix("FLAGCX_C2C_ALGO_IMPORT_PREFIX",
                              prefix.str().c_str());
    flagcxC2cPlanner legacyPlanner(72, 72, -1, tc.get(), flagcxCommOpAllReduce,
                                   flagcxSum);
    ASSERT_EQ(legacyPlanner.execute(sendBuf.data(), recvBuf.data(), flagcxFloat,
                                    -1, nullptr),
              flagcxSuccess);
    ASSERT_FALSE(mock.memsets().empty());
    for (const auto &rec : mock.memsets()) {
      EXPECT_TRUE(rec.inBounds);
      EXPECT_EQ(rec.base, recvBuf.data());
      EXPECT_EQ(rec.byteOffset, expectedByteStart)
          << "legacy XML rank=" << nonInterRank;
      EXPECT_EQ(rec.byteLen, expectedByteLen)
          << "legacy XML rank=" << nonInterRank;
    }

    // Verify XML_INPUT 3-cluster pipelined ReduceScatter runs BOTH initial
    // refresh and post-homoInter refresh (preventing nInterRanks*expected
    // inflation on postHomo ReduceScatter).
    {
      ScopedC2cEnv pipeEnv("RING_PIPELINED");
      std::ostringstream rsPrefix;
      rsPrefix << "/tmp/flagcx_c2c_pipe_rs_xml_" << getpid() << "_"
               << nonInterRank;
      std::string rsXml =
          rsPrefix.str() + "_" + std::to_string(nonInterRank) + ".xml";
      ScopedFileRemover rmRs(rsXml);

      flagcxC2cPlanner rsExporter(72, 6, -1, tc.get(),
                                  flagcxCommOpReduceScatter, flagcxSum);
      ASSERT_EQ(rsExporter.findStrategy(), flagcxSuccess);
      ASSERT_EQ(rsExporter.exportXml(rsPrefix.str().c_str()), flagcxSuccess);

      mock.clearMemsets();
      std::vector<float> rsRecv(6, 99.0f);
      mock.registerBuffer(rsRecv.data(), rsRecv.size() * sizeof(float));
      ScopedEnvVar rsAlgo("FLAGCX_C2C_ALGO", "XML_INPUT");
      ScopedEnvVar rsImport("FLAGCX_C2C_ALGO_IMPORT_PREFIX",
                            rsPrefix.str().c_str());
      flagcxC2cPlanner rsImporter(72, 6, -1, tc.get(),
                                  flagcxCommOpReduceScatter, flagcxSum);
      ASSERT_EQ(rsImporter.execute(sendBuf.data(), rsRecv.data(), flagcxFloat,
                                   -1, nullptr),
                flagcxSuccess);
      EXPECT_EQ(mock.memsets().size(), 2u)
          << "XML_INPUT pipelined ReduceScatter must run both initial and "
             "post-homoInter refresh on rank "
          << nonInterRank;
      for (const auto &rec : mock.memsets()) {
        EXPECT_TRUE(rec.inBounds);
        EXPECT_EQ(rec.byteOffset, expectedByteStart);
        EXPECT_EQ(rec.byteLen, expectedByteLen);
      }
    }
  }
}

// Regression for Finding 4: 3-cluster Gather (sequential AND pipelined) must
// assign distinct scratch offsets per remote cluster so cluster 2 never
// overwrites cluster 1 and distinct rank values reach exact output slots.
TEST(C2cPlanner, ScatterAndGatherThreeClustersDistinctScratchOffsetsAndValues) {
  for (const char *algo :
       {static_cast<const char *>(nullptr), "RING_PIPELINED"}) {
    for (int rootRank : {0, 2}) {
      {
        SimConfig cfg;
        cfg.sizes = {2, 2, 2};
        cfg.interRanks = {{0, 1}, {2, 3}, {4, 5}};
        cfg.sendCount = 24;
        cfg.recvCount = 4;
        cfg.rootRank = rootRank;
        cfg.commOp = flagcxCommOpScatter;
        cfg.redOp = flagcxRedNoOp;
        cfg.algoEnv = algo;
        cfg.label = std::string("scatter_3c_r") + std::to_string(rootRank) +
                    "_" + (algo ? "pipe" : "seq");
        planAndSimulate(cfg);
      }
      {
        SimConfig cfg;
        cfg.sizes = {2, 2, 2};
        cfg.interRanks = {{0, 1}, {2, 3}, {4, 5}};
        cfg.sendCount = 4;
        cfg.recvCount = 24;
        cfg.rootRank = rootRank;
        cfg.commOp = flagcxCommOpGather;
        cfg.redOp = flagcxRedNoOp;
        cfg.algoEnv = algo;
        cfg.label = std::string("gather_3c_r") + std::to_string(rootRank) +
                    "_" + (algo ? "pipe" : "seq");
        SimResult res = planAndSimulate(cfg);

        // Verify distinct scratch receive offsets on root rank.
        std::set<size_t> recvOffsets;
        for (const auto &step : res.plans[rootRank].heteroSteps) {
          for (const auto &hf : step) {
            for (const auto &op : hf.p2pOps) {
              EXPECT_EQ(op.isRecv, 1);
              recvOffsets.insert(op.offset);
            }
          }
        }
        EXPECT_EQ(recvOffsets.size(), 2u);
      }
    }
  }
}

// Regression for Finding 6: importXml must reject smaller, non-divisible, and
// incompatible zero-count plans BEFORE constructing operations, while allowing
// exact and scaled divisible imports.
TEST(C2cPlanner, ImportXmlRejectsIncompatibleChunkCountsAndValidatesZeroCount) {
  ScopedC2cEnv envGuard(nullptr);
  const std::vector<int> sizes = {2, 2};
  const std::vector<std::vector<int>> interRanks = {{0, 1}, {2, 3}};

  // Export 4-rank sequential AllGather with sendCount = 4 (totalCount = 16,
  // nChunks = 16).
  std::ostringstream prefix;
  prefix << "/tmp/flagcx_c2c_import_ut_" << getpid();
  std::vector<ScopedFileRemover> removers;
  for (int r = 0; r < 4; ++r) {
    removers.emplace_back(prefix.str() + "_" + std::to_string(r) + ".xml");
    TestComm tc(r, sizes, interRanks);
    flagcxC2cPlanner exporter(4, 16, -1, tc.get(), flagcxCommOpAllGather,
                              flagcxRedNoOp);
    ASSERT_EQ(exporter.findStrategy(), flagcxSuccess);
    ASSERT_EQ(exporter.exportXml(prefix.str().c_str()), flagcxSuccess);
  }

  // 1. Smaller buffer (sendCount = 2 => totalCount = 8 < nChunks = 16): REJECT.
  {
    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner importer(2, 8, -1, tc.get(), flagcxCommOpAllGather,
                              flagcxRedNoOp);
    EXPECT_EQ(importer.importXml(prefix.str().c_str()), flagcxInvalidArgument);
  }

  // 2. Non-divisible larger buffer (sendCount = 6 => totalCount = 24,
  // 24 % 16 != 0): REJECT.
  {
    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner importer(6, 24, -1, tc.get(), flagcxCommOpAllGather,
                              flagcxRedNoOp);
    EXPECT_EQ(importer.importXml(prefix.str().c_str()), flagcxInvalidArgument);
  }

  // 3. Zero-count planner importing non-zero plan (totalCount = 0,
  // nChunks = 16): REJECT.
  {
    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner importer(0, 0, -1, tc.get(), flagcxCommOpAllGather,
                              flagcxRedNoOp);
    EXPECT_EQ(importer.importXml(prefix.str().c_str()), flagcxInvalidArgument);
  }

  // 4. Exact (sendCount = 4, totalCount = 16) and scaled divisible
  // (sendCount = 8, totalCount = 32): SUCCEED and produce exact outputs.
  for (size_t sc : {4u, 8u}) {
    const size_t tcCount = sc * 4u;
    std::vector<ParsedPlan> importedPlans;
    for (int r = 0; r < 4; ++r) {
      TestComm tc(r, sizes, interRanks);
      flagcxC2cPlanner importer(sc, tcCount, -1, tc.get(),
                                flagcxCommOpAllGather, flagcxRedNoOp);
      ASSERT_EQ(importer.importXml(prefix.str().c_str()), flagcxSuccess);
      importedPlans.push_back(exportAndParse(
          importer, r, tcCount, "imported_ag_" + std::to_string(sc)));
    }
    SimConfig cfg;
    cfg.sizes = sizes;
    cfg.interRanks = interRanks;
    cfg.sendCount = sc;
    cfg.recvCount = tcCount;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllGather;
    cfg.redOp = flagcxRedNoOp;
    cfg.algoEnv = nullptr;
    cfg.label = "imported_ag_sim_" + std::to_string(sc);
    simulatePlansAndVerify(cfg, importedPlans);
  }

  // 5. Zero-count export (nChunks = 0): importing with totalCount = 0 succeeds,
  // importing with totalCount > 0 is rejected.
  {
    std::ostringstream zeroPrefix;
    zeroPrefix << "/tmp/flagcx_c2c_import_zero_" << getpid();
    ScopedFileRemover rmZero(zeroPrefix.str() + "_0.xml");
    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner zeroExp(0, 0, -1, tc.get(), flagcxCommOpAllGather,
                             flagcxRedNoOp);
    ASSERT_EQ(zeroExp.findStrategy(), flagcxSuccess);
    ASSERT_EQ(zeroExp.exportXml(zeroPrefix.str().c_str()), flagcxSuccess);

    flagcxC2cPlanner zeroImp(0, 0, -1, tc.get(), flagcxCommOpAllGather,
                             flagcxRedNoOp);
    EXPECT_EQ(zeroImp.importXml(zeroPrefix.str().c_str()), flagcxSuccess);

    flagcxC2cPlanner nonZeroImp(4, 16, -1, tc.get(), flagcxCommOpAllGather,
                                flagcxRedNoOp);
    EXPECT_EQ(nonZeroImp.importXml(zeroPrefix.str().c_str()),
              flagcxInvalidArgument);
  }

  // 6. Malformed XML cases: negative step count, OOB RefreshFunc, mismatched
  // step counts must all return flagcxInvalidArgument.
  const std::vector<std::pair<const char *, const char *>> malformedCases = {
      {"neg_step",
       "<FlagcxC2cPlanner>\n  <nChunks>4</nChunks>\n"
       "  <nSeqPreSteps>-1</nSeqPreSteps>\n  <nPipePreSteps>0</nPipePreSteps>\n"
       "  <nSeqInterSteps>1</nSeqInterSteps>\n  "
       "<nPipePostSteps>0</nPipePostSteps>\n"
       "  <nSeqPostSteps>1</nSeqPostSteps>\n"
       "  <RefreshFunc>\n    <buffType>1</buffType>\n    <start>0</start>\n"
       "    <offset>0</offset>\n    <count>4</count>\n    "
       "<totalCount>4</totalCount>\n"
       "    <redOp>0</redOp>\n  </RefreshFunc>\n</FlagcxC2cPlanner>\n"},
      {"oob_refresh",
       "<FlagcxC2cPlanner>\n  <nChunks>4</nChunks>\n"
       "  <nSeqPreSteps>1</nSeqPreSteps>\n  <nPipePreSteps>0</nPipePreSteps>\n"
       "  <nSeqInterSteps>1</nSeqInterSteps>\n  "
       "<nPipePostSteps>0</nPipePostSteps>\n"
       "  <nSeqPostSteps>1</nSeqPostSteps>\n"
       "  <RefreshFunc>\n    <buffType>1</buffType>\n    <start>2</start>\n"
       "    <offset>0</offset>\n    <count>0</count>\n    "
       "<totalCount>4</totalCount>\n"
       "    <redOp>0</redOp>\n  </RefreshFunc>\n</FlagcxC2cPlanner>\n"},
      {"step_mismatch",
       "<FlagcxC2cPlanner>\n  <nChunks>4</nChunks>\n"
       "  <nSeqPreSteps>2</nSeqPreSteps>\n  <nPipePreSteps>0</nPipePreSteps>\n"
       "  <nSeqInterSteps>1</nSeqInterSteps>\n  "
       "<nPipePostSteps>0</nPipePostSteps>\n"
       "  <nSeqPostSteps>1</nSeqPostSteps>\n"
       "  <RefreshFunc>\n    <buffType>1</buffType>\n    <start>0</start>\n"
       "    <offset>0</offset>\n    <count>4</count>\n    "
       "<totalCount>4</totalCount>\n"
       "    <redOp>0</redOp>\n  </RefreshFunc>\n"
       "  <PreHomoFuncSteps>\n    <Step/>\n  </PreHomoFuncSteps>\n"
       "  <HeteroFuncSteps>\n    <Step/>\n  </HeteroFuncSteps>\n"
       "  <HomoInterFuncSteps>\n    <Step/>\n  </HomoInterFuncSteps>\n"
       "  <PostHomoFuncSteps>\n    <Step/>\n  </PostHomoFuncSteps>\n"
       "</FlagcxC2cPlanner>\n"},
  };
  for (const auto &mc : malformedCases) {
    std::ostringstream badPrefix;
    badPrefix << "/tmp/flagcx_c2c_bad_" << getpid() << "_" << mc.first;
    std::string badPath = badPrefix.str() + "_0.xml";
    ScopedFileRemover rmBad(badPath);
    std::ofstream out(badPath, std::ios::trunc);
    out << mc.second;
    out.close();

    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner imp(4, 16, -1, tc.get(), flagcxCommOpAllGather,
                         flagcxRedNoOp);
    EXPECT_EQ(imp.importXml(badPrefix.str().c_str()), flagcxInvalidArgument)
        << "Expected rejection for malformed case " << mc.first;
  }
}

// Regression for Finding 7: 1-cluster ({1} and {4}) ReduceScatter, AllReduce,
// and Reduce must produce exact nonzero outputs on distinct input and output
// buffers (never zeroing input via empty-list refresh).
TEST(C2cPlanner, SingleClusterReductionsPreserveInputAndProduceExactOutputs) {
  for (const char *algo :
       {static_cast<const char *>(nullptr), "RING_PIPELINED"}) {
    // 1. Multi-rank simulation across {1} and {4} topologies (single-NIC,
    // general multi-NIC, eachNicPerRank) and Sum/Max/Min.
    struct SingleTopo {
      std::vector<int> sizes;
      std::vector<std::vector<int>> interRanks;
      const char *name;
    };
    const std::vector<SingleTopo> topos = {
        {{1}, {{0}}, "1r"},
        {{4}, {{0}}, "4r_1nic"},
        {{4}, {{0, 1}}, "4r_2nic"},
        {{4}, {{0, 1, 2, 3}}, "4r_4nic"},
    };
    for (const auto &t : topos) {
      const size_t n = static_cast<size_t>(t.sizes[0]);
      for (flagcxRedOp_t redOp : {flagcxSum, flagcxMax, flagcxMin}) {
        for (auto op : {flagcxCommOpReduceScatter, flagcxCommOpAllReduce,
                        flagcxCommOpReduce}) {
          SimConfig cfg;
          cfg.sizes = t.sizes;
          cfg.interRanks = t.interRanks;
          cfg.sendCount = 4 * n;
          cfg.recvCount = (op == flagcxCommOpReduceScatter) ? 4u : (4 * n);
          cfg.rootRank = (op == flagcxCommOpReduce) ? (n > 2 ? 2 : 0) : -1;
          cfg.commOp = op;
          cfg.redOp = redOp;
          cfg.algoEnv = algo;
          cfg.label = std::string("sc_") + t.name + "_" +
                      std::to_string(static_cast<int>(op)) + "_" +
                      std::to_string(static_cast<int>(redOp));
          planAndSimulate(cfg);
        }
      }
    }

    // 2. Direct real planner.execute() on 1-rank communicator with distinct
    // nonzero sendbuff and poisoned recvbuff across Sum/Max/Min.
    for (flagcxRedOp_t redOp : {flagcxSum, flagcxMax, flagcxMin}) {
      for (auto op : {flagcxCommOpReduceScatter, flagcxCommOpAllReduce,
                      flagcxCommOpReduce}) {
        ScopedC2cEnv envGuard(algo);
        ScopedDirectExecuteMock mock;
        mock.setCopyOnLocalCollective(true);
        TestComm tc(0, {1}, {{0}});

        std::vector<int32_t> sendBuf = {11, 22, 33, 44};
        std::vector<int32_t> recvBuf = {-99, -99, -99, -99};
        mock.registerBuffer(sendBuf.data(), sendBuf.size() * sizeof(int32_t));
        mock.registerBuffer(recvBuf.data(), recvBuf.size() * sizeof(int32_t));

        int root = (op == flagcxCommOpReduce) ? 0 : -1;
        flagcxC2cPlanner planner(4, 4, root, tc.get(), op, redOp);
        ASSERT_EQ(planner.execute(sendBuf.data(), recvBuf.data(), flagcxInt32,
                                  root, nullptr),
                  flagcxSuccess);
        EXPECT_EQ(recvBuf, sendBuf)
            << "1-rank direct execute failed for op=" << op
            << " redOp=" << redOp << " algo=" << (algo ? algo : "SEQ");
        // Verify no refresh memset ever zeroed send/recv/scratch buffers.
        EXPECT_TRUE(mock.memsets().empty())
            << "Unexpected refresh memset in 1-cluster reduction";
      }
    }

    // 3. Non-reduction 1-cluster ops remain safe.
    ScopedC2cEnv envGuard(algo);
    TestComm tc(0, {1}, {{0}});
    for (auto op :
         {flagcxCommOpAllGather, flagcxCommOpBroadcast, flagcxCommOpScatter,
          flagcxCommOpGather, flagcxCommOpAlltoAll}) {
      int root = (op == flagcxCommOpBroadcast || op == flagcxCommOpScatter ||
                  op == flagcxCommOpGather)
                     ? 0
                     : -1;
      flagcxC2cPlanner planner(4, 4, root, tc.get(), op, flagcxRedNoOp);
      EXPECT_EQ(planner.findStrategy(), flagcxSuccess)
          << "Failed for op=" << op << " algo=" << (algo ? algo : "SEQ");
    }
  }
}

// Regression: Unequal cluster sizes ({2, 3} with inter-ranks {{0, 1}, {2, 3,
// 4}} and {2, 3, 4} with {{0, 1}, {2, 3, 4}, {5, 6, 7, 8}}) force single-NIC
// AllGather. Only clusterInterRankList_[clusterId_][0] may post hetero P2P
// ops so every send/recv pairs cleanly in both sequential and pipelined modes.
TEST(C2cPlanner, UnequalClusterSingleNicAllGatherPairingAndValues) {
  struct Topo {
    std::vector<int> sizes;
    std::vector<std::vector<int>> interRanks;
    const char *name;
  };
  const std::vector<Topo> topos = {
      {{2, 3}, {{0, 1}, {2, 3, 4}}, "unequal_2_3"},
      {{2, 3, 4}, {{0, 1}, {2, 3, 4}, {5, 6, 7, 8}}, "unequal_2_3_4"},
  };
  for (const auto &t : topos) {
    int nranks = 0;
    for (int s : t.sizes) {
      nranks += s;
    }
    std::set<int> reps;
    for (const auto &ir : t.interRanks) {
      reps.insert(ir[0]);
    }
    std::vector<int> allRanks;
    for (int r = 0; r < nranks; ++r) {
      allRanks.push_back(r);
    }
    for (const char *algo :
         {static_cast<const char *>(nullptr), "RING_PIPELINED"}) {
      for (const char *gran : {"COARSE", "FINE"}) {
        SimConfig cfg;
        cfg.sizes = t.sizes;
        cfg.interRanks = t.interRanks;
        cfg.sendCount = 4;
        cfg.recvCount = static_cast<size_t>(nranks) * 4u;
        cfg.rootRank = -1;
        cfg.commOp = flagcxCommOpAllGather;
        cfg.redOp = flagcxRedNoOp;
        cfg.algoEnv = algo;
        cfg.granularityEnv = gran;
        cfg.label =
            std::string(t.name) + "_" + (algo ? "pipe_" : "seq_") + gran;
        SimResult res = planAndSimulate(cfg);
        ASSERT_EQ(res.plans.size(), static_cast<size_t>(nranks));
        // confirm non-representative inter-ranks (e.g. 1, 3, 4) emit 0 P2P ops.
        verifyHeteroStepSymmetry(res.plans, allRanks,
                                 res.plans[0].heteroSteps.size(), cfg.label);
        for (int r = 0; r < nranks; ++r) {
          size_t totalOps = 0;
          for (const auto &step : res.plans[r].heteroSteps) {
            for (const auto &hf : step) {
              totalOps += hf.p2pOps.size();
            }
          }
          if (reps.count(r) == 0) {
            EXPECT_EQ(totalOps, 0u)
                << cfg.label << " non-rep rank=" << r
                << " must not post single-NIC AllGather P2P ops";
          } else {
            EXPECT_GT(totalOps, 0u)
                << cfg.label << " rep rank=" << r
                << " must post single-NIC AllGather P2P ops";
          }
        }
      }
    }
  }
}

// Regression: flagcxReduce permits recvbuff == nullptr on every non-root rank
// (flagcx.h). Multi-cluster Reduce (eachNicPerRank_, general multi-NIC, and
// single-NIC) must stage intermediate results in scratch on non-root ranks,
// use scratch for refresh and P2P, and direct only the final root-cluster
// reduction to recvbuff on the global root.
TEST(C2cPlanner, ReduceWithNullNonRootRecvBuffStagesInScratch) {
  struct Topo {
    std::vector<int> sizes;
    std::vector<std::vector<int>> interRanks;
    size_t count;
    int rootRank;
    const char *name;
  };
  const std::vector<Topo> topos = {
      {{4, 4}, {{0, 1, 2, 3}, {4, 5, 6, 7}}, 9, 5, "eachnic_count9_r5"},
      {{4, 4}, {{0, 1, 2, 3}, {4, 5, 6, 7}}, 8, 5, "eachnic_count8_r5"},
      {{4, 4}, {{0, 1}, {4, 5}}, 9, 6, "genmnic_count9_r6"},
      {{2, 2}, {{0}, {2}}, 5, 3, "singlenic_count5_r3"},
      {{3, 3, 3}, {{0}, {3}, {6}}, 5, 8, "singlenic_3c_count5_r8"},
      {{4}, {{0, 1, 2, 3}}, 9, 2, "singlecluster_count9_r2"},
  };
  for (const auto &t : topos) {
    for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
      SimConfig cfg;
      cfg.sizes = t.sizes;
      cfg.interRanks = t.interRanks;
      cfg.sendCount = t.count;
      cfg.recvCount = t.count;
      cfg.rootRank = t.rootRank;
      cfg.commOp = flagcxCommOpReduce;
      cfg.redOp = redOp;
      cfg.algoEnv = nullptr;
      cfg.nullNonRootRecv = true;
      cfg.label = std::string("reduce_null_nonroot_") + t.name + "_op" +
                  std::to_string(static_cast<int>(redOp));
      SimResult res = planAndSimulate(cfg);
      if (t.sizes.size() > 1) {
        int nranks = 0;
        for (int s : t.sizes) {
          nranks += s;
        }
        ASSERT_EQ(res.plans.size(), static_cast<size_t>(nranks));
        for (int r = 0; r < nranks; ++r) {
          EXPECT_EQ(res.plans[r].refreshFunc.buffType, 2)
              << cfg.label << " rank=" << r;
          for (const auto &op : res.plans[r].preHomoSteps[0]) {
            EXPECT_EQ(op.recvType, 2) << cfg.label << " rank=" << r;
          }
          if (!res.plans[r].homoInterSteps[0].empty() &&
              res.plans[r].homoInterSteps[0][0].commOp ==
                  static_cast<int>(flagcxCommOpReduce)) {
            EXPECT_EQ(res.plans[r].homoInterSteps[0][0].sendType, 2)
                << cfg.label << " rank=" << r;
            EXPECT_EQ(res.plans[r].homoInterSteps[0][0].recvType, 1)
                << cfg.label << " rank=" << r;
          }
        }
      }
    }
  }

  // Direct real execute() on non-root ranks with recvbuff == nullptr and on
  // root rank (both out-of-place and in-place, including XML reuse with a
  // different root inside the same rootClusterId_):
  for (int nonRootRank : {2, 6}) {
    ScopedC2cEnv envGuard(nullptr);
    ScopedDirectExecuteMock mock;
    TestComm tc(nonRootRank, {4, 4}, {{0, 1}, {4, 5}});
    const int myHomoRank = nonRootRank % 4;
    mock.setNonNullRootRecvCheck(myHomoRank, /*expectNonNullRoot=*/true);
    std::vector<float> sendBuf(9, 3.0f);
    mock.registerBuffer(sendBuf.data(), sendBuf.size() * sizeof(float));

    for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
      flagcxC2cPlanner planner(9, 9, 5, tc.get(), flagcxCommOpReduce, redOp);
      ASSERT_EQ(
          planner.execute(sendBuf.data(), nullptr, flagcxFloat, 5, nullptr),
          flagcxSuccess)
          << "nonRootRank=" << nonRootRank << " redOp=" << redOp;
    }
  }
  {
    // Global root rank 7 (non-inter-rank in root cluster {4,5,6,7} with
    // inter-ranks {4,5}): exercises root == myHomoRank writing directly to
    // non-null recvbuff (both out-of-place and in-place), as well as reusing a
    // planner built for rootRank=5 with runtime root=7 in the same cluster.
    ScopedC2cEnv envGuard(nullptr);
    ScopedDirectExecuteMock mock;
    TestComm tc(7, {4, 4}, {{0, 1}, {4, 5}});
    mock.setNonNullRootRecvCheck(/*myHomoRank=*/3, /*expectNonNullRoot=*/true);
    std::vector<float> sendBuf(9, 3.0f);
    std::vector<float> recvBuf(9, 0.0f);
    mock.registerBuffer(sendBuf.data(), sendBuf.size() * sizeof(float));
    mock.registerBuffer(recvBuf.data(), recvBuf.size() * sizeof(float));
    for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
      flagcxC2cPlanner planner(9, 9, 5, tc.get(), flagcxCommOpReduce, redOp);
      ASSERT_EQ(planner.execute(sendBuf.data(), recvBuf.data(), flagcxFloat, 7,
                                nullptr),
                flagcxSuccess);
      ASSERT_EQ(planner.execute(sendBuf.data(), sendBuf.data(), flagcxFloat, 7,
                                nullptr),
                flagcxSuccess);
    }
  }
}

// Regression: flagcxC2cRefreshFunc::run must initialize unused prefix/suffix
// slots with the exact mathematical identity for all datatypes under Sum, Min,
// and Max (including large ranges > 4096 bytes exercising D2D doubling) while
// leaving the owned [offset, offset + count) slice untouched.
TEST(C2cPlanner, RefreshFuncInitializesExactIdentityForAllDataTypesAndRedOps) {
  ScopedDirectExecuteMock mock;

  auto checkPattern = [&](flagcxDataType_t dtype, flagcxRedOp_t redOp,
                          const std::vector<unsigned char> &expectedElem,
                          size_t totalElems, size_t keepOff, size_t keepCnt) {
    const size_t elemSize = expectedElem.size();
    ASSERT_EQ(getFlagcxDataTypeSize(dtype), elemSize);
    std::vector<unsigned char> buf(totalElems * elemSize, 0x5A);
    mock.registerBuffer(buf.data(), buf.size());

    flagcxC2cRefreshFunc rf(1, 0, keepOff, keepCnt, totalElems, redOp);
    const flagcxResult_t rc = rf.run(buf.data(), nullptr, dtype, nullptr);
    mock.unregisterBuffer(buf.data());
    ASSERT_EQ(rc, flagcxSuccess) << "dtype=" << dtype << " redOp=" << redOp;

    for (size_t i = 0; i < totalElems; ++i) {
      const bool kept = (i >= keepOff && i < keepOff + keepCnt);
      for (size_t b = 0; b < elemSize; ++b) {
        unsigned char want =
            kept ? static_cast<unsigned char>(0x5A) : expectedElem[b];
        ASSERT_EQ(buf[i * elemSize + b], want)
            << "mismatch dtype=" << dtype << " redOp=" << redOp << " elem=" << i
            << " byte=" << b;
      }
    }
  };

  auto toBytes = [](auto val) {
    std::vector<unsigned char> out(sizeof(val));
    std::memcpy(out.data(), &val, sizeof(val));
    return out;
  };

  // Small slice (prefix + kept + suffix) across all 10 datatypes.
  const size_t kSmallN = 9;
  const size_t kKeepOff = 2;
  const size_t kKeepCnt = 3;
  checkPattern(flagcxInt8, flagcxSum, toBytes(int8_t{0}), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxInt8, flagcxMin,
               toBytes(std::numeric_limits<int8_t>::max()), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxInt8, flagcxMax,
               toBytes(std::numeric_limits<int8_t>::min()), kSmallN, kKeepOff,
               kKeepCnt);

  checkPattern(flagcxUint8, flagcxMin,
               toBytes(std::numeric_limits<uint8_t>::max()), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxUint8, flagcxMax, toBytes(uint8_t{0}), kSmallN, kKeepOff,
               kKeepCnt);

  checkPattern(flagcxInt32, flagcxMin,
               toBytes(std::numeric_limits<int32_t>::max()), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxInt32, flagcxMax,
               toBytes(std::numeric_limits<int32_t>::min()), kSmallN, kKeepOff,
               kKeepCnt);

  checkPattern(flagcxUint32, flagcxMin,
               toBytes(std::numeric_limits<uint32_t>::max()), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxUint32, flagcxMax, toBytes(uint32_t{0}), kSmallN, kKeepOff,
               kKeepCnt);

  checkPattern(flagcxInt64, flagcxMin,
               toBytes(std::numeric_limits<int64_t>::max()), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxInt64, flagcxMax,
               toBytes(std::numeric_limits<int64_t>::min()), kSmallN, kKeepOff,
               kKeepCnt);

  checkPattern(flagcxUint64, flagcxMin,
               toBytes(std::numeric_limits<uint64_t>::max()), kSmallN, kKeepOff,
               kKeepCnt);
  checkPattern(flagcxUint64, flagcxMax, toBytes(uint64_t{0}), kSmallN, kKeepOff,
               kKeepCnt);

  checkPattern(flagcxFloat16, flagcxMin, toBytes(uint16_t{0x7C00}), kSmallN,
               kKeepOff, kKeepCnt);
  checkPattern(flagcxFloat16, flagcxMax, toBytes(uint16_t{0xFC00}), kSmallN,
               kKeepOff, kKeepCnt);

  checkPattern(flagcxBfloat16, flagcxMin, toBytes(uint16_t{0x7F80}), kSmallN,
               kKeepOff, kKeepCnt);
  checkPattern(flagcxBfloat16, flagcxMax, toBytes(uint16_t{0xFF80}), kSmallN,
               kKeepOff, kKeepCnt);

  checkPattern(flagcxFloat32, flagcxMin,
               toBytes(std::numeric_limits<float>::infinity()), kSmallN,
               kKeepOff, kKeepCnt);
  checkPattern(flagcxFloat32, flagcxMax,
               toBytes(-std::numeric_limits<float>::infinity()), kSmallN,
               kKeepOff, kKeepCnt);

  checkPattern(flagcxFloat64, flagcxMin,
               toBytes(std::numeric_limits<double>::infinity()), kSmallN,
               kKeepOff, kKeepCnt);
  checkPattern(flagcxFloat64, flagcxMax,
               toBytes(-std::numeric_limits<double>::infinity()), kSmallN,
               kKeepOff, kKeepCnt);

  // Large range (> 4096 bytes) exercising D2D doubling for multi-byte identity.
  checkPattern(flagcxFloat32, flagcxMin,
               toBytes(std::numeric_limits<float>::infinity()), 3000, 1200,
               250);
  checkPattern(flagcxInt64, flagcxMax,
               toBytes(std::numeric_limits<int64_t>::min()), 1600, 700, 100);
}

// Regression: FLAGCX_C2C_SEARCH_GRANULARITY=FINE with mixed NIC counts
// ({2, 2}, inter-ranks {{0}, {2, 3}}, AllReduce count 5) forces single-NIC
// while inter-rank LCM is 2. Local preHomo reduction MUST cover all 5 elements
// rather than only bufferList.front() ([0, 2)).
TEST(C2cPlanner, FineGranularityMixedNicCountsReducesFullRangeAndValues) {
  // Exact reviewer repro: {2, 2}, {{0}, {2, 3}}, count 5, FINE granularity.
  for (const char *algo :
       {static_cast<const char *>(nullptr), "RING_PIPELINED"}) {
    for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
      for (bool inPlace : {false, true}) {
        SimConfig cfg;
        cfg.sizes = {2, 2};
        cfg.interRanks = {{0}, {2, 3}};
        cfg.sendCount = 5;
        cfg.recvCount = 5;
        cfg.rootRank = -1;
        cfg.commOp = flagcxCommOpAllReduce;
        cfg.redOp = redOp;
        cfg.algoEnv = algo;
        cfg.granularityEnv = "FINE";
        cfg.inPlace = inPlace;
        cfg.label =
            std::string("fine_mixed_nic_ar5_") + (algo ? "pipe_" : "seq_") +
            std::to_string(static_cast<int>(redOp)) + (inPlace ? "_ip" : "");
        SimResult res = planAndSimulate(cfg);
        ASSERT_EQ(res.plans.size(), 4u);

        // Verify local preHomo Reduce covers the full [0, 5) range on all
        // ranks in both clusters.
        for (int r = 0; r < 4; ++r) {
          ASSERT_EQ(res.plans[r].preHomoSteps[0].size(), 1u) << "rank=" << r;
          EXPECT_EQ(res.plans[r].preHomoSteps[0][0].commOp,
                    static_cast<int>(flagcxCommOpReduce));
          EXPECT_EQ(res.plans[r].preHomoSteps[0][0].sendOffset, 0u);
          EXPECT_EQ(res.plans[r].preHomoSteps[0][0].recvOffset, 0u);
          EXPECT_EQ(res.plans[r].preHomoSteps[0][0].count, 5u);
        }
      }
    }
  }

  // Mixed NIC FINE Reduce (with NULL non-root recvbuff), ReduceScatter, and
  // 3-cluster mixed NIC AllReduce.
  {
    SimConfig cfg;
    cfg.sizes = {2, 2};
    cfg.interRanks = {{0}, {2, 3}};
    cfg.sendCount = 5;
    cfg.recvCount = 5;
    cfg.rootRank = 3;
    cfg.commOp = flagcxCommOpReduce;
    cfg.redOp = flagcxSum;
    cfg.granularityEnv = "FINE";
    cfg.nullNonRootRecv = true;
    cfg.label = "fine_mixed_nic_reduce5";
    planAndSimulate(cfg);
  }
  {
    SimConfig cfg;
    cfg.sizes = {2, 2};
    cfg.interRanks = {{0}, {2, 3}};
    cfg.sendCount = 8;
    cfg.recvCount = 2;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpReduceScatter;
    cfg.redOp = flagcxMax;
    cfg.granularityEnv = "FINE";
    cfg.label = "fine_mixed_nic_rs8_max";
    planAndSimulate(cfg);
  }
  {
    SimConfig cfg;
    cfg.sizes = {3, 3, 3};
    cfg.interRanks = {{0}, {3, 4}, {6}};
    cfg.sendCount = 5;
    cfg.recvCount = 5;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxMin;
    cfg.granularityEnv = "FINE";
    cfg.label = "fine_mixed_nic_3c_ar5_min";
    planAndSimulate(cfg);
  }
  {
    SimConfig cfg;
    cfg.sizes = {4, 4};
    cfg.interRanks = {{0, 1, 2}, {4, 5}};
    cfg.sendCount = 9;
    cfg.recvCount = 9;
    cfg.rootRank = -1;
    cfg.commOp = flagcxCommOpAllReduce;
    cfg.redOp = flagcxSum;
    cfg.granularityEnv = "FINE";
    cfg.label = "fine_multinic_ar9";
    planAndSimulate(cfg);
  }
}

// Regression: execute() must close each hetero P2P group BEFORE calling
// streamSynchronize(hetStream), homoInterFunc, or refreshFunc_ in both
// pipePre and pipePost (so deferred groupLaunch actually runs before consumers
// synchronize or reduce), and the simulator's deferred-launch execution trace
// must verify this exact ordering on 3-cluster eachNicPerRank_ collectives.
TEST(C2cPlanner,
     ExecutorClosesHeteroGroupBeforeConsumingTransfersAndTraceOrder) {
  // 1. Direct real execute() execution-trace test: import a 3-cluster
  //    pipelined schedule with nPipePreSteps=1 and nPipePostSteps=1 where both
  //    pipePre[0] and pipePost[0] run heteroFunc -> streamSync(hetStream) ->
  //    homoInterFunc (-> refreshFunc_ in pipePre). Every streamSynchronize,
  //    homoInter collective, and refresh call MUST observe
  //    flagcxGetGroupDepth() == 0 (never 1 from an outer hetero group).
  {
    std::ostringstream prefix;
    prefix << "/tmp/flagcx_c2c_group_order_" << getpid();
    std::string xmlPath = prefix.str() + "_0.xml";
    ScopedFileRemover rmXml(xmlPath);

    std::ofstream out(xmlPath, std::ios::trunc);
    out << "<FlagcxC2cPlanner>\n"
        << "  <nChunks>27</nChunks>\n"
        << "  <nSeqPreSteps>1</nSeqPreSteps>\n"
        << "  <nPipePreSteps>1</nPipePreSteps>\n"
        << "  <nSeqInterSteps>1</nSeqInterSteps>\n"
        << "  <nPipePostSteps>1</nPipePostSteps>\n"
        << "  <nSeqPostSteps>1</nSeqPostSteps>\n"
        << "  <RefreshFunc>\n"
        << "    <buffType>1</buffType>\n"
        << "    <start>0</start>\n"
        << "    <offset>0</offset>\n"
        << "    <count>3</count>\n"
        << "    <totalCount>9</totalCount>\n"
        << "    <redOp>0</redOp>\n"
        << "  </RefreshFunc>\n"
        << "  <PreHomoFuncSteps>\n"
        << "    <Step>\n"
        << "    </Step>\n"
        << "    <Step>\n"
        << "    </Step>\n"
        << "  </PreHomoFuncSteps>\n"
        << "  <HeteroFuncSteps>\n"
        << "    <Step>\n"
        << "      <HeteroFunc>\n"
        << "      </HeteroFunc>\n"
        << "    </Step>\n"
        << "    <Step>\n"
        << "      <HeteroFunc>\n"
        << "      </HeteroFunc>\n"
        << "    </Step>\n"
        << "    <Step>\n"
        << "      <HeteroFunc>\n"
        << "      </HeteroFunc>\n"
        << "    </Step>\n"
        << "  </HeteroFuncSteps>\n"
        << "  <HomoInterFuncSteps>\n"
        << "    <Step>\n"
        << "      <HomoFunc>\n"
        << "        <rootRank>-1</rootRank>\n"
        << "        <sendType>1</sendType>\n"
        << "        <recvType>1</recvType>\n"
        << "        <sendOffset>0</sendOffset>\n"
        << "        <recvOffset>0</recvOffset>\n"
        << "        <count>3</count>\n"
        << "        <homoType>0</homoType>\n"
        << "        <commOp>" << static_cast<int>(flagcxCommOpReduceScatter)
        << "</commOp>\n"
        << "      </HomoFunc>\n"
        << "    </Step>\n"
        << "    <Step>\n"
        << "    </Step>\n"
        << "    <Step>\n"
        << "      <HomoFunc>\n"
        << "        <rootRank>-1</rootRank>\n"
        << "        <sendType>1</sendType>\n"
        << "        <recvType>1</recvType>\n"
        << "        <sendOffset>0</sendOffset>\n"
        << "        <recvOffset>0</recvOffset>\n"
        << "        <count>9</count>\n"
        << "        <homoType>0</homoType>\n"
        << "        <commOp>" << static_cast<int>(flagcxCommOpAllReduce)
        << "</commOp>\n"
        << "      </HomoFunc>\n"
        << "    </Step>\n"
        << "  </HomoInterFuncSteps>\n"
        << "  <PostHomoFuncSteps>\n"
        << "    <Step>\n"
        << "    </Step>\n"
        << "    <Step>\n"
        << "    </Step>\n"
        << "  </PostHomoFuncSteps>\n"
        << "</FlagcxC2cPlanner>\n";
    out.close();

    ScopedC2cEnv envGuard("XML_INPUT");
    ScopedEnvVar importPrefix("FLAGCX_C2C_ALGO_IMPORT_PREFIX",
                              prefix.str().c_str());
    ScopedDirectExecuteMock mock;
    TestComm tc(0, {3, 3, 3}, {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}});
    std::vector<float> sendBuf(27, 1.0f);
    std::vector<float> recvBuf(27, 0.0f);
    mock.registerBuffer(sendBuf.data(), sendBuf.size() * sizeof(float));
    mock.registerBuffer(recvBuf.data(), recvBuf.size() * sizeof(float));

    flagcxC2cPlanner planner(27, 27, -1, tc.get(), flagcxCommOpAllReduce,
                             flagcxSum);
    ASSERT_EQ(planner.execute(sendBuf.data(), recvBuf.data(), flagcxFloat, -1,
                              nullptr),
              flagcxSuccess);

    // Every single device/CCL call executed on hetStream MUST observe
    // groupDepth == 0 (proving heteroFunc's group already closed and launched).
    std::vector<std::string> hetEvents;
    for (const auto &ev : mock.trace()) {
      EXPECT_EQ(ev.groupDepth, 0)
          << "Event " << ev.kind << " ran while hetero group was still open "
          << "(depth=" << ev.groupDepth << ")";
      if (ev.isHetStream) {
        hetEvents.push_back(ev.kind);
      }
    }
    // Expected exact hetStream order:
    //   pipePre[0]: streamSynchronize (post-hetero) -> ccl.reduceScatter ->
    //               deviceMemset (refresh) -> streamSynchronize (end pipePre)
    //   pipePost[0]: streamSynchronize (post-hetero) -> ccl.allReduce ->
    //                streamSynchronize (end pipePost)
    const std::vector<std::string> expectedHetEvents = {
        "streamSynchronize", "ccl.reduceScatter", "deviceMemset",
        "streamSynchronize", "streamSynchronize", "ccl.allReduce",
        "streamSynchronize",
    };
    EXPECT_EQ(hetEvents, expectedHetEvents);
  }

  // 2. Multi-rank deferred-launch simulation trace for 3-cluster
  //    eachNicPerRank_ pipelined AllReduce & ReduceScatter across Sum/Min/Max.
  for (flagcxRedOp_t redOp : {flagcxSum, flagcxMin, flagcxMax}) {
    for (auto op : {flagcxCommOpAllReduce, flagcxCommOpReduceScatter}) {
      SimConfig cfg;
      cfg.sizes = {3, 3, 3};
      cfg.interRanks = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};
      cfg.sendCount = 27;
      cfg.recvCount = (op == flagcxCommOpReduceScatter) ? 3u : 27u;
      cfg.rootRank = -1;
      cfg.commOp = op;
      cfg.redOp = redOp;
      cfg.algoEnv = "RING_PIPELINED";
      cfg.label = std::string("trace_3c_eachnic_") +
                  std::to_string(static_cast<int>(op)) + "_" +
                  std::to_string(static_cast<int>(redOp));
      SimResult res = planAndSimulate(cfg);

      ASSERT_EQ(res.clusterTrace.size(), 3u);
      for (int c = 0; c < 3; ++c) {
        const auto &tr = res.clusterTrace[c];
        auto pos = [&](const std::string &ev) -> size_t {
          auto it = std::find(tr.begin(), tr.end(), ev);
          return it == tr.end() ? tr.size()
                                : static_cast<size_t>(it - tr.begin());
        };
        // Step 0 (pipePre): heteroGroupLaunch MUST precede hetStreamSync,
        // homoInter, and refresh; and all of step 0 MUST precede step 1.
        size_t pLaunch0 = pos("heteroGroupLaunch(0,0)");
        size_t pSync0 = pos("hetStreamSync(0,0)");
        size_t pInter0 = pos("homoInter(0,0)");
        size_t pRef0 = pos("refresh(0,0)");
        size_t pLaunch1 = pos("heteroGroupLaunch(1,0)");
        size_t pSync1 = pos("hetStreamSync(1,0)");
        size_t pInter1 = pos("homoInter(1,0)");
        EXPECT_LT(pLaunch0, pSync0) << cfg.label << " cluster=" << c;
        EXPECT_LT(pSync0, pInter0) << cfg.label << " cluster=" << c;
        EXPECT_LT(pInter0, pRef0) << cfg.label << " cluster=" << c;
        EXPECT_LT(pRef0, pLaunch1) << cfg.label << " cluster=" << c;
        EXPECT_LT(pLaunch1, pSync1) << cfg.label << " cluster=" << c;
        EXPECT_LT(pSync1, pInter1) << cfg.label << " cluster=" << c;
        EXPECT_LT(pInter1, tr.size()) << cfg.label << " cluster=" << c;
      }
    }
  }
}
