#include <gtest/gtest.h>

#include "c2c_algo.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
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
  explicit ScopedC2cEnv(const char *algo)
      : algo_("FLAGCX_C2C_ALGO", algo),
        granularity_("FLAGCX_C2C_SEARCH_GRANULARITY", nullptr),
        exportPrefix_("FLAGCX_C2C_ALGO_EXPORT_PREFIX", nullptr),
        exportPath_("FLAGCX_C2C_ALGO_EXPORT_PATH", nullptr) {}

private:
  ScopedEnvVar algo_;
  ScopedEnvVar granularity_;
  ScopedEnvVar exportPrefix_;
  ScopedEnvVar exportPath_;
};

class ScopedFileRemover {
public:
  explicit ScopedFileRemover(std::string path) : path_(std::move(path)) {}
  ~ScopedFileRemover() { std::remove(path_.c_str()); }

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
  int commOp = 0;
};

struct ParsedP2pOp {
  int rank = -1;
  int peerRank = -1;
  size_t offset = 0;
  size_t count = 0;
  int isRecv = 0;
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
  std::vector<std::vector<ParsedP2pOp>> heteroSteps;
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
  bool inP2pOp = false;
  ParsedHomoOp curHomo;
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
    } else if (strstr(s, "<PostHomoFuncSteps>")) {
      section = "post";
    } else if (strstr(s, "</PostHomoFuncSteps>")) {
      section.clear();
    } else if (strstr(s, "<Step/>")) {
      if (section == "pre") {
        plan.preHomoSteps.emplace_back();
      } else if (section == "hetero") {
        plan.heteroSteps.emplace_back();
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
        } else if (section == "post") {
          plan.postHomoSteps[curStep].push_back(curHomo);
        }
      }
    } else if (strstr(s, "<P2pOp>")) {
      inP2pOp = true;
      curP2p = ParsedP2pOp{};
    } else if (strstr(s, "</P2pOp>")) {
      inP2pOp = false;
      if (curStep >= 0 && section == "hetero") {
        plan.heteroSteps[curStep].push_back(curP2p);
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
      for (const auto &op : plans[r].heteroSteps[s]) {
        if (op.isRecv == 0) {
          sends[{op.rank, op.peerRank}].insert({op.offset, op.count});
        } else {
          recvs[{op.peerRank, op.rank}].insert({op.offset, op.count});
        }
      }
    }
    EXPECT_EQ(sends, recvs)
        << label << ": send/recv mismatch at hetero step " << s;
  }
}

} // namespace

TEST(C2cPlanner, NonRootedCollectivesDoNotUnderflowClusterIds) {
  ScopedC2cEnv envGuard(nullptr);
  TestComm tc(0, {2, 2}, {{0, 1}, {2, 3}});

  // Exact rootRank = -1 pattern used by hybridRunnerAllReduce/ReduceScatter/
  // AllGather/AlltoAll/AlltoAllv.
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

TEST(C2cPlanner, DefaultSequentialAllGatherThreeClustersBoundsAndBroadcasts) {
  ScopedC2cEnv envGuard(nullptr);
  const std::vector<int> sizes = {2, 2, 2};
  const std::vector<std::vector<int>> interRanks = {{0, 1}, {2, 3}, {4, 5}};
  const size_t sendCount = 4;
  const size_t totalCount = sendCount * 6;

  for (int r = 0; r < 6; ++r) {
    TestComm tc(r, sizes, interRanks);
    flagcxC2cPlanner planner(sendCount, totalCount, -1, tc.get(),
                             flagcxCommOpAllGather, flagcxRedNoOp);
    ASSERT_EQ(planner.findStrategy(), flagcxSuccess);
    ParsedPlan plan = exportAndParse(planner, r, totalCount, "seq_ag_3c");
    ASSERT_EQ(plan.postHomoSteps.size(), 1u);
    const int cid = r / 2;
    std::vector<int> remoteCov(totalCount, 0);
    for (const auto &op : plan.postHomoSteps[0]) {
      EXPECT_EQ(op.commOp, static_cast<int>(flagcxCommOpBroadcast));
      EXPECT_EQ(op.sendType, 1);
      ASSERT_LE(op.sendOffset + op.count, totalCount);
      for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count; ++idx) {
        remoteCov[idx] += 1;
      }
    }
    for (size_t idx = 0; idx < totalCount; ++idx) {
      int expected = (idx >= static_cast<size_t>(cid * 2) * sendCount &&
                      idx < static_cast<size_t>((cid + 1) * 2) * sendCount)
                         ? 0
                         : 1;
      EXPECT_EQ(remoteCov[idx], expected)
          << "Rank " << r << " idx " << idx << " mismatch";
    }
  }
}

TEST(C2cPlanner, PipelinedSingleNicAllGatherRingPairingAndPostStepOrder) {
  ScopedC2cEnv envGuard("RING_PIPELINED");

  for (int nclusters : {2, 3, 4}) {
    std::vector<int> sizes(nclusters, 2);
    std::vector<std::vector<int>> interRanks;
    for (int c = 0; c < nclusters; ++c) {
      interRanks.push_back({c * 2});
    }
    const int nranks = nclusters * 2;
    const size_t sendCount = 4;
    const size_t totalCount = sendCount * nranks;

    std::vector<ParsedPlan> plans;
    for (int r = 0; r < nranks; ++r) {
      TestComm tc(r, sizes, interRanks);
      flagcxC2cPlanner planner(sendCount, totalCount, -1, tc.get(),
                               flagcxCommOpAllGather, flagcxRedNoOp);
      ASSERT_EQ(planner.findStrategy(), flagcxSuccess);
      plans.push_back(exportAndParse(
          planner, r, totalCount, "pipe_1nic_ag_" + std::to_string(nclusters)));
    }

    const size_t expectedHeteroSteps = static_cast<size_t>(nclusters - 1);
    const size_t expectedPostSteps = static_cast<size_t>(nclusters);
    for (int r = 0; r < nranks; ++r) {
      ASSERT_EQ(plans[r].heteroSteps.size(), expectedHeteroSteps);
      ASSERT_EQ(plans[r].postHomoSteps.size(), expectedPostSteps);
      // Local cluster data is broadcast in post step 0 (overlapped with
      // hetero step 0), while remote cluster chunks arrive in hetero step s
      // and are broadcast in post step s + 1.
      const int cid = r / 2;
      ASSERT_EQ(plans[r].postHomoSteps[0].size(), 1u);
      EXPECT_EQ(plans[r].postHomoSteps[0][0].sendOffset,
                static_cast<size_t>(cid * 2) * sendCount);
      std::vector<int> postCov(totalCount, 0);
      for (size_t s = 0; s < expectedPostSteps; ++s) {
        ASSERT_EQ(plans[r].postHomoSteps[s].size(), 1u);
        const auto &op = plans[r].postHomoSteps[s][0];
        EXPECT_EQ(op.commOp, static_cast<int>(flagcxCommOpBroadcast));
        ASSERT_LE(op.sendOffset + op.count, totalCount);
        for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count;
             ++idx) {
          postCov[idx] += 1;
        }
      }
      for (size_t idx = 0; idx < totalCount; ++idx) {
        EXPECT_EQ(postCov[idx], 1)
            << "nclusters=" << nclusters << " rank=" << r << " idx=" << idx;
      }
    }

    // Verify exact step-by-step send/recv symmetry, sender data ownership
    // (each cluster sends its own gathered chunk), and postHomoSteps[s + 1]
    // matching the exact offset received at heteroSteps[s].
    for (size_t s = 0; s < expectedHeteroSteps; ++s) {
      std::map<std::pair<int, int>, std::pair<size_t, size_t>> sends;
      std::map<std::pair<int, int>, std::pair<size_t, size_t>> recvs;
      for (int c = 0; c < nclusters; ++c) {
        const int interRank = c * 2;
        for (const auto &op : plans[interRank].heteroSteps[s]) {
          if (op.isRecv == 0) {
            EXPECT_EQ(op.offset, static_cast<size_t>(c * 2) * sendCount);
            EXPECT_EQ(op.count, 2 * sendCount);
            sends[{op.rank, op.peerRank}] = {op.offset, op.count};
          } else {
            recvs[{op.peerRank, op.rank}] = {op.offset, op.count};
            EXPECT_EQ(plans[interRank].postHomoSteps[s + 1][0].sendOffset,
                      op.offset);
            EXPECT_EQ(plans[interRank].postHomoSteps[s + 1][0].count, op.count);
          }
        }
      }
      EXPECT_EQ(sends.size(), static_cast<size_t>(nclusters));
      EXPECT_EQ(sends, recvs) << "Ring send/recv mismatch at step " << s
                              << " for " << nclusters << " clusters";
    }
  }
}

TEST(C2cPlanner, PipelinedMultiNicAllGatherBothEachNicAndGeneralMultiNic) {
  ScopedC2cEnv envGuard("RING_PIPELINED");

  struct Case {
    std::vector<int> sizes;
    std::vector<std::vector<int>> interRanks;
    bool eachNicPerRank;
    const char *tag;
  };
  const std::vector<Case> cases = {
      // Case 1: eachNicPerRank_ == 1 (3 clusters x 2 ranks, 2 NICs/cluster)
      {{2, 2, 2}, {{0, 1}, {2, 3}, {4, 5}}, true, "pipe_eachnic_ag"},
      // Case 2: multiNic_ == 1, eachNicPerRank_ == 0 (3 clusters x 4 ranks,
      // 2 NICs/cluster)
      {{4, 4, 4}, {{0, 1}, {4, 5}, {8, 9}}, false, "pipe_multinic_ag"},
  };

  const size_t sendCount = 4;
  for (const auto &c : cases) {
    int nranks = 0;
    for (int s : c.sizes) {
      nranks += s;
    }
    const size_t totalCount = sendCount * nranks;
    std::vector<ParsedPlan> plans;
    std::vector<int> allInterRanks;
    for (const auto &ir : c.interRanks) {
      allInterRanks.insert(allInterRanks.end(), ir.begin(), ir.end());
    }
    for (int r = 0; r < nranks; ++r) {
      TestComm tc(r, c.sizes, c.interRanks);
      flagcxC2cPlanner planner(sendCount, totalCount, -1, tc.get(),
                               flagcxCommOpAllGather, flagcxRedNoOp);
      ASSERT_EQ(planner.findStrategy(), flagcxSuccess);
      plans.push_back(exportAndParse(planner, r, totalCount, c.tag));
    }

    const size_t nHeteroSteps = plans[0].heteroSteps.size();
    ASSERT_EQ(nHeteroSteps, 2u);
    if (c.eachNicPerRank) {
      // In eachNicPerRank_ AllGather, senders transmit from local sendbuff
      // (offset 0) while receivers place into global recvbuff at
      // senderRank * sendCount.
      for (size_t s = 0; s < nHeteroSteps; ++s) {
        std::map<std::pair<int, int>, std::multiset<size_t>> sendCounts;
        std::map<std::pair<int, int>, std::multiset<size_t>> recvCounts;
        for (int r : allInterRanks) {
          ASSERT_EQ(plans[r].heteroSteps.size(), nHeteroSteps);
          for (const auto &op : plans[r].heteroSteps[s]) {
            if (op.isRecv == 0) {
              EXPECT_EQ(op.offset, 0u);
              EXPECT_EQ(op.count, sendCount);
              sendCounts[{op.rank, op.peerRank}].insert(op.count);
            } else {
              EXPECT_EQ(op.offset,
                        static_cast<size_t>(op.peerRank) * sendCount);
              EXPECT_EQ(op.count, sendCount);
              recvCounts[{op.peerRank, op.rank}].insert(op.count);
            }
          }
        }
        EXPECT_EQ(sendCounts, recvCounts)
            << c.tag << ": send/recv mismatch at hetero step " << s;
      }
    } else {
      verifyHeteroStepSymmetry(plans, allInterRanks, nHeteroSteps, c.tag);
    }

    const int clusterSize = c.sizes[0];
    for (int r = 0; r < nranks; ++r) {
      const int cid = r / clusterSize;
      ASSERT_EQ(plans[r].postHomoSteps.size(), 2u);
      EXPECT_FALSE(plans[r].postHomoSteps[0].empty());
      EXPECT_FALSE(plans[r].postHomoSteps[1].empty());

      // Verify postHomoSteps[s] matches the exact chunks received by cluster
      // cid's inter-ranks in heteroSteps[s], uses bcastSendType == 1, and
      // covers all remote cluster elements without overlap.
      std::vector<int> remoteCov(totalCount, 0);
      for (size_t s = 0; s < 2u; ++s) {
        std::multiset<std::pair<size_t, size_t>> recvChunks;
        for (int ir : c.interRanks[cid]) {
          for (const auto &p2p : plans[ir].heteroSteps[s]) {
            if (p2p.isRecv == 1) {
              recvChunks.insert({p2p.offset, p2p.count});
            }
          }
        }
        std::multiset<std::pair<size_t, size_t>> postChunks;
        for (const auto &op : plans[r].postHomoSteps[s]) {
          EXPECT_EQ(op.commOp, static_cast<int>(flagcxCommOpBroadcast));
          EXPECT_EQ(op.sendType, 1);
          postChunks.insert({op.sendOffset, op.count});
          ASSERT_LE(op.sendOffset + op.count, totalCount);
          for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count;
               ++idx) {
            remoteCov[idx] += 1;
          }
        }
        EXPECT_EQ(postChunks, recvChunks)
            << c.tag << " rank=" << r << " step=" << s;
      }
      const size_t localBegin =
          static_cast<size_t>(cid * clusterSize) * sendCount;
      const size_t localEnd =
          static_cast<size_t>((cid + 1) * clusterSize) * sendCount;
      for (size_t idx = 0; idx < totalCount; ++idx) {
        int expected = (idx >= localBegin && idx < localEnd) ? 0 : 1;
        EXPECT_EQ(remoteCov[idx], expected)
            << c.tag << " rank=" << r << " idx=" << idx;
      }
    }
  }
}

TEST(C2cPlanner, PipelinedAllReduceSmallCountAndHeteroNicNoDivZero) {
  ScopedC2cEnv envGuard("RING_PIPELINED");

  // Case A: totalCount < nranks (rankCount == 0 => minCount == 0) in
  // RING_PIPELINED mode (eachNicPerRank_ == 1, multiNic_ == 1).
  {
    TestComm tc(0, {4, 4}, {{0, 1, 2, 3}, {4, 5, 6, 7}});
    flagcxC2cPlanner ar(4, 4, -1, tc.get(), flagcxCommOpAllReduce, flagcxSum);
    ASSERT_EQ(ar.findStrategy(), flagcxSuccess);
    ParsedPlan arPlan = exportAndParse(ar, 0, 4, "pipe_small_ar");
    EXPECT_EQ(arPlan.nPipePostSteps, 1);

    flagcxC2cPlanner rs(4, 0, -1, tc.get(), flagcxCommOpReduceScatter,
                        flagcxSum);
    ASSERT_EQ(rs.findStrategy(), flagcxSuccess);
    ParsedPlan rsPlan = exportAndParse(rs, 0, 4, "pipe_small_rs");
    EXPECT_EQ(rsPlan.nSeqInterSteps, 1);
  }

  // Case B: general multi-NIC (eachNicPerRank_ == 0, multiNic_ == 1) with
  // heterogeneous NIC counts (3 and 2 => lcm = 6) and totalCount = 8
  // (rankCount = 1, clusterData = 4 < lcm = 6 => minCount == 0, myCount > 0).
  {
    const std::vector<int> sizes = {4, 4};
    const std::vector<std::vector<int>> interRanks = {{0, 1, 2}, {4, 5}};
    const size_t totalCount = 8;
    for (int r = 0; r < 8; ++r) {
      TestComm tc(r, sizes, interRanks);
      flagcxC2cPlanner ar(totalCount, totalCount, -1, tc.get(),
                          flagcxCommOpAllReduce, flagcxSum);
      ASSERT_EQ(ar.findStrategy(), flagcxSuccess);
      ParsedPlan plan = exportAndParse(ar, r, totalCount, "pipe_heteronic_ar");
      EXPECT_EQ(plan.nPipePostSteps, 1)
          << "Expected RING_PIPELINED mode on rank " << r;
    }
  }
}

TEST(C2cPlanner, PipelinedAllReduceRemainderCoversExactTailWithoutOverlap) {
  ScopedC2cEnv envGuard("RING_PIPELINED");

  // Case A: 2 clusters x 3 ranks (nranks = 6), 2 NICs/cluster, totalCount = 6
  // (nchunks = 6 => chunkSize = 1 so XML export preserves exact offsets):
  // rankCount = 1, clusterData = 3, myCount = 1, myRes = 1.
  // Case B: 2 clusters x 5 ranks (nranks = 10), hetero 3 & 2 NICs (lcm = 6),
  // totalCount = 30 (nchunks = 30 => chunkSize = 1):
  // rankCount = 3, clusterData = 15; on 2-NIC cluster myCount = 7, myRes = 1,
  // minCount = 2 => exercises both chunkTail (7 % 2 = 1) and myRes (1).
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
    int nranks = 0;
    for (int s : c.sizes) {
      nranks += s;
    }
    const size_t rankCount = c.totalCount / static_cast<size_t>(nranks);
    std::vector<ParsedPlan> plans;
    std::vector<int> allInterRanks;
    for (const auto &ir : c.interRanks) {
      allInterRanks.insert(allInterRanks.end(), ir.begin(), ir.end());
    }

    for (int r = 0; r < nranks; ++r) {
      TestComm tc(r, c.sizes, c.interRanks);
      flagcxC2cPlanner planner(c.totalCount, c.totalCount, -1, tc.get(),
                               flagcxCommOpAllReduce, flagcxSum);
      ASSERT_EQ(planner.findStrategy(), flagcxSuccess);
      plans.push_back(exportAndParse(planner, r, c.totalCount, c.tag));
    }

    // 1. Verify pre-homo reduction and post-homo broadcast each cover
    // [0, totalCount) exactly once without overlap or dropped tails.
    for (int r = 0; r < nranks; ++r) {
      std::vector<int> preCov(c.totalCount, 0);
      for (const auto &stepOps : plans[r].preHomoSteps) {
        for (const auto &op : stepOps) {
          ASSERT_EQ(op.commOp, static_cast<int>(flagcxCommOpReduce));
          ASSERT_LE(op.sendOffset + op.count, c.totalCount);
          for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count;
               ++idx) {
            preCov[idx] += 1;
          }
        }
      }
      std::vector<int> postCov(c.totalCount, 0);
      for (const auto &stepOps : plans[r].postHomoSteps) {
        for (const auto &op : stepOps) {
          ASSERT_EQ(op.commOp, static_cast<int>(flagcxCommOpBroadcast));
          ASSERT_LE(op.sendOffset + op.count, c.totalCount);
          for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count;
               ++idx) {
            postCov[idx] += 1;
          }
        }
      }
      for (size_t idx = 0; idx < c.totalCount; ++idx) {
        EXPECT_EQ(preCov[idx], 1)
            << c.tag << " pre-homo idx=" << idx << " rank=" << r;
        EXPECT_EQ(postCov[idx], 1)
            << c.tag << " post-homo idx=" << idx << " rank=" << r;
      }
    }

    // 2. Verify refreshFunc_ protects every inter-rank's complete local slice
    // (including multi-chunk k >= 1, chunkTail, and myRes) so refreshFunc_.run
    // never zeroes live reduced tail elements.
    size_t clusterOffset = 0;
    for (size_t cid = 0; cid < c.sizes.size(); ++cid) {
      const size_t clusterStart = clusterOffset * rankCount;
      const size_t clusterLen = static_cast<size_t>(c.sizes[cid]) * rankCount;
      std::vector<int> protectedCov(clusterLen, 0);
      for (int ir : c.interRanks[cid]) {
        const auto &rf = plans[ir].refreshFunc;
        EXPECT_EQ(rf.start, clusterStart)
            << c.tag << " cluster=" << cid << " interRank=" << ir;
        EXPECT_EQ(rf.totalCount, clusterLen)
            << c.tag << " cluster=" << cid << " interRank=" << ir;
        ASSERT_LE(rf.offset + rf.count, clusterLen)
            << c.tag << " cluster=" << cid << " interRank=" << ir;
        for (size_t idx = rf.offset; idx < rf.offset + rf.count; ++idx) {
          protectedCov[idx] += 1;
        }
      }
      for (size_t idx = 0; idx < clusterLen; ++idx) {
        EXPECT_EQ(protectedCov[idx], 1)
            << c.tag << " refreshFunc dropped/overlapped cluster=" << cid
            << " local idx=" << idx;
      }
      clusterOffset += static_cast<size_t>(c.sizes[cid]);
    }

    // 3. Verify hetero P2P send/recv symmetry across all steps.
    verifyHeteroStepSymmetry(plans, allInterRanks, plans[0].heteroSteps.size(),
                             c.tag);
  }
}

TEST(C2cPlanner, PipelinedAllReduceMultiNicUsesClusterIdAndActualInterRanks) {
  ScopedC2cEnv envGuard("RING_PIPELINED");

  // Valid general multi-NIC topology (nclusters == 3 <= 3 inter-ranks/cluster,
  // eachNicPerRank_ == 0) with non-contiguous inter-ranks {0,1,3}, {4,5,7},
  // {8,9,11} so j + clusterOffset would erroneously hit non-inter-ranks 2,6,10.
  const std::vector<int> sizes = {4, 4, 4};
  const std::vector<std::vector<int>> interRanks = {
      {0, 1, 3}, {4, 5, 7}, {8, 9, 11}};
  const std::set<int> validInterRanks = {0, 1, 3, 4, 5, 7, 8, 9, 11};
  const std::vector<int> allInterRanks(validInterRanks.begin(),
                                       validInterRanks.end());
  const size_t totalCount = 72;

  std::vector<ParsedPlan> plans;
  for (int r = 0; r < 12; ++r) {
    TestComm tc(r, sizes, interRanks);
    flagcxC2cPlanner planner(totalCount, totalCount, -1, tc.get(),
                             flagcxCommOpAllReduce, flagcxSum);
    ASSERT_EQ(planner.findStrategy(), flagcxSuccess);
    plans.push_back(
        exportAndParse(planner, r, totalCount, "pipe_ar_3c_noncontig"));
  }

  verifyHeteroStepSymmetry(plans, allInterRanks, plans[0].heteroSteps.size(),
                           "pipe_ar_3c_noncontig");

  for (int r = 0; r < 12; ++r) {
    // 3 clusters => nSeqPreSteps(1) + nPipePreSteps(1) = 2 pre-homo steps.
    // Both steps must receive work (not collapsed into step 0 via
    // clusterIds[clusterIdToSend_]).
    ASSERT_EQ(plans[r].preHomoSteps.size(), 2u);
    EXPECT_FALSE(plans[r].preHomoSteps[0].empty());
    EXPECT_FALSE(plans[r].preHomoSteps[1].empty());

    // Pre-homo reductions and post-homo broadcasts must each cover [0, 72).
    std::vector<int> preCov(totalCount, 0);
    for (const auto &stepOps : plans[r].preHomoSteps) {
      for (const auto &op : stepOps) {
        ASSERT_LE(op.sendOffset + op.count, totalCount);
        for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count;
             ++idx) {
          preCov[idx] += 1;
        }
      }
    }
    std::vector<int> postCov(totalCount, 0);
    for (const auto &stepOps : plans[r].postHomoSteps) {
      for (const auto &op : stepOps) {
        ASSERT_LE(op.sendOffset + op.count, totalCount);
        for (size_t idx = op.sendOffset; idx < op.sendOffset + op.count;
             ++idx) {
          postCov[idx] += 1;
        }
      }
    }
    for (size_t idx = 0; idx < totalCount; ++idx) {
      EXPECT_EQ(preCov[idx], 1) << "rank=" << r << " pre idx=" << idx;
      EXPECT_EQ(postCov[idx], 1) << "rank=" << r << " post idx=" << idx;
    }

    // All hetero P2P ops must exclusively use actual inter-ranks.
    for (const auto &stepOps : plans[r].heteroSteps) {
      for (const auto &op : stepOps) {
        EXPECT_TRUE(validInterRanks.count(op.rank) > 0)
            << "Unexpected non-inter-rank sender/receiver: " << op.rank;
        EXPECT_TRUE(validInterRanks.count(op.peerRank) > 0)
            << "Unexpected non-inter-rank peer: " << op.peerRank;
      }
    }
  }
}

TEST(C2cPlanner, SingleClusterSafeUnderSequentialAndPipelinedModes) {
  for (const char *algo :
       {static_cast<const char *>(nullptr), "RING_PIPELINED"}) {
    ScopedC2cEnv envGuard(algo);
    TestComm tc(0, {1}, {{0}});

    for (auto op :
         {flagcxCommOpReduceScatter, flagcxCommOpAllReduce,
          flagcxCommOpAllGather, flagcxCommOpBroadcast, flagcxCommOpReduce,
          flagcxCommOpScatter, flagcxCommOpGather, flagcxCommOpAlltoAll}) {
      int root = (op == flagcxCommOpBroadcast || op == flagcxCommOpReduce ||
                  op == flagcxCommOpScatter || op == flagcxCommOpGather)
                     ? 0
                     : -1;
      flagcxRedOp_t red =
          (op == flagcxCommOpReduceScatter || op == flagcxCommOpAllReduce ||
           op == flagcxCommOpReduce)
              ? flagcxSum
              : flagcxRedNoOp;
      flagcxC2cPlanner planner(4, 4, root, tc.get(), op, red);
      EXPECT_EQ(planner.findStrategy(), flagcxSuccess)
          << "Failed for op=" << op << " algo=" << (algo ? algo : "SEQ");
    }
  }
}

TEST(C2cPlanner,
     SequentialScatterAndGatherThreeClustersCoverAllRemoteClusters) {
  ScopedC2cEnv envGuard(nullptr);
  const std::vector<int> sizes = {2, 2, 2};
  const std::vector<std::vector<int>> interRanks = {{0, 1}, {2, 3}, {4, 5}};
  const size_t totalCount = 24;

  // Root cluster rank 0 must schedule hetero ops for BOTH cluster 1 and 2.
  {
    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner scatter(totalCount, 4, 0, tc.get(), flagcxCommOpScatter,
                             flagcxRedNoOp);
    ASSERT_EQ(scatter.findStrategy(), flagcxSuccess);
    ParsedPlan plan = exportAndParse(scatter, 0, totalCount, "seq_scatter_3c");
    ASSERT_EQ(plan.heteroSteps.size(), 1u);
    std::set<int> peers;
    for (const auto &op : plan.heteroSteps[0]) {
      EXPECT_EQ(op.isRecv, 0);
      peers.insert(op.peerRank);
    }
    EXPECT_EQ(peers, (std::set<int>{2, 4}));
  }

  {
    TestComm tc(0, sizes, interRanks);
    flagcxC2cPlanner gather(4, totalCount, 0, tc.get(), flagcxCommOpGather,
                            flagcxRedNoOp);
    ASSERT_EQ(gather.findStrategy(), flagcxSuccess);
    ParsedPlan plan = exportAndParse(gather, 0, totalCount, "seq_gather_3c");
    ASSERT_EQ(plan.heteroSteps.size(), 1u);
    std::set<int> peers;
    for (const auto &op : plan.heteroSteps[0]) {
      EXPECT_EQ(op.isRecv, 1);
      peers.insert(op.peerRank);
    }
    EXPECT_EQ(peers, (std::set<int>{2, 4}));
  }
}
