#ifndef FLAGCX_UNIRUNNER_TOPOLOGY_H_
#define FLAGCX_UNIRUNNER_TOPOLOGY_H_

// Shared by the collective initializer and runner. No GPU API is needed to
// parse/validate a plan, so the persistent contract is also tested on the CPU.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

struct flagcxUniRunnerTopology {
  struct Route {
    int src, dst, sendPort, recvPort;
    std::string sendHca, recvHca;
    uint64_t sendGuid, recvGuid;
  };
  uint64_t hash = 0;
  std::vector<uint64_t> buses;
  std::vector<int> nodes, lanePeers;
  std::vector<std::vector<int>> rings, groups;
  std::vector<Route> routes;

  static uint64_t fingerprint(const std::string &text) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (unsigned char c : text) {
      h ^= c;
      h *= UINT64_C(1099511628211);
    }
    return h;
  }
  static uint64_t unsignedString(const std::string &s, int base = 10) {
    if (s.empty() || s[0] == '-' || s[0] == '+' || s[0] == ' ')
      throw std::invalid_argument("invalid topology integer");
    size_t used = 0;
    uint64_t n = std::stoull(s, &used, base);
    if (used != s.size())
      throw std::invalid_argument("invalid topology integer");
    return n;
  }
  static int integer(const nlohmann::json &v) {
    if (!v.is_number_integer() || v.is_boolean())
      throw std::invalid_argument("topology integer required");
    int64_t n = v.get<int64_t>();
    if (n < 0 || n > 32)
      throw std::invalid_argument("topology integer range");
    return static_cast<int>(n);
  }
  static std::vector<int> integers(const nlohmann::json &a) {
    if (!a.is_array() || a.size() > 32)
      throw std::invalid_argument("topology array required");
    std::vector<int> out;
    for (const auto &v : a)
      out.push_back(integer(v));
    return out;
  }
  static bool permutation(const std::vector<int> &a, int n) {
    std::set<int> s(a.begin(), a.end());
    return a.size() == static_cast<size_t>(n) && s.size() == a.size() &&
           *s.begin() == 0 && *s.rbegin() == n - 1;
  }
  static flagcxUniRunnerTopology parse(const nlohmann::json &envelope) {
    flagcxUniRunnerTopology out;
    const auto &p = envelope.at("plan");
    if (integer(envelope.at("schema_version")) != 1 || !p.is_object())
      throw std::invalid_argument("topology schema");
    if (integer(p.at("pipeline_version")) != 1)
      throw std::invalid_argument("topology pipeline version");
    for (const char *field : {"buses", "rings", "groups", "links", "routes"})
      if (!p.at(field).is_array())
        throw std::invalid_argument("topology container must be an array");
    out.hash = unsignedString(envelope.at("hash").get<std::string>());
    if (!out.hash || out.hash != fingerprint(p.dump()))
      throw std::invalid_argument("topology fingerprint mismatch");
    for (const auto &v : p.at("buses"))
      out.buses.push_back(unsignedString(v.get<std::string>(), 16));
    const int n = static_cast<int>(out.buses.size());
    if (n < 2 || n > 32 ||
        std::set<uint64_t>(out.buses.begin(), out.buses.end()).size() !=
            out.buses.size())
      throw std::invalid_argument("topology GPU identities");
    out.nodes = integers(p.at("nodes"));
    out.lanePeers = integers(p.at("lane_peers"));
    if (out.nodes.size() != out.buses.size() || !permutation(out.lanePeers, n))
      throw std::invalid_argument("topology rank mapping");
    std::vector<std::vector<int>> links;
    for (const auto &a : p.at("links"))
      links.push_back(integers(a));
    if (links.size() != static_cast<size_t>(n))
      throw std::invalid_argument("topology link matrix");
    for (const auto &a : links)
      if (a.size() != static_cast<size_t>(n))
        throw std::invalid_argument("topology link row");
    for (int r = 0; r < n; ++r)
      for (int peer = 0; peer < n; ++peer)
        if (links[r][peer] != links[peer][r] ||
            (r == peer && links[r][peer] != 0))
          throw std::invalid_argument("topology asymmetric link");
    for (int r = 0; r < n; ++r)
      if (out.lanePeers[out.lanePeers[r]] != r)
        throw std::invalid_argument("topology lane pairing must be symmetric");
    for (const auto &a : p.at("rings")) {
      auto ring = integers(a);
      if (!permutation(ring, n))
        throw std::invalid_argument("invalid topology ring");
      for (int i = 0; i < n; ++i) {
        int src = ring[i], dst = ring[(i + 1) % n];
        if (out.nodes[src] == out.nodes[dst] && links[src][dst] == 0)
          throw std::invalid_argument("topology ring uses a slow local edge");
      }
      out.rings.push_back(std::move(ring));
    }
    if (out.rings.empty() || out.rings.size() > 32)
      throw std::invalid_argument("topology ring count");
    std::vector<int> members;
    for (const auto &a : p.at("groups")) {
      auto group = integers(a);
      if (group.empty())
        throw std::invalid_argument("empty topology group");
      members.insert(members.end(), group.begin(), group.end());
      out.groups.push_back(std::move(group));
    }
    if (!permutation(members, n))
      throw std::invalid_argument("invalid topology groups");
    for (const auto &group : out.groups)
      for (size_t i = 0; i < group.size(); ++i) {
        int rank = group[i], next = group[(i + 1) % group.size()];
        if (out.nodes[rank] != out.nodes[group.front()] ||
            (group.size() > 1 && links[rank][next] == 0))
          throw std::invalid_argument(
              "topology group uses a slow/nonlocal edge");
      }
    if (out.groups.size() != 1 && out.groups.size() != 2)
      throw std::invalid_argument("unsupported topology group count");
    if (out.groups.size() == 2) {
      if (out.groups[0].size() != out.groups[1].size())
        throw std::invalid_argument("unequal topology groups");
      for (const auto &group : out.groups)
        for (int rank : group)
          if (std::find(group.begin(), group.end(), out.lanePeers[rank]) !=
                  group.end() ||
              (out.nodes[rank] == out.nodes[out.lanePeers[rank]] &&
               links[rank][out.lanePeers[rank]] == 0))
            throw std::invalid_argument("topology lane must cross groups");
    }
    std::set<std::pair<int, int>> edges;
    for (const auto &a : p.at("routes")) {
      Route edge{integer(a.at("src")),
                 integer(a.at("dst")),
                 integer(a.at("send_port")),
                 integer(a.at("recv_port")),
                 a.at("send_hca").get<std::string>(),
                 a.at("recv_hca").get<std::string>(),
                 unsignedString(a.at("send_guid").get<std::string>()),
                 unsignedString(a.at("recv_guid").get<std::string>())};
      if (edge.src >= n || edge.dst >= n ||
          out.nodes[edge.src] == out.nodes[edge.dst] || !edge.sendPort ||
          !edge.recvPort || edge.sendHca.empty() || edge.recvHca.empty() ||
          !edge.sendGuid || !edge.recvGuid || edge.sendGuid == edge.recvGuid ||
          (edge.sendHca == edge.recvHca && edge.sendPort == edge.recvPort) ||
          !edges.emplace(edge.src, edge.dst).second)
        throw std::invalid_argument("invalid topology NET route");
      out.routes.push_back(std::move(edge));
    }
    for (int r = 0; r < n; ++r)
      for (int peer = 0; peer < n; ++peer)
        if (out.nodes[r] != out.nodes[peer] && !edges.count({r, peer}))
          throw std::invalid_argument("missing topology NET route");
    return out;
  }
  const Route *route(int src, int dst) const {
    for (const auto &r : routes)
      if (r.src == src && r.dst == dst)
        return &r;
    return nullptr;
  }
};
#endif
