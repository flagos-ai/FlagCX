// SPDX-License-Identifier: Apache-2.0
// Perf-only NET v8 adapter: preserve SHCA transport and properties, translating
// every device-index entry point through a verified, per-process rail map.
#include "hygon_native_net_v8.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>

extern "C" ncclNet_v8_t ncclNetPlugin_v8;
namespace {
std::mutex initMutex;
ncclNet_v8_t *vendor = nullptr;
std::vector<int> devices;
ncclResult_t initStatus = ncclInvalidUsage;
bool initialized = false;

const char *env(const char *key) {
  const char *value = std::getenv(key);
  return value ? value : "";
}
std::string quote(const char *s) {
  std::string out = "\"";
  for (; s && *s; ++s) {
    const unsigned char c = *s;
    if (c == '\\' || c == '"')
      out += '\\';
    if (c < 32) {
      char code[7];
      std::snprintf(code, sizeof(code), "\\u%04x", c);
      out += code;
    } else
      out += static_cast<char>(c);
  }
  return out + '"';
}
bool number(const std::string &text, uint64_t &value) {
  if (text.empty() || text[0] == '0')
    return false;
  value = 0;
  for (char c : text) {
    if (c < '0' || c > '9' || value > (UINT64_MAX - (c - '0')) / 10)
      return false;
    value = value * 10 + c - '0';
  }
  return true;
}
ncclResult_t properties(int dev, ncclNetProperties_v8_t *props) {
  if (!props || dev < 0 || static_cast<size_t>(dev) >= devices.size())
    return ncclInvalidArgument;
  return vendor->getProperties(devices[dev], props);
}
ncclResult_t count(int *n) {
  if (!n || initStatus != ncclSuccess)
    return ncclInvalidUsage;
  *n = static_cast<int>(devices.size());
  return ncclSuccess;
}
ncclResult_t listen(int dev, void *handle, void **comm) {
  if (dev < 0 || static_cast<size_t>(dev) >= devices.size())
    return ncclInvalidArgument;
  return vendor->listen(devices[dev], handle, comm);
}
ncclResult_t connect(int dev, void *handle, void **comm,
                     ncclNetDeviceHandle_v8_t **deviceComm) {
  if (dev < 0 || static_cast<size_t>(dev) >= devices.size())
    return ncclInvalidArgument;
  return vendor->connect(devices[dev], handle, comm, deviceComm);
}
ncclResult_t init(ncclDebugLogger_t logger);
void stage(const char *name, ncclResult_t result, const char *detail = "") {
  if (result != ncclSuccess ||
      std::strcmp(env("FLAGCX_PERF_INFO_DIAGNOSTIC"), "1") == 0)
    std::fprintf(stderr,
                 "FLAGCX_NATIVE_INIT {\"rank\":%s,\"stage\":%s,\"result\":%d,"
                 "\"detail\":%s}\n",
                 quote(env("OMPI_COMM_WORLD_RANK")).c_str(),
                 quote(name).c_str(), result, quote(detail).c_str());
}
ncclResult_t loadVendor(ncclDebugLogger_t logger) {
  const char *path = env("FLAGCX_PERF_SHCA_VENDOR");
  if (path[0] != '/') {
    stage("load", ncclInvalidArgument, "Vendor path must be absolute");
    return ncclInvalidArgument;
  }
  stage("load.begin", ncclSuccess, path);
  // Retain the handle for the lifetime of forwarded communication objects.
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    stage("load.end", ncclSystemError, dlerror());
    return ncclSystemError;
  }
  stage("load.end", ncclSuccess, path);
  vendor = static_cast<ncclNet_v8_t *>(dlsym(library, "ncclNetPlugin_v8"));
  if (!vendor)
    vendor = static_cast<ncclNet_v8_t *>(dlsym(library, "rcclNetPlugin_v8"));
  if (!vendor) {
    stage("symbol", ncclInvalidUsage, "Missing vendor NET v8 symbol");
    return ncclInvalidUsage;
  }
  if (vendor == &ncclNetPlugin_v8) {
    stage("symbol", ncclInvalidUsage, "Recursive adapter symbol binding");
    return ncclInvalidUsage;
  }
  if (!vendor->init) {
    stage("callbacks", ncclInvalidUsage, "init");
    return ncclInvalidUsage;
  }
  Dl_info owner = {};
  dladdr(vendor, &owner);
  stage("symbol", ncclSuccess, owner.dli_fname ? owner.dli_fname : path);
  // Compatibility plugins may populate their callback table inside init.
  // Never inspect/copy those callbacks before this call succeeds.
  stage("vendor_init.begin", ncclSuccess);
  ncclResult_t result = vendor->init(logger);
  stage("vendor_init.end", result);
  if (result != ncclSuccess)
    return result;
#define REQUIRE_CALLBACK(member)                                               \
  if (!vendor->member) {                                                       \
    stage("callbacks", ncclInvalidUsage, #member);                             \
    return ncclInvalidUsage;                                                   \
  }
  REQUIRE_CALLBACK(devices)
  REQUIRE_CALLBACK(getProperties)
  REQUIRE_CALLBACK(listen)
  REQUIRE_CALLBACK(connect)
  REQUIRE_CALLBACK(accept)
  REQUIRE_CALLBACK(regMr)
  REQUIRE_CALLBACK(deregMr)
  REQUIRE_CALLBACK(isend)
  REQUIRE_CALLBACK(irecv)
  REQUIRE_CALLBACK(iflush)
  REQUIRE_CALLBACK(test)
  REQUIRE_CALLBACK(closeSend)
  REQUIRE_CALLBACK(closeRecv)
  REQUIRE_CALLBACK(closeListen)
#undef REQUIRE_CALLBACK
  stage("callbacks", ncclSuccess);
  return ncclSuccess;
}
ncclResult_t setup(ncclDebugLogger_t logger) {
  ncclResult_t result = loadVendor(logger);
  if (result != ncclSuccess)
    return result;
  int n = 0;
  stage("devices.begin", ncclSuccess);
  result = vendor->devices(&n);
  stage("devices.end", result);
  if (result != ncclSuccess)
    return result;
  if (n <= 0 || n > 256) {
    stage("devices.validate", ncclInvalidUsage, "Device count outside 1..256");
    return ncclInvalidUsage;
  }
  std::vector<ncclNetProperties_v8_t> props(n);
  for (int i = 0; i < n; ++i) {
    stage("properties.begin", ncclSuccess);
    result = vendor->getProperties(i, &props[i]);
    stage("properties.end", result);
    if (result != ncclSuccess)
      return result;
  }
  std::string spec = env("FLAGCX_PERF_SHCA_RAILS");
  stage("mapping.begin", ncclSuccess, spec.c_str());
  if (spec.empty())
    return ncclInvalidArgument;
  std::vector<int> mapping;
  size_t start = 0;
  while (start < spec.size()) {
    const size_t end = spec.find(',', start);
    std::string item =
        spec.substr(start, end == std::string::npos ? end : end - start);
    size_t a = item.find(':'),
           b = item.find(':', a == std::string::npos ? a : a + 1);
    uint64_t port = 0, guid = 0;
    if (a == std::string::npos || b == std::string::npos ||
        !number(item.substr(a + 1, b - a - 1), port) ||
        !number(item.substr(b + 1), guid))
      return ncclInvalidArgument;
    int found = -1;
    for (int i = 0; i < n; ++i) {
      if (props[i].name && item.substr(0, a) == props[i].name &&
          port == static_cast<uint64_t>(props[i].port) &&
          guid == props[i].guid) {
        if (found != -1)
          return ncclInvalidUsage;
        found = i;
      }
    }
    if (found == -1) {
      std::fprintf(stderr, "Native rail identity not found: %s\n",
                   item.c_str());
      for (int i = 0; i < n; ++i)
        std::fprintf(stderr, "Vendor NIC dev=%d name=%s port=%d guid=%llu\n", i,
                     props[i].name ? props[i].name : "(null)", props[i].port,
                     static_cast<unsigned long long>(props[i].guid));
      return ncclInvalidUsage;
    }
    for (int existing : mapping)
      if (found == existing)
        return ncclInvalidUsage;
    mapping.push_back(found);
    if (end == std::string::npos)
      break;
    start = end + 1;
    if (start == spec.size())
      return ncclInvalidArgument;
  }
  // Do not silently hide an unexpected device exposed by the vendor filter.
  if (mapping.size() != static_cast<size_t>(n))
    return ncclInvalidUsage;
  devices = mapping;
  stage("mapping", ncclSuccess, spec.c_str());
  if (std::strcmp(env("FLAGCX_PERF_INFO_DIAGNOSTIC"), "1") == 0) {
    const char *rank = env("OMPI_COMM_WORLD_RANK");
    const char *host = env("FLAGCX_HOSTID");
    if (!*rank || (std::strcmp(host, "flagcx-perf-node0") &&
                   std::strcmp(host, "flagcx-perf-node1")))
      return ncclInvalidUsage;
    for (size_t i = 0; i < devices.size(); ++i) {
      const auto &p = props[devices[i]];
      std::fprintf(stderr,
                   "FLAGCX_NATIVE_RAIL {\"rank\":%s,\"node\":%c,"
                   "\"logical\":%zu,\"vendor_dev\":%d,\"hca\":%s,\"port\":%d,"
                   "\"guid\":\"%llu\",\"pci\":%s}\n",
                   rank, host[std::strlen(host) - 1], i, devices[i],
                   quote(p.name).c_str(), p.port,
                   static_cast<unsigned long long>(p.guid),
                   quote(p.pciPath).c_str());
    }
  }
  // RCCL initializes the plugin before reading its operational callbacks.
  // Publish the complete table only after vendor initialization and mapping.
  ncclNet_v8_t table = *vendor;
  table.name = "FlagCX_SHCA_Rails_v8";
  table.init = init;
  table.devices = count;
  table.getProperties = properties;
  table.listen = listen;
  table.connect = connect;
  ncclNetPlugin_v8 = table;
  return ncclSuccess;
}
ncclResult_t init(ncclDebugLogger_t logger) {
  std::lock_guard<std::mutex> lock(initMutex);
  if (!initialized) {
    initStatus = setup(logger);
    initialized = true;
    stage("initialize.end", initStatus);
    if (initStatus != ncclSuccess)
      std::fprintf(stderr,
                   "Hygon native rail adapter initialization failed: %d\n",
                   initStatus);
  }
  return initStatus;
}
constexpr ncclNet_v8_t initialTable() {
  ncclNet_v8_t table = {};
  table.name = "FlagCX_SHCA_Rails_v8";
  table.init = init;
  return table;
}
} // namespace
extern "C" {
ncclNet_v8_t ncclNetPlugin_v8 = initialTable();
}
