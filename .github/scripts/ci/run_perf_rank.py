"""Apply regular perf settings after MPI has populated each rank's environment."""

import os
import sys


CLEAN = {
    "FLAGCX_USE_HOST_COMM", "FLAGCX_USE_HETERO_COMM", "FLAGCX_CLUSTER_SPLIT_LIST",
    "FLAGCX_MEM_ENABLE", "FLAGCX_VMM_ENABLE", "FLAGCX_P2P_TRANSPORT", "FLAGCX_P2P_DISABLE",
    "FLAGCX_COMM_ID", "FLAGCX_HOSTID", "NCCL_HOSTID", "FLAGCX_DEVICE_FUNC_PATH", "FLAGCX_USE_TUNER",
    "FLAGCX_CUSTOM_OP_ENABLE", "FLAGCX_IB_PCI_RELAXED_ORDERING", "FLAGCX_CI_ATTEMPT_FAILURE_HOOK",
    "FLAGCX_DEVICE_ADAPTOR_PLUGIN", "FLAGCX_CCL_ADAPTOR_PLUGIN",
    "FLAGCX_NET_ADAPTOR_PLUGIN", "FLAGCX_PXN_DISABLE", "FLAGCX_TOPO_DETECTION_DISABLE",
    "FLAGCX_TOPO_FILE", "FLAGCX_INTERSERVER_ROUTE_FILE",
    "FLAGCX_NET_CHUNK_SIZE", "FLAGCX_NET_BUFFER_SIZE", "FLAGCX_RUNTIME_PROXY",
    "FLAGCX_P2P_CHUNK_SIZE", "FLAGCX_P2P_BUFFER_SIZE",
    "FLAGCX_FORCE_NET_SOCKET", "FLAGCX_IB_DISABLE", "FLAGCX_CI_PXN_RANKS_PER_NODE",
    "FLAGCX_IB_QPS_PER_CONNECTION", "FLAGCX_IB_SPLIT_DATA_ON_QPS",
    "FLAGCX_DMABUF_ENABLE", "FLAGCX_GDR_READ_REQUIRES_FLUSH", "FLAGCX_GDR_WRITE_REQUIRES_FLUSH",
    "FLAGCX_GDR_FLUSH_DISABLE", "FLAGCX_P2P_SCHEDULE_DISABLE", "FLAGCX_IBUC_SPLIT_DATA_ON_QPS",
    "FLAGCX_CI_PERF_SKIP_OPERATIONS", "FLAGCX_CI_PERF_VERIFY", "FLAGCX_CI_PERF_NP",
    "FLAGCX_CI_REQUIRE_GTEST_PASS", "FLAGCX_CI_PERF_UNSET", "FLAGCX_CI_PERF_PLAN_ID",
    "FLAGCX_CI_PERF_INVOCATION_ID",
    "FLAGCX_CI_PERF_OPERATION_KEY",
}
CLEAN_PREFIXES = ("FLAGCX_UNIRUNNER_", "FLAGCX_C2C_", "FLAGCX_CI_EXPECT_")


def clean_environment():
    return {k: v for k, v in os.environ.items()
            if k not in CLEAN and not k.startswith(CLEAN_PREFIXES)}


def main(args):
    separator = args.index("--")
    env = clean_environment()
    for setting in args[:separator]:
        name, value = setting.split("=", 1)
        env[name] = value
    # setEnvFile() can fill omitted selectors during the first FlagCX call.
    # Reject these before initialization, without changing libflagcx.
    env["FLAGCX_CI_PERF_UNSET"] = ",".join(sorted(CLEAN - env.keys() - {"FLAGCX_CI_PERF_UNSET"}))
    command = args[separator + 1:]
    os.execve(command[0], command, env)


if __name__ == "__main__":
    main(sys.argv[1:])
