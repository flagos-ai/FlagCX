"""Compile the actual proxy identity calculation with nonzero/unknown owners."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

STUBS = r'''
#include <cassert>
#include <cstdio>
constexpr int FLAGCX_NET=1;
#define INFO(flags,...) do{(void)(flags);std::printf(__VA_ARGS__);std::puts("");}while(0)
struct flagcxHeteroComm {int rank;};
struct sendNetResources {flagcxHeteroComm*commPtr;int tpRemoteRank,channelId;bool setupConnectLogged;};
struct recvNetResources {flagcxHeteroComm*commPtr;int tpRemoteRank,channelId;bool setupConnectLogged;};
struct flagcxProxyConnection {bool send;void*transportResources;int tpRank;};
struct flagcxProxyState {int tpRank,cudaDev;};
struct Identity {int rank,peer,channel;};
Identity identity(flagcxProxyConnection*connection,flagcxProxyState*proxyState){
'''
MAIN = r'''
 return {setupRank,setupPeer,setupChannel};
}
int main(){
 flagcxHeteroComm sendComm{3},recvComm{7};
 flagcxProxyState proxy{0,1}; // Previously emitted rank=0 for both owners.
 sendNetResources send{&sendComm,4,2,false};
 recvNetResources recv{&recvComm,3,1,false};
 flagcxProxyConnection connection{true,&send,3};
 auto id=identity(&connection,&proxy);assert(id.rank==3 && id.peer==4 && id.channel==2);
 connection={false,&recv,7};
 id=identity(&connection,&proxy);assert(id.rank==7 && id.peer==3 && id.channel==1);
 // A device ordinal or request rank is not evidence of the relay's rank.
 send.commPtr=nullptr;connection={true,&send,5};
 id=identity(&connection,&proxy);assert(id.rank==-1 && id.peer==-1 && id.channel==-1);
 id=identity(&connection,nullptr);assert(id.rank==-1);
 // Missing proxy state must not discard a valid communicator identity.
 recv.setupConnectLogged=true;connection={false,&recv,7};
 id=identity(&connection,nullptr);assert(id.rank==7);
}
'''


class ProxyIdentityTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_real_proxy_identity_uses_comm_rank_and_labels_unknown_relays(self):
        source=(ROOT/'flagcx/core/proxy.cc').read_text()
        start=source.index('  const flagcxHeteroComm *setupComm =')
        end=source.index('  bool dmaBufferSupport',start)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cpp=root/'identity.cpp';cpp.write_text(STUBS+source[start:end]+MAIN)
            compiled=subprocess.run(['c++','-std=c++17','-Wall','-Wextra','-Werror',str(cpp),'-o',str(root/'identity')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            result=subprocess.run([str(root/'identity')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('rank=3 request_rank=3 proxy_device=1 peer=4 channel=2 context=local_comm',result.stdout)
            self.assertIn('rank=7 request_rank=7 proxy_device=1 peer=3 channel=1 context=local_comm',result.stdout)
            self.assertIn('rank=-1 request_rank=5 proxy_device=1 peer=-1 channel=-1 context=relay_or_unknown',result.stdout)
            self.assertIn('proxy_device=-1',result.stdout)
            self.assertEqual(len(result.stdout.splitlines()),4)


if __name__=='__main__': unittest.main()
