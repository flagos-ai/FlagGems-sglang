#include "flagcx.h"
#include "flagcx_device_api.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <musa_runtime.h>

namespace {
constexpr int kCapacity = 4096;
constexpr int kHeader = 16;
constexpr unsigned char kUnused = 0xdf;

int packetSize(int frame, int rank) {
  switch ((frame + rank) % 3) {
    case 0:
      return kCapacity;
    case 1:
      return kHeader;
    default:
      return kHeader + 128;
  }
}

unsigned char packetByte(int frame, int rank, int byte) {
  return (frame * 17 + rank * 13 + byte) % 211;
}


flagcxResult_t checkMusa(musaError_t status) {
  if (status == musaSuccess)
    return flagcxSuccess;
  std::fprintf(stderr, "%s\n", musaGetErrorString(status));
  return flagcxUnhandledDeviceError;
}

}


struct Pair {
  flagcxComm_t host{};
  flagcxDevComm_t dev{};
  flagcxDevMem_t input{}, output{};
  flagcxWindow_t sendWindow{}, recvWindow{};
  void *send{}, *recv{};
  musaStream_t stream{};
  int rank, peer;
};
#define CX(step) do { auto code=(step); if(code!=flagcxSuccess) { std::fprintf(stderr,"%s failed %d\n",#step,int(code)); return int(code); } } while(0)
#define MUSA(step) CX(checkMusa(step))
extern "C" int openPair(flagcxComm_t host, void *stream, int rank, int peer, Pair **out) {
  auto *p = new Pair{};
  *out = p;
  p->host=host; p->stream=static_cast<musaStream_t>(stream); p->rank=rank; p->peer=peer;
  flagcxDevCommRequirements req = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.interForceEnable=true; req.interContextCount=1; req.interSignalCount=2;
  CX(flagcxDevCommCreate(host,&req,&p->dev));
  CX(flagcxMemAlloc(&p->send,kCapacity,flagcxMemCCL));
  CX(flagcxMemAlloc(&p->recv,kCapacity,flagcxMemCCL));
  CX(flagcxCommWindowRegister(host,p->send,kCapacity,&p->sendWindow,FLAGCX_WIN_ASYMMETRIC,flagcxMemCCL));
  CX(flagcxCommWindowRegister(host,p->recv,kCapacity,&p->recvWindow,FLAGCX_WIN_ASYMMETRIC,flagcxMemCCL));
  CX(flagcxDevMemCreate(host,p->send,kCapacity,p->sendWindow,&p->input));
  CX(flagcxDevMemCreate(host,p->recv,kCapacity,p->recvWindow,&p->output));
  return 0;
}

extern "C" int closePair(Pair *p) {
  MUSA(musaStreamSynchronize(p->stream));
  CX(flagcxDevMemDestroy(p->host,p->input));
  CX(flagcxDevMemDestroy(p->host,p->output));
  CX(flagcxCommWindowDeregister(p->host,p->sendWindow,flagcxMemCCL));
  CX(flagcxCommWindowDeregister(p->host,p->recvWindow,flagcxMemCCL));
  return 0;
}
extern "C" int freePair(Pair *p) {
  CX(flagcxMemFree(p->send,flagcxMemCCL));
  CX(flagcxMemFree(p->recv,flagcxMemCCL));
  CX(flagcxDevCommDestroy(p->host,p->dev));
  delete p;
  return 0;
}

extern "C" int primeReceive(Pair *pair) {
  return checkMusa(musaMemsetAsync(pair->recv, kUnused, kCapacity, pair->stream));
}


extern "C" int checkReceive(Pair *pair, int frame) {
  std::array<unsigned char, kCapacity> actual{};
  MUSA(musaMemcpyAsync(actual.data(), pair->recv, kCapacity,
                       musaMemcpyDeviceToHost, pair->stream));
  MUSA(musaStreamSynchronize(pair->stream));
  const int size = packetSize(frame, pair->peer);
  for (int i = 0; i < kCapacity; ++i) {
    const auto expected = i < size ? packetByte(frame, pair->peer, i) : kUnused;
    if (actual[i] != expected) {
      std::fprintf(stderr, "rank=%d frame=%d byte=%d actual=%u expected=%u\n",
                   pair->rank, frame, i, unsigned(actual[i]), unsigned(expected));
      return 1;
    }
  }
  return 0;
}

// Public FlagCX device views over the same host-registered windows.
extern "C" int getDeviceViews(Pair *pair, void **comm, void **send_memory,
                                void **receive_memory, void **send_payload) {
  CX(flagcxDevCommGetDevicePtr(pair->dev, comm));
  CX(flagcxDevMemGetDevicePtr(pair->input, send_memory));
  CX(flagcxDevMemGetDevicePtr(pair->output, receive_memory));
  *send_payload = pair->send;
  return 0;
}

extern "C" int freeDeviceViews(Pair *pair) {
  MUSA(musaStreamSynchronize(pair->stream));
  CX(flagcxDevMemFreeDevicePtr(pair->input));
  CX(flagcxDevMemFreeDevicePtr(pair->output));
  CX(flagcxDevCommFreeDevicePtr(pair->dev));
  return 0;
}

// Bootstrap the host communicator using the SDK's unique-ID type.
extern "C" size_t uniqueIdSize() {
  return sizeof(flagcxUniqueId);
}

extern "C" int makeUniqueId(void *buffer) {
  flagcxUniqueId id{};
  CX(flagcxGetUniqueId(&id));
  std::memcpy(buffer, &id, sizeof(id));
  return 0;
}

extern "C" int openComm(int world, int rank, const void *buffer,
                        flagcxComm_t *comm) {
  flagcxUniqueId id{};
  std::memcpy(&id, buffer, sizeof(id));
  CX(flagcxCommInitRank(comm, world, &id, rank));
  return 0;
}

extern "C" int closeComm(flagcxComm_t comm) {
  return static_cast<int>(flagcxCommDestroy(comm));
}
