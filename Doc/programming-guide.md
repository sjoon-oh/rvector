# RVector programming guide: using the search service

RVector runs as a search **service**: `KcSearchServer` loads an index once and answers batches of
query vectors sent over gRPC. A client only sends query rows and receives the top-k ids and
distances; where the index data lives (local file or a remote `kcstore`) is the server's business.

```
client ──gRPC KcSearch──▶ KcSearchServer (RVector index) ──▶ top-k ids + distances
                                   │
                                   └─ posting data: local file, or a kcstore (KcDataMode=grpc)
```

## 1. Start the service

Build with `kc/build_kc.sh` (binaries in `Release-kc/`), then start one server per index. The
binary matches the element type of the index: `KcSearchServer` (uint8), `KcSearchServerInt8`,
`KcSearchServerFloat` (float32).

```bash
Release-kc/KcSearchServerFloat --index /path/to/index --output /path/to/new-log-dir \
    --listen unix:/tmp/rvector.sock --gpu-target-mb 32768 --k 10 --max-batch 10000
```

- `--listen` is `unix:/path` (same machine) or `ipv4:0.0.0.0:PORT` (network).
- `--k` is the number of results per query, `--max-batch` the largest batch one call may carry.
- Search settings (`--h`, `--max-check`, `--cache-rows`, ...) and `--param Name=Value` index
  parameters are those of the benchmark driver; `kc/run_matrix.sh` shows complete commands. To
  read postings from a remote store, add `--param KcDataMode=grpc --param KcStoreAddress=URI`.
- The server stops on SIGINT / SIGTERM or when a client calls `Shutdown`.

## 2. The API (`kcnet/proto/kcnet.proto`, package `kcnet`, service `KcSearch`)

| RPC | Request | Reply |
|---|---|---|
| `Info` | — | `system`, `dtype` (0 float32, 1 uint8, 2 int8), `dim`, `k`, `max_batch` |
| `Search` | `batch_id`, `count`, `queries` | `batch_id`, `count`, `k`, `ids`, `dists`, `service_ns`, `search_ns` |
| `Shutdown` | — | — (the server leaves its serve loop) |

- `queries`: `count` rows of `dim` elements of `dtype`, row-major, as raw bytes.
- `ids`: `count × k` int32, row-major; `-1` means no result. `dists`: `count × k` float32, the
  index's distance (smaller is closer). `service_ns`: time inside the service, `search_ns`: the
  search itself.
- Call `Info` once and shape the queries from it (`dtype`, `dim`, at most `max_batch` rows).

## 3. Python client

Generate the stubs once (`pip install grpcio grpcio-tools numpy`):

```bash
python -m grpc_tools.protoc -I kcnet/proto --python_out=. --grpc_python_out=. \
    kcnet/proto/kcnet.proto
```

```python
import grpc
import numpy as np

import kcnet_pb2
import kcnet_pb2_grpc

DTYPES = {0: np.float32, 1: np.uint8, 2: np.int8}

# Large batches: lift the client's 4 MB default message limit.
options = [("grpc.max_send_message_length", -1), ("grpc.max_receive_message_length", -1)]
channel = grpc.insecure_channel("unix:/tmp/rvector.sock", options=options)  # or "host:port"
stub = kcnet_pb2_grpc.KcSearchStub(channel)

# 1) What the service expects.
info = stub.Info(kcnet_pb2.InfoRequest())
print(f"{info.system}: dim={info.dim} k={info.k} max_batch={info.max_batch}")

# 2) One batch of queries (here random rows), sent as raw bytes.
queries = np.random.rand(4, info.dim).astype(DTYPES[info.dtype])
reply = stub.Search(kcnet_pb2.SearchRequest(batch_id=1, count=len(queries),
                                            queries=queries.tobytes()))

# 3) Results: count x k ids (-1 = none) and distances.
ids = np.frombuffer(reply.ids, dtype=np.int32).reshape(reply.count, reply.k)
dists = np.frombuffer(reply.dists, dtype=np.float32).reshape(reply.count, reply.k)
print(ids[0], dists[0], f"service {reply.service_ns / 1e6:.2f} ms")
```

## 4. C++ client (toy)

Uses the code generated from `kcnet.proto` (kcnet builds it: `kcnet/build/generated/`,
`libkcnet_proto.so`) and gRPC C++. It assumes a float32 service.

```cpp
#include <cstdio>
#include <vector>

#include <grpcpp/grpcpp.h>
#include "kcnet.grpc.pb.h"

int main()
{
    auto stub = kcnet::KcSearch::NewStub(
        grpc::CreateChannel("unix:/tmp/rvector.sock", grpc::InsecureChannelCredentials()));

    // What the service expects.
    grpc::ClientContext infoContext;
    kcnet::InfoReply info;
    if (!stub->Info(&infoContext, kcnet::InfoRequest(), &info).ok()) return 1;

    // Two float32 queries (all zeros), sent as raw bytes.
    std::vector<float> queries(2 * info.dim(), 0.0f);
    kcnet::SearchRequest request;
    request.set_batch_id(1);
    request.set_count(2);
    request.set_queries(queries.data(), queries.size() * sizeof(float));

    grpc::ClientContext searchContext;
    kcnet::SearchReply reply;
    if (!stub->Search(&searchContext, request, &reply).ok()) return 1;

    // count x k ids, row-major (-1 = no result).
    const auto* ids = reinterpret_cast<const int32_t*>(reply.ids().data());
    for (uint32_t q = 0; q < reply.count(); ++q)
        std::printf("query %u: top-1 id %d\n", q, ids[q * reply.k()]);
    return 0;
}
```

## 5. Notes

- One batch per call, at most `max_batch` rows; more rows per call means fewer round trips.
- The server searches one batch at a time on one search thread; concurrent calls wait in arrival
  order. Send several batches concurrently only to hide network time.
- `batch_id` is returned unchanged; use it to match replies to requests.
- Queries must have the index's `dtype` and `dim`; the server does not convert them.

## 6. Serving another search engine (server side)

The service side is a small C library, `kcnet/include/kc_serve.h` (`libkcserve.so`). Any engine
becomes the same `KcSearch` service with this loop (`KcSearchServer` is exactly this around the
RVector index):

```cpp
#include <cstdint>
#include <vector>

#include <kc_serve.h>

// Your engine: count query rows in, count x k ids and distances out.
void MySearch(const void* queries, uint32_t count, int32_t* ids, float* dists);

// Serves MySearch as the KcSearch service until a client calls Shutdown.
int Serve()
{
    kc_search_info info = {KC_DTYPE_FLOAT32, /*dim*/ 768, /*k*/ 10, /*max_batch*/ 10000,
                           "myengine"};
    kc_server* server = nullptr;
    char error[256];
    if (kc_server_start("unix:/tmp/rvector.sock", &info, nullptr, &server, error,
                        sizeof(error)) != 0)
        return 1;                                       // error holds the reason

    std::vector<int32_t> ids;
    std::vector<float> dists;
    kc_search_batch batch;
    while (kc_server_next(server, &batch) == 0)         // blocks; 1 = Shutdown or stop
    {
        ids.assign(size_t(batch.count) * info.k, -1);   // count x k results, -1 = none
        dists.assign(ids.size(), 0.0f);
        // batch.queries: batch.count rows of info.dim floats, valid until the reply.
        MySearch(batch.queries, batch.count, ids.data(), dists.data());
        kc_server_reply(server, &batch, ids.data(), dists.data());   // copies the arrays
    }
    kc_server_stop(server);
    return 0;
}
```

Call `kc_server_next` and `kc_server_reply` from one thread. `kc_server_stop` wakes a blocked
`kc_server_next` and frees the server, so never call it between `next` and `reply` of a batch.
