# RVector 프로그래밍 가이드

RVector는 검색 **서비스**로 동작한다. `KcSearchServer`가 인덱스를 한 번 적재하고, gRPC로 들어오는
쿼리 벡터 묶음(batch)에 답한다. 클라이언트는 쿼리 행만 보내고 top-k id와 거리를 받는다. 인덱스
데이터가 어디에 있는지(로컬 파일 또는 원격 `kcstore`)는 서버가 처리한다.

```
client ──gRPC KcSearch──▶ KcSearchServer (RVector index) ──▶ top-k id + 거리
                                   │
                                   └─ posting 데이터: 로컬 파일 또는 kcstore (KcDataMode=grpc)
```

## 1. 서비스 시작

`kc/build_kc.sh`로 빌드한 뒤(실행 파일은 `Release-kc/`), 인덱스마다 서버를 하나씩 띄운다. 실행
파일은 인덱스의 원소 형식에 맞춘다: `KcSearchServer`(uint8), `KcSearchServerInt8`,
`KcSearchServerFloat`(float32).

```bash
Release-kc/KcSearchServerFloat --index /path/to/index --output /path/to/new-log-dir \
    --listen unix:/tmp/rvector.sock --gpu-target-mb 32768 --k 10 --max-batch 10000
```

- `--listen`은 `unix:/path`(같은 기계) 또는 `ipv4:0.0.0.0:PORT`(네트워크)이다.
- `--k`는 쿼리당 결과 수, `--max-batch`는 호출 하나가 담을 수 있는 가장 큰 batch이다.
- 검색 설정(`--h`, `--max-check`, `--cache-rows`, ...)과 `--param Name=Value` 인덱스 파라미터는
  벤치마크 드라이버와 같다. 전체 명령은 `kc/run_matrix.sh`에 있다. 원격 저장소에서 posting을
  읽으려면 `--param KcDataMode=grpc --param KcStoreAddress=URI`를 더한다.
- 서버는 SIGINT / SIGTERM을 받거나 클라이언트가 `Shutdown`을 호출하면 멈춘다.

## 2. API (`kcnet/proto/kcnet.proto`, package `kcnet`, service `KcSearch`)

| RPC | 요청 | 응답 |
|---|---|---|
| `Info` | — | `system`, `dtype`(0 float32, 1 uint8, 2 int8), `dim`, `k`, `max_batch` |
| `Search` | `batch_id`, `count`, `queries` | `batch_id`, `count`, `k`, `ids`, `dists`, `service_ns`, `search_ns` |
| `Shutdown` | — | —(서버가 serve 루프를 빠져나감) |

- `queries`: `dtype` 원소 `dim`개로 된 행 `count`개를 행 우선(row-major) 순서의 raw 바이트로 담는다.
- `ids`: `count × k`개의 int32, 행 우선이며 `-1`은 결과 없음을 뜻한다. `dists`: `count × k`개의
  float32로, 인덱스의 거리이다(작을수록 가깝다). `service_ns`는 서비스 안에서 걸린 시간,
  `search_ns`는 검색 자체에 걸린 시간이다.
- `Info`를 한 번 호출하고 그 값(`dtype`, `dim`, 최대 `max_batch`행)에 맞춰 쿼리를 만든다.

## 3. Python 클라이언트

stub를 한 번 생성한다(`pip install grpcio grpcio-tools numpy`).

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

# 큰 batch: 클라이언트의 기본 메시지 한도 4 MB를 없앤다.
options = [("grpc.max_send_message_length", -1), ("grpc.max_receive_message_length", -1)]
channel = grpc.insecure_channel("unix:/tmp/rvector.sock", options=options)  # 또는 "host:port"
stub = kcnet_pb2_grpc.KcSearchStub(channel)

# 1) 서비스가 기대하는 형식
info = stub.Info(kcnet_pb2.InfoRequest())
print(f"{info.system}: dim={info.dim} k={info.k} max_batch={info.max_batch}")

# 2) 쿼리 batch 하나(여기서는 임의의 행)를 raw 바이트로 보낸다.
queries = np.random.rand(4, info.dim).astype(DTYPES[info.dtype])
reply = stub.Search(kcnet_pb2.SearchRequest(batch_id=1, count=len(queries),
                                            queries=queries.tobytes()))

# 3) 결과: count x k개의 id(-1 = 없음)와 거리
ids = np.frombuffer(reply.ids, dtype=np.int32).reshape(reply.count, reply.k)
dists = np.frombuffer(reply.dists, dtype=np.float32).reshape(reply.count, reply.k)
print(ids[0], dists[0], f"service {reply.service_ns / 1e6:.2f} ms")
```

## 4. C++ 클라이언트

`kcnet.proto`에서 생성한 코드(kcnet이 빌드한다: `kcnet/build/generated/`, `libkcnet_proto.so`)와
gRPC C++를 쓴다. float32 서비스를 가정한다.

```cpp
#include <cstdio>
#include <vector>

#include <grpcpp/grpcpp.h>
#include "kcnet.grpc.pb.h"

int main()
{
    auto stub = kcnet::KcSearch::NewStub(
        grpc::CreateChannel("unix:/tmp/rvector.sock", grpc::InsecureChannelCredentials()));

    // 서비스가 기대하는 형식
    grpc::ClientContext infoContext;
    kcnet::InfoReply info;
    if (!stub->Info(&infoContext, kcnet::InfoRequest(), &info).ok()) return 1;

    // float32 쿼리 두 개(모두 0)를 raw 바이트로 보낸다.
    std::vector<float> queries(2 * info.dim(), 0.0f);
    kcnet::SearchRequest request;
    request.set_batch_id(1);
    request.set_count(2);
    request.set_queries(queries.data(), queries.size() * sizeof(float));

    grpc::ClientContext searchContext;
    kcnet::SearchReply reply;
    if (!stub->Search(&searchContext, request, &reply).ok()) return 1;

    // count x k개의 id, 행 우선(-1 = 결과 없음)
    const auto* ids = reinterpret_cast<const int32_t*>(reply.ids().data());
    for (uint32_t q = 0; q < reply.count(); ++q)
        std::printf("query %u: top-1 id %d\n", q, ids[q * reply.k()]);
    return 0;
}
```

## 5. 참고

- 호출 하나에 batch 하나, 최대 `max_batch`행을 보낸다. 호출당 행이 많을수록 왕복 횟수가 줄어든다.
- 서버는 검색 스레드 하나에서 batch를 하나씩 검색하며, 동시에 들어온 호출은 도착 순서대로 기다린다.
  여러 batch를 동시에 보내는 것은 네트워크 시간을 가리는 용도로만 쓴다.
- `batch_id`는 그대로 돌려준다. 응답과 요청을 짝지을 때 쓴다.
- 쿼리는 인덱스의 `dtype`과 `dim`을 따라야 한다. 서버는 쿼리를 변환하지 않는다.

## 6. 다른 검색 엔진을 서비스로 제공하기 (서버 쪽)

서비스 쪽은 작은 C 라이브러리 `kcnet/include/kc_serve.h`(`libkcserve.so`)이다. 어떤 엔진이든 아래
루프로 같은 `KcSearch` 서비스가 된다(`KcSearchServer`는 RVector 인덱스를 바로 이 루프로 감싼
것이다).

```cpp
#include <cstdint>
#include <vector>

#include <kc_serve.h>

// 사용할 엔진: 쿼리 count행을 받아 count x k개의 id와 거리를 낸다.
void MySearch(const void* queries, uint32_t count, int32_t* ids, float* dists);

// 클라이언트가 Shutdown을 호출할 때까지 MySearch를 KcSearch 서비스로 제공한다.
int Serve()
{
    kc_search_info info = {KC_DTYPE_FLOAT32, /*dim*/ 768, /*k*/ 10, /*max_batch*/ 10000,
                           "myengine"};
    kc_server* server = nullptr;
    char error[256];
    if (kc_server_start("unix:/tmp/rvector.sock", &info, nullptr, &server, error,
                        sizeof(error)) != 0)
        return 1;                                       // error에 실패 이유가 담김

    std::vector<int32_t> ids;
    std::vector<float> dists;
    kc_search_batch batch;
    while (kc_server_next(server, &batch) == 0)         // 블록됨. 1 = Shutdown 또는 stop
    {
        ids.assign(size_t(batch.count) * info.k, -1);   // count x k개 결과, -1 = 없음
        dists.assign(ids.size(), 0.0f);
        // batch.queries: info.dim개 float로 된 행 batch.count개, reply 전까지 유효
        MySearch(batch.queries, batch.count, ids.data(), dists.data());
        kc_server_reply(server, &batch, ids.data(), dists.data());   // 배열을 복사함
    }
    kc_server_stop(server);
    return 0;
}
```

`kc_server_next`와 `kc_server_reply`는 한 스레드에서 호출한다. `kc_server_stop`은 블록된
`kc_server_next`를 깨우고 서버를 해제하므로, batch 하나의 `next`와 `reply` 사이에는 절대 호출하지
않는다.
