# GPU vector search with disaggregated storage

This document summarizes the method and results of the first-year initial experiments: how GPU-based
vector search systems behave when the storage layer is separated from the compute node.

## 1. Overview

- GPUs search large vector collections fast, but when the data (vectors, graph, clusters) is larger
  than GPU memory, part of it stays outside the GPU and is fetched when needed.
- Recent cloud-native environments separate the storage layer from the compute nodes. The data
  outside the GPU then comes from a **remote storage service** instead of the same server's memory
  or SSD.
- Goal: replace the data path of existing GPU vector search systems with a remote storage service,
  and measure how much throughput drops and why.

## 2. Systems under analysis

Among recent GPU-based systems that handle data larger than GPU memory, we chose one system for each
of the two main families of vector search indexes.

| System | Index type | How it uses data outside the GPU |
|---|---|---|
| **SVFusion** | Graph (CAGRA graph) | Keeps part of the vectors on the GPU (placement); vector rows not on the GPU are fetched from outside and scored |
| **RUMMY** | Cluster (IVF) | Keeps clusters in a GPU cache; clusters missing from the cache are fetched from outside in blocks |

- Both systems assume that "data outside the GPU is in the same server's memory". Replacing that
  with a remote storage service shows the effect of storage disaggregation directly.
- The graph approach reads many small scattered rows; the cluster approach reads large contiguous
  blocks. The question is whether the two react differently to disaggregated storage.

## 3. How the storage layer was disaggregated

```
[search node]  queries ─▶ search service (GPU) ──data requests (gRPC)──▶ [storage service] kcstore ── RAM or SSD
```

- **Storage service (kcstore)**: opens the index files (SVFusion's vectors and graph, RUMMY's cluster
  blocks) as objects and returns the requested byte ranges. Two kinds of backing:
  - RAM: the storage service keeps the data in memory.
  - SSD: the storage service reads the NVMe SSD with direct I/O (128 read threads).
- **Data path (kcnet)**: a gRPC-based communication layer through which the search side requests
  byte ranges from the storage service. The measurements use the optimized path (`grpc-opt`):
  asynchronous calls (up to 512 at once), reply bytes received as raw slices instead of protobuf
  fields and copied once into their destination, and one long stream per channel.
- **Changes to the systems**: in each system, only the code that reads data outside the GPU was
  replaced by storage-service requests. The search algorithm, the index and the GPU cache and
  placement policies are unchanged.
- **Measured configurations** (three)
  - **Local**: the original system; data outside the GPU is read on the same server.
  - **Remote data**: data outside the GPU comes from the storage service, measured separately with
    the data in the storage service's memory (RAM) and on its SSD (SSD).
  - **Remote queries + data**: remote data, and in addition the queries are sent to the search
    service over gRPC by a separate load generator (kcload).
- **Limitation of this stage**: the storage service and the search service run as separate processes
  on one server, connected over TCP loopback. The results are therefore the cost of the
  disaggregated software path (request and reply handling, copies, storage device reads); the
  bandwidth and latency of real network hardware are not included yet.

## 4. Environment and settings

| Item | Value |
|---|---|
| Server | 2 × Intel Xeon 6517P, 256 GB memory, NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), 3.84 TB NVMe SSD |
| Placement | every process pinned to the NUMA node of the GPU |
| Data | 21 million Wikipedia passages (768-dimensional float32 embeddings) |
| Queries | based on TriviaQA questions; a query stream in which similar queries repeat with Zipf 0.99 |
| GPU memory budget | 50 % of what SVFusion needs to keep all data on the GPU (33,430 MiB) |
| Measurement | 100 steps × 10,000 queries; throughput (QPS) and recall@10 of the 980,000 queries after the first 2 steps |
| Prefill | queries that fill the GPU cache before the measurement: RUMMY 1 million, SVFusion 5 million |

- RUMMY: 2,048 IVF clusters, 36 clusters probed per query, 30.4 GiB GPU cluster cache, 8,000 queries
  per call.
- SVFusion: CAGRA graph, itopk 48, 45 % of the vectors placed on the GPU, 8,000 queries per call.

## 5. Results (Initial Test)

| System | Configuration | QPS | vs. local | recall@10 |
|---|---|---|---|---|
| RUMMY | Local | 1,598.4 | 1.00 | 0.9088 |
| RUMMY | Remote data (RAM) | 334.2 | 0.21 | 0.9088 |
| RUMMY | Remote data (SSD) | 231.7 | 0.14 | 0.9088 |
| RUMMY | Remote queries + data (RAM) | 340.9 | 0.21 | 0.9088 |
| SVFusion | Local | 8,211.2 | 1.00 | 0.9359 |
| SVFusion | Remote data (RAM) | 1,523.5 | 0.19 | 0.9358 |
| SVFusion | Remote data (SSD) | 473.4 | 0.06 | 0.9359 |
| RVector | Local | 13,664.4 | 1.00 | 0.9031 |
| RVector | Remote data (SSD) | 13,743.3 | 1.01 | 0.9027 |
| RVector | Remote queries + data (SSD) | 13,500.3 | 0.99 | 0.9036 |

- With remote data, the throughput of both systems drops sharply: by 79 % (RUMMY) and 81 % (SVFusion)
  with RAM backing, and by 86 % and 94 % with SSD backing.
- The search results (recall@10) are the same in every configuration; only the path that fetches the
  data changes.
- Remote queries + data is almost the same as remote data (RUMMY +2 %): sending the queries costs
  little compared with fetching the data.
- RVector keeps its local throughput with disaggregated storage (remote data (SSD) 1.01×, remote
  queries + data (SSD) 0.99×).

## 6. Remote reads and round trips per query

Remote requests of the measured window (980,000 queries) divided by the number of queries. One call
is one round trip to the storage service.

| System | Remote read per query | Round trips (calls) per query | Size per call | SSD reads per query (SSD backing) |
|---|---|---|---|---|
| RUMMY | 4,214 KB | 1.13 | 3.72 MB | 4.3 |
| SVFusion | 3,153 KB | 0.23 | 13.7 MB | 972 |
| RVector | **99 KB** | **0.22** | 0.46 MB | **10.9** |

- Remote read per query: RVector reads 1/42 of RUMMY and 1/32 of SVFusion.
- Round trips per query: RVector makes 1/5 of RUMMY's and about as many as SVFusion; each round trip
  carries the least data with RVector (0.46 MB).
- SSD reads at the storage service: RVector needs 1/89 of SVFusion's.
- Sources: per-call traces of the remote data configurations for RUMMY and SVFusion, and of remote
  queries + data (SSD) for RVector; the window counters of RVector's remote data (SSD) run agree
  (99.0 KB and 0.21 calls per query). SSD reads per query are the storage service's device reads per
  second divided by the throughput.

## 7. Detailed analysis: remote data requests of RUMMY and SVFusion

Every remote request of the measured window was recorded per call (trace) and analyzed.

| Configuration | Calls/s | MB/call | Rows/call | Transfer GB/s | Call latency p50 / p99 | Storage service time p50 | Calls in flight | SSD reads/s |
|---|---|---|---|---|---|---|---|---|
| RUMMY remote data (RAM) | 379 | 3.72 | 1 (contiguous block) | 1.41 | 2.4 / 3.9 ms | 0.39 ms | 0.94 | — |
| RUMMY remote data (SSD) | 263 | 3.72 | 1 (contiguous block) | 0.98 | 3.8 / 4.8 ms | 1.25 ms | 0.96 | about 1,000 |
| SVFusion remote data (RAM) | 350 | 13.7 | about 4,460 | 4.80 | 16.9 / 26.1 ms | 2.1 ms | 5.4 | — |
| SVFusion remote data (SSD) | 109 | 13.7 | about 4,460 | 1.49 | 53.4 / 118.6 ms | 29.3 ms | 6.0 | about 460,000 |

Calls in flight = calls/s × mean call latency (Little's law).

1. **For both systems, fetching remote data determines the throughput.** The throughput equals
   (calls/s) ÷ (calls per query): RUMMY 379 ÷ 1.13 ≈ 334, SVFusion 350 ÷ 0.23 ≈ 1,524. The GPU mostly
   waits for data.
2. **RUMMY sends one remote call at a time** (about 0.95 calls in flight). Each call is one contiguous
   block (3.7 MB), so the throughput is set by the latency of a single call and the transfer path's
   bandwidth is not used up (1.4 GB/s). With SSD backing only the storage service's read time grows,
   from 0.4 ms to 1.25 ms, and the throughput drops another 31 %. Whether the one-call-at-a-time
   pattern comes from RUMMY's pipeline or from how the data path is attached is still being checked.
3. **SVFusion overlaps about 6 calls, but each call carries about 4,460 scattered rows (about 3 KB
   per row).** With RAM backing the transfer takes most of a call (about 13.3 ms of 15.5 ms on
   average). With SSD backing every row is a separate SSD read, which makes **about 460,000 small
   reads per second** (direct I/O alignment reads 1.16 times the requested bytes); the storage service
   time grows to 29 ms (p50) and the throughput drops another 69 % below RAM backing.
4. **The difference comes from the read unit.** RUMMY reads large contiguous blocks and needs only about
   1,000 SSD reads per second, while SVFusion reads the small scattered rows that graph traversal asks
   for and is bound by the SSD's random-read performance.

## Appendix: measurement conditions

- Run logs and resource samples were written to the SSD used in the measurements (about 13 KB/s,
  which we consider negligible next to the storage service's SSD reads of about 1.5 GB/s).
- RUMMY's remote queries + data (SSD) was not measured (remote queries + data is almost the same as
  remote data, so it was skipped).

## Changelog

- 2026.12.05.
