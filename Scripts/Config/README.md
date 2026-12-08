# Index build settings

The `.ini` files in this folder configure `Release/ssdserving` (the SPANN index build) and
`Release/pqsidebuilder` (the PQ side files). They are the settings of the SIFT 100M, SPACEV 100M,
SPHERE 20M and Wikipedia DPR 21M indexes of our measurements; to build another index, copy one
and change the keys listed in "Adapting a build file" below. [`../README.md`](../README.md)
shows where each file is used.

## Files

| File | What it builds |
|---|---|
| `sift1b_100M_skew_fileio_build.ini` | SPANN index of SIFT 100M (the first 100M vectors of BigANN SIFT1B; uint8, 128 dimensions, L2) |
| `spacev1b_100M_skew_fileio_build.ini` | SPANN index of SPACEV 100M (the first 100M vectors of SPACEV1B; int8, 100 dimensions, L2) |
| `sphere20m_skew_fileio_build_full.ini` | SPANN index of SPHERE 20M (float32, 768 dimensions, L2), from scratch |
| `sphere20m_skew_fileio_build.ini` | the same index, but `SelectHead` and `BuildHead` are off: it reuses the head files and the head index of an earlier build, which must be copied into the new index directory first |
| `wiki21m_skew_fileio_build_full.ini` | SPANN index of Wikipedia DPR 21M (all 21,015,324 passages, bge-base-en-v1.5, float32, 768 dimensions, unit length, L2), from scratch, with the settings of the SPHERE 20M index |
| `sift1b_100M_pqside_m16.ini`, `sift1b_100M_pqside_m32.ini` | PQ side files of a SIFT index with m = 16 or 32 |
| `spacev1b_100M_pqside_m10.ini`, `spacev1b_100M_pqside_m25.ini` | PQ side files of a SPACEV index with m = 10 or 25 |
| `sphere20m_pqside_m48.ini`, `sphere20m_pqside_m64.ini` | PQ side files of a SPHERE index with m = 48 or 64 |
| `wiki21m_pqside_m64.ini` | PQ side files of the Wikipedia index with m = 64 |

- Only whole lines that start with `;` are comments. A comment after a value becomes part of the
  value, so never put one there.
- The paths in the files are those of our machine. Change them before use.

## Build parameters

| Section | Parameter | Value | Role |
|---|---|---|---|
| `SelectHead` | `Ratio` | 0.1 (SPHERE 0.25) | share of the vectors that become heads (cluster centres); 0.1 of 100M = about 10M heads |
| | `SelectThreshold`, `SplitFactor`, `SplitThreshold` | 12, 9, 18 | start values of the automatic search that meets `Ratio` |
| | `TreeNumber`, `BKTKmeansK`, `BKTLeafSize`, `SamplesNumber` | 1, 32, 8, 1000 | the balanced k-means tree (BKT) used to choose the heads |
| `BuildHead` | `NeighborhoodSize`, `TPTNumber`, `TPTLeafSize` | 32, 32, 2000 | the neighbourhood graph of the heads |
| | `RefineIterations`, `MaxCheck`, `MaxCheckForRefineGraph` | 3, 16324, 16324 | graph quality |
| `BuildSSDIndex` | `Storage` | `FILEIO` | postings in one file, `<IndexDirectory>/ssdmapping_postings`, in 4 KiB blocks; the benchmark driver opens only `FILEIO` indexes |
| | `ReplicaCount` | 8 | the most postings a vector is written to |
| | `InternalResultNum` | 64 | heads searched for the replica candidates of a vector |
| | `RNGFactor` | 1.0 | strength of the rule that skips replicas in heads close to each other |
| | `MaxCheck` | 8192 | head search budget for the replica candidates; it sets most of the build time |
| | `PostingPageLimit`, `SearchPostingPageLimit` | 4 (SPHERE 64) | the largest posting, in 4 KiB pages (see below) |
| | `ExcludeHead` | true | head vectors are not written to their postings |
| | `Update`, `LatencyLimit`, `AsyncMergeInSearch` | false, 1000, false | no update work; the benchmark driver sets the same values |
| | `StartFileSizeGB`, `GrowthFileSizeGB`, `MaxFileSizeGB` | 128, 16, 256 for 100M | first size, growth step and limit of the posting file |
| all three | `NumberOfThreads` | 32 | build threads (`BuildHead` defaults to 1, so it is set explicitly) |

### Posting size

A posting row is `[vector id, 4 B][version, 1 B][vector]`, so a posting holds at most
`PostingPageLimit × 4096 / (dimensions × element size + 5)` rows. Above that, the farthest replicas
are dropped. `PostingVectorLimit` (default 118) can only raise `PostingPageLimit`.

| Data | Row size | `PostingPageLimit` | Rows per posting |
|---|---|---|---|
| SIFT (uint8, 128) | 133 B | 4 | 123 |
| SPACEV (int8, 100) | 105 B | 4 | 156 |
| SPHERE (float32, 768) | 3,077 B | 64 | 85 (`PostingVectorLimit=85`) |
| Wikipedia DPR (float32, 768) | 3,077 B | 64 | 85 (`PostingVectorLimit=85`) |

## Adapting a build file

| Section | Key | Set it to |
|---|---|---|
| `Base` | `ValueType`, `DistCalcMethod`, `Dim` | the element type (`UInt8`, `Int8`, `Float`), `L2`, and the dimensions of the vectors |
| | `VectorPath`, `VectorSize` | the vector file to index and its number of vectors. Index the base set file of the workload (`<base set>/base.<ext>`), so that index id `i` is base row `i`, the id used by the ground truth |
| | `QueryPath`, `QuerySize` | any query file of the same type, used only by the check at the end of the build |
| | `IndexDirectory` | the new index directory, on a local SSD (not tmpfs); create it before the build |
| `BuildSSDIndex` | `TmpDir` | a scratch directory, for example `<IndexDirectory>/tmpdir`; create it before the build |
| | `StartFileSizeGB`, `GrowthFileSizeGB`, `MaxFileSizeGB` | the posting file sizes; 4, 4, 64 are enough for 1M vectors |
| all three | `NumberOfThreads` | the CPU threads to use |

After the build, the build log shows `HeadIndex acc @64` (raise `[BuildSSDIndex] MaxCheck` when it
is low), `Replica Count Dist` (raise `PostingPageLimit` when many replicas are dropped) and
`Final Select Threshold`.

`ssdserving` does not write the `indexloader.ini` that the benchmark driver reads; write it with
`Scripts/Common/make_indexloader.py <build ini>` ([`../README.md`](../README.md), step 3).

## PQ side files

The PQ side files sit next to an index. On a cache miss they let the search choose, by PQ distance,
the rows of the uncached postings that are worth reading, and read only the 4 KiB pages that hold
them. The chosen rows are scored with their real vectors, so the distances stay exact.

```bash
Release/pqsidebuilder --index <index directory> \
    --config Scripts/Config/sift1b_100M_pqside_m16.ini --output <new PQ directory>
```

`pqsidebuilder` only reads the index (its `indexloader.ini`, the base vectors and the posting file)
and writes:

| File | Content |
|---|---|
| `pq_codebook.bin` | the PQ codebook (256 centres per subspace) |
| `pq_codes.bin` | the codes in vector-id order (m bytes per vector) |
| `pq_lists.bin` | the vector ids of every posting, in row order |
| `manifest.txt` | creation time, inputs, settings and time per stage |

- `[PqSide] Subspaces` (m) must divide the dimensions (SIFT 128: 16, 32, 64; SPACEV 100: 10, 25,
  50). Without the key, m is 32.
- `TrainSamples` training vectors are taken evenly from the base vectors.
- The files carry a fingerprint of the index; a changed index refuses them, and they must be built
  again.
- Time: about 11 minutes for 100M vectors; about 3 minutes for 1M vectors.
- The search keeps the side files in host memory (about 6 GB at m = 32 for 100M vectors).
