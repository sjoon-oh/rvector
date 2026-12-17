# RVector

AI 추론 파이프라인 특화 통신 구조의 벡터 검색 서비스로, 검색 서비스와 원격 인덱스 저장 서비스 사이의 데이터 이동을 최적화한다.

## 구성

| 경로 | 내용 |
|---|---|
| `AnnService/` | 라이브러리(`Core/RVector`에 RVector QueryCache를 더한 SPTAG)와 인덱스 도구 `ssdserving`(인덱스 빌드), `pqsidebuilder`(PQ 보조 파일) |
| `Test/benchmark/` | 검색 벤치마크 드라이버 `SkewSearchWorkload`(uint8 벡터), `SkewSearchWorkloadInt8`(int8), `SkewSearchWorkloadFloat`(float32) |
| `Scripts/` | 인덱스 빌드와 벤치마크를 직접 실행하는 방법([`Scripts/README.md`](Scripts/README.md)), 인덱스 빌드 설정([`Scripts/Config/`](Scripts/Config/README.md)), 워크로드 생성기([`Scripts/Workload/`](Scripts/Workload/README.md)) |
| `conda/environment.yml` | 빌드·실행용 conda 환경 |
| `Scripts/quick_test_1m_remote.sh` | 아래 SIFT 1M 빠른 테스트의 모든 단계를 담은 스크립트 |
| `kc/` | 원격 저장 서비스를 쓰는 kcloud 실험 스크립트 |

## 요구 사항

- 사용하는 GPU에 맞게
  `CMAKE_CUDA_ARCHITECTURES`를 지정한다.
- [conda](https://docs.conda.io/)(Miniconda 또는 Miniforge). `conda/environment.yml`이 컴파일러,
  CUDA toolkit, CMake, Ninja, Boost, TBB, liburing, libaio, NumPy, CuPy를 설치한다.
- 원격 모드: 빌드된 [kcnet](../kcnet) 트리(`kcstore`, `libkcclient.so`. kcnet 전용 conda 환경에서
  빌드하며 kcnet의 README 참고). 기본 위치는 이 저장소 옆(`../kcnet`)이다.

## 빌드

```bash
# 처음 한 번: conda 환경 "toucann" 만들기
conda env create -f conda/environment.yml

# RVector를 빌드하거나 실행하는 모든 셸에서
conda activate toucann

# 구성과 빌드. 120 = compute capability 12.0이며, 사용하는 GPU 값으로 바꾼다(예: H100 90,
# L40S 89, RTX A6000 86).
cmake -S . -B build/release -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=120
ninja -C build/release ssdserving pqsidebuilder \
    SkewSearchWorkload SkewSearchWorkloadInt8 SkewSearchWorkloadFloat
```

원격 모드(kcnet adapter): 같은 빌드에 `-DRVECTOR_KC=ON`을 더하면, `KcDataMode=grpc-opt`일 때
posting 데이터를 kcstore에서 읽는다. 아래 빠른 테스트는 이 빌드를 `Release-kc/`에 만든다.

```bash
cmake -S . -B build-kc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DRVECTOR_KC=ON -DKCNET_DIR=$HOME/kcnet -DRVECTOR_OUTPUT_DIR=$PWD/Release-kc
ninja -C build-kc ssdserving pqsidebuilder SkewSearchWorkload
```

## Quick Test: SIFT 1M, 원격 저장소

BigANN SIFT1B의 앞 1,000,000개 벡터로 작은 워크로드를 만들고 인덱스를 빌드한다. 그다음 인덱스의
posting 파일로 `kcstore`를 띄우고, posting 데이터를 `kcstore`에서 gRPC로 읽는 검색 벤치마크를
실행한다. GPU 쿼리 캐시는 앞선 쿼리의 데이터를 담고 있어야 효과가 있으므로, 측정 스트림 전에 별도의
prefill 스트림으로 캐시를 채운다.

```bash
conda activate toucann
cd $HOME/toucann-remote               # 이 저장소
export DATA=$HOME/rvector-data        # 데이터, 인덱스, 결과: tmpfs가 아닌 로컬 SSD
export KCNET=$HOME/kcnet              # 빌드된 kcnet 트리
export GPU=0                          # 정답 계산과 검색에 쓸 GPU
Scripts/quick_test_1m_remote.sh       # 아래 모든 단계. 단계만 지정할 수도 있음(예: "... run")
```

| 단계 | 하는 일 | `$DATA` 아래 출력 |
|---|---|---|
| `build` | kcnet adapter를 넣어 이 저장소를 빌드 | `Release-kc/`(저장소 안) |
| `data` | 공개 쿼리 10,000개와 앞 1M개 base 벡터(128 MB) 내려받기 | `sift/` |
| `workload` | base 집합. 측정 워크로드: 쿼리 그룹 1,000개, 정확한 top-120 정답이 있는 Zipf 0.9 스트림 100,000 쿼리. prefill 워크로드: 같은 그룹의 새 쿼리 200,000개, 정답 없음 | `workloads/sift1m/`(설정은 `config/`) |
| `index` | SPANN 인덱스(head 벡터 약 100,000개, replica 8개)와 그 `indexloader.ini` | `index/sift1m/` |
| `pq` | PQ 보조 파일(벡터당 코드 16 바이트) | `pq-side/sift1m-m16/` |
| `run` | `index/sift1m/ssdmapping_postings`로 `kcstore`를 띄우고, 캐시를 prefill한 뒤(`cache-snapshots/`에 저장되어 다음 실행은 이를 복원), 스트림을 측정하고 `kcstore`를 멈춤 | `runs/sift1m-remote-<time>/` |

`data`, `workload`, `index`, `pq` 단계는 이미 있는 출력을 건너뛰므로, 실패한 뒤 스크립트를 다시
실행해도 된다. 끝나면 run마다 요약 한 줄을 출력한다. run 디렉터리의 `summary.json`에는 검색
속도(`window_search_qps`), recall(`window_recall_10`), 검색 호출 한 번의 시간(`search_call_ms_p50`,
`search_call_ms_p99`)이 있다. `<run>.kcstore.log`의 끝에는 kcstore가 처리한 호출 수와 바이트 수가
있다.

아래는 원격 실행 부분을 직접 실행하는 방법이다. `index-remote/sift1m`(스크립트가 만듦)에는
`index/sift1m`의 파일 가운데 `ssdmapping_postings`와 `ssdmapping_postings_blockpool`을 뺀 모든
파일의 링크가 있으므로, 검색이 posting 파일을 로컬에서 읽을 수 없다.

```bash
SOCK=unix:/run/user/$(id -u)/rvector-kcstore.sock
$KCNET/build/kcstore --listen $SOCK --read-threads 16 \
    --object rvector-postings=$DATA/index/sift1m/ssdmapping_postings,backing=file &

Release-kc/SkewSearchWorkload --index $DATA/index-remote/sift1m \
    --search-set $DATA/workloads/sift1m/workloads/sift1m_workload/o50/g100/u0 \
    --stream stream_zipf_0.9 \
    --prefill-set $DATA/workloads/sift1m/workloads/sift1m_prefill/o50/g100/u0 \
    --cache-snapshot-dir $DATA/cache-snapshots --output $DATA/runs/my-run \
    --k 10 --h 64 --max-check 1024 --ratio 10000 \
    --workers 4 --cache-rows 8192 --gpu-target-mb 4096 --stream-recall 1 \
    --param DisableCheckpoint=true \
    --param PqSideDirectory=$DATA/pq-side/sift1m-m16 --param PqSideSubspaces=16 \
    --param QueryCachePqReadRows=128 \
    --param KcDataMode=grpc-opt --param KcStoreAddress=$SOCK \
    --param KcPostingObject=rvector-postings
```

로컬 모드: `kcstore`와 `Kc*` 파라미터 세 개를 빼고(`KcDataMode=file`이 기본값), `--index`에
`index/sift1m`의 복사본을 지정한다(드라이버가 posting 파일을 쓰기 모드로 연다). 모든 옵션과 출력
파일은 [`Scripts/README.md`](Scripts/README.md)에 설명되어 있다.

## Microsoft SPTAG 기반

RVector는 원본 SPTAG 저장소인 [Microsoft SPTAG](https://github.com/microsoft/SPTAG)를 바탕으로
한다. 시작점은 `main` 브랜치의 다음 커밋이다.

- 커밋:
  [`cafdd0abf261a8b26fbbb5ece132a46c823572f5`](https://github.com/microsoft/SPTAG/commit/cafdd0abf261a8b26fbbb5ece132a46c823572f5) ([#471](https://github.com/microsoft/SPTAG/pull/471))
- 날짜: 2026-09-29

## 라이선스

| 파일 | 출처 | 라이선스 |
|---|---|---|
| 아래 부분을 제외한 전체 | 이 저장소 | [LGPL-3.0](LICENSE-LGPL) |
| Microsoft SPTAG에서 가져온 부분 | [microsoft/SPTAG](https://github.com/microsoft/SPTAG) | [MIT](LICENSE) |

RVector는 지원 과제(사사 참고)의 이중 라이선스 정책에 따라 GNU Lesser General Public License v3.0
([`LICENSE-LGPL`](LICENSE-LGPL))으로 배포하며, 네트워크 서비스로 사용할 때는
[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) 조건을 함께 적용한다. 유료 서비스에
사용하려면 과제 측에 문의해야 한다. Microsoft SPTAG에서 가져온 부분은 SPTAG의 MIT License
([`LICENSE`](LICENSE))를 그대로 따른다.

## 사사

이 연구는 2026년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아
수행되었습니다. (RS-2026-25507506, AI반도체 특화 클라우드 네이티브 SW 스택 및 모델 허브 기술 개발)
