// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// pqsidebuilder: builds the PQ side files of an existing FILEIO SPANN index. The index is never
// opened through the library and none of its files is written; the side files go to --output.
//
// Usage: pqsidebuilder --index <index directory> --config <ini> --output <side-file directory>
//
// The [PqSide] section of the ini sets the quantization:
//   Subspaces=32        PQ subspaces m (must divide the vector dimension)
//   TrainSamples=1000000 vectors spread evenly over the base file used to train the codebook
//   Threads=32          worker threads of the encoding and of the member-list export
//   TrainThreads=8      codebook training threads; TrainPQQuantizer runs this many codebooks at
//                       once and each k-means again uses this many threads, so the training uses
//                       up to TrainThreads^2 threads (8 -> 64 on the 32 CPUs of one NUMA node)
//
// Steps: (1) read the index facts (base vectors, value type, dimension) from indexloader.ini;
// (2) train the codebook; (3) encode every base vector; (4) export the posting member lists from
// the FILEIO files; (5) write pq_codebook.bin, pq_codes.bin, pq_lists.bin and manifest.txt.
#include "inc/Core/Common.h"
#include "inc/Core/Common/CommonUtils.h"
#include "inc/Core/Common/PQQuantizer.h"
#include "inc/Core/RVector/PqSide/PqSideFiles.h"
#include "inc/Core/RVector/PqSide/PqSideFormat.h"
#include "inc/Core/VectorSet.h"
#include "inc/Helper/SimpleIniReader.h"
#include "inc/Helper/StringConvert.h"
#include "inc/Quantizer/Training.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace
{
namespace PqSide = SPTAG::RVECTOR::PqSide;
using SPTAG::ErrorCode;
using SPTAG::SizeType;

// Command-line arguments.
struct Arguments
{
    std::string index;  // index directory (holds indexloader.ini and the FILEIO files)
    std::string config; // ini with the [PqSide] section
    std::string output; // side-file directory to write
};

// Quantization settings of the [PqSide] section.
struct Settings
{
    // Same default as the library option PqSideSubspaces, so side files built with the defaults
    // load with the defaults.
    int subspaces = 32;
    SizeType trainSamples = 1000000;
    int threads = 32;
    int trainThreads = 8;
};

// Facts about the index read from its indexloader.ini.
struct IndexFacts
{
    std::string vectorPath; // [Base] VectorPath: base vectors, int32 count, int32 dim, rows
    SPTAG::VectorValueType valueType = SPTAG::VectorValueType::Undefined;
    int dimension = 0;              // [Base] Dim
    PqSide::FileIoIndexFiles files; // ssdmapping, postings, ssdinfo, checksum
    // [Base] DistCalcMethod is Cosine: the index holds normalized vectors, so the base rows are
    // normalized the same way (COMMON::Utils::Normalize) before training and encoding. The
    // codebook itself is trained with L2 for every distance.
    bool normalize = false;
};

// Normalizes `count` rows of `dimension` values in place to the length SPTAG gives Cosine
// vectors (the type's base).
template <typename T> void NormalizeRows(std::uint8_t *rows, std::size_t count, int dimension)
{
    for (std::size_t row = 0; row < count; ++row)
        SPTAG::COMMON::Utils::Normalize(reinterpret_cast<T *>(rows) + row * dimension, dimension,
                                        SPTAG::COMMON::Utils::GetBase<T>());
}

// Seconds since `start`, for the step timings.
double SecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

bool ParseArguments(int argc, char *argv[], Arguments &arguments)
{
    for (int i = 1; i + 1 < argc; i += 2)
    {
        const std::string flag = argv[i];
        if (flag == "--index")
            arguments.index = argv[i + 1];
        else if (flag == "--config")
            arguments.config = argv[i + 1];
        else if (flag == "--output")
            arguments.output = argv[i + 1];
        else
            return false;
    }
    return !arguments.index.empty() && !arguments.config.empty() && !arguments.output.empty();
}

// Reads [PqSide] from the build ini and checks the values.
bool ReadSettings(const std::string &path, Settings &settings)
{
    SPTAG::Helper::IniReader reader;
    if (reader.LoadIniFile(path) != ErrorCode::Success)
    {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        return false;
    }
    settings.subspaces = reader.GetParameter("PqSide", "Subspaces", settings.subspaces);
    settings.trainSamples = reader.GetParameter("PqSide", "TrainSamples", settings.trainSamples);
    settings.threads = reader.GetParameter("PqSide", "Threads", settings.threads);
    settings.trainThreads = reader.GetParameter("PqSide", "TrainThreads", settings.trainThreads);
    if (settings.subspaces <= 0 || settings.trainSamples < static_cast<SizeType>(PqSide::kCentroidsPerSubspace) ||
        settings.threads <= 0 || settings.trainThreads <= 0)
    {
        std::fprintf(stderr, "invalid [PqSide] settings (Subspaces %d, TrainSamples %d, Threads %d, TrainThreads %d)\n",
                     settings.subspaces, settings.trainSamples, settings.threads, settings.trainThreads);
        return false;
    }
    return true;
}

// Reads the index facts from <index>/indexloader.ini. Only an L2 FILEIO index with raw (not
// PQ-coded) postings and a DEFAULT-format base file is accepted.
bool ReadIndexFacts(const std::string &indexDirectory, IndexFacts &facts)
{
    const std::string path = indexDirectory + FolderSep + "indexloader.ini";
    SPTAG::Helper::IniReader reader;
    if (reader.LoadIniFile(path) != ErrorCode::Success)
    {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        return false;
    }
    facts.vectorPath = reader.GetParameter("Base", "VectorPath", std::string());
    facts.dimension = reader.GetParameter("Base", "Dim", 0);
    const std::string valueType = reader.GetParameter("Base", "ValueType", std::string());
    const std::string distance = reader.GetParameter("Base", "DistCalcMethod", std::string("L2"));
    const std::string vectorType = reader.GetParameter("Base", "VectorType", std::string("DEFAULT"));
    const std::string storage = reader.GetParameter("BuildSSDIndex", "Storage", std::string());
    const std::string quantizerFile = reader.GetParameter("Base", "QuantizerFilePath", std::string());
    if (!SPTAG::Helper::Convert::ConvertStringTo(valueType.c_str(), facts.valueType) ||
        facts.valueType == SPTAG::VectorValueType::Undefined)
    {
        std::fprintf(stderr, "unknown ValueType '%s' in %s\n", valueType.c_str(), path.c_str());
        return false;
    }
    const bool knownDistance =
        distance == "L2" || distance == "Cosine" || distance == "InnerProduct";
    facts.normalize = distance == "Cosine";
    if (facts.vectorPath.empty() || facts.dimension <= 0 || !knownDistance ||
        vectorType != "DEFAULT" || storage != "FILEIO" || !quantizerFile.empty() ||
        reader.DoesSectionExist("Quantizer"))
    {
        std::fprintf(stderr,
                     "%s: need VectorPath, Dim, DistCalcMethod=L2|Cosine|InnerProduct, "
                     "VectorType=DEFAULT, Storage=FILEIO and no "
                     "quantizer (got VectorPath '%s', Dim %d, %s, %s, %s)\n",
                     path.c_str(), facts.vectorPath.c_str(), facts.dimension, distance.c_str(), vectorType.c_str(),
                     storage.c_str());
        return false;
    }
    facts.files = PqSide::IndexFilesIn(
        indexDirectory, reader.GetParameter("BuildSSDIndex", "SsdMappingFile", std::string("ssdmapping")),
        reader.GetParameter("BuildSSDIndex", "SsdInfoFile", std::string("ssdinfo")),
        reader.GetParameter("BuildSSDIndex", "ChecksumFile", std::string("checksum")));
    return true;
}

// Reads `bytes` bytes at `offset` of `descriptor`; false on an error or a short read.
bool ReadAt(int descriptor, void *data, std::size_t bytes, std::uint64_t offset)
{
    auto *out = static_cast<char *>(data);
    while (bytes > 0)
    {
        const ssize_t got = ::pread(descriptor, out, bytes, static_cast<off_t>(offset));
        if (got <= 0)
            return false;
        out += got;
        bytes -= static_cast<std::size_t>(got);
        offset += static_cast<std::uint64_t>(got);
    }
    return true;
}

// Builds the side files for value type T. Returns the process exit code.
template <typename T> int Build(const Arguments &arguments, const Settings &settings, const IndexFacts &facts)
{
    const auto started = std::chrono::steady_clock::now();
    const std::size_t dimension = static_cast<std::size_t>(facts.dimension);
    const std::size_t vectorBytes = dimension * sizeof(T);
    if (dimension % static_cast<std::size_t>(settings.subspaces) != 0)
    {
        std::fprintf(stderr, "Subspaces %d does not divide the dimension %zu\n", settings.subspaces, dimension);
        return 1;
    }
    std::string error;

    // Step 1: index state (digest, posting count, total rows) the side files will be tied to.
    std::uint64_t digest = 0;
    std::vector<std::int32_t> rowCounts;
    if (PqSide::DigestIndexFiles(facts.files, digest, error) != ErrorCode::Success ||
        PqSide::ReadPostingRowCounts(facts.files.sizes, rowCounts, error) != ErrorCode::Success)
    {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    std::uint64_t totalRows = 0;
    for (const auto rows : rowCounts)
        totalRows += static_cast<std::uint64_t>(rows < 0 ? 0 : rows);

    // Base file: int32 count, int32 dimension, then count rows of dimension values.
    const int base = ::open(facts.vectorPath.c_str(), O_RDONLY);
    std::int32_t header[2] = {0, 0};
    if (base < 0 || !ReadAt(base, header, sizeof(header), 0) || header[0] <= 0 ||
        header[1] != static_cast<std::int32_t>(dimension))
    {
        std::fprintf(stderr, "cannot use base file %s (count %d, dimension %d)\n", facts.vectorPath.c_str(), header[0],
                     header[1]);
        return 1;
    }
    const SizeType vectorCount = header[0];
    const std::uint64_t rowsOffset = sizeof(header);
    std::printf("index: %zu postings, %llu rows, digest %016llx; base: %d vectors of dimension %zu\n", rowCounts.size(),
                static_cast<unsigned long long>(totalRows), static_cast<unsigned long long>(digest), vectorCount,
                dimension);

    // Step 2: training sample spread evenly over the base file, then the codebook.
    auto stepStart = std::chrono::steady_clock::now();
    const std::vector<SizeType> sampleIds = PqSide::EvenSampleIds(vectorCount, settings.trainSamples);
    SPTAG::ByteArray sampleBytes = SPTAG::ByteArray::Alloc(sampleIds.size() * vectorBytes);
    for (std::size_t i = 0; i < sampleIds.size(); ++i)
    {
        if (!ReadAt(base, sampleBytes.Data() + i * vectorBytes, vectorBytes,
                    rowsOffset + static_cast<std::uint64_t>(sampleIds[i]) * vectorBytes))
        {
            std::fprintf(stderr, "cannot read sample vector %d\n", sampleIds[i]);
            return 1;
        }
    }
    const SizeType sampleCount = static_cast<SizeType>(sampleIds.size());
    if (facts.normalize)
        NormalizeRows<T>(sampleBytes.Data(), sampleIds.size(), dimension);
    auto sampleSet = std::make_shared<SPTAG::BasicVectorSet>(sampleBytes, SPTAG::GetEnumValueType<T>(),
                                                             static_cast<SPTAG::DimensionType>(dimension), sampleCount);
    // TrainPQQuantizer also writes the sample's own codes; they are not used further.
    SPTAG::ByteArray sampleCodes = SPTAG::ByteArray::Alloc(sampleIds.size() * settings.subspaces);
    auto sampleCodeSet = std::make_shared<SPTAG::BasicVectorSet>(sampleCodes, SPTAG::VectorValueType::UInt8,
                                                                 settings.subspaces, sampleCount);
    auto options = std::make_shared<QuantizerOptions>(
        sampleCount, false, 0.0f, SPTAG::QuantizerType::PQQuantizer, SPTAG::DistCalcMethod::L2, std::string(),
        static_cast<SPTAG::DimensionType>(settings.subspaces), std::string(), std::string());
    // Training threads are nested (codebooks x k-means threads); see TrainThreads above.
    options->m_threadNum = settings.trainThreads;
    options->m_dimension = static_cast<SPTAG::DimensionType>(dimension);
    std::unique_ptr<T[]> codebooks = TrainPQQuantizer<T>(options, sampleSet, sampleCodeSet);
    if (codebooks == nullptr)
    {
        std::fprintf(stderr, "codebook training failed\n");
        return 1;
    }
    auto quantizer = std::make_shared<SPTAG::COMMON::PQQuantizer<T>>(
        static_cast<SPTAG::DimensionType>(settings.subspaces), static_cast<SizeType>(PqSide::kCentroidsPerSubspace),
        static_cast<SPTAG::DimensionType>(dimension / settings.subspaces), false, std::move(codebooks),
        SPTAG::DistCalcMethod::L2);
    const std::string codebookPath = arguments.output + FolderSep + PqSide::kCodebookFileName;
    auto codebookFile = SPTAG::f_createIO();
    if (codebookFile == nullptr || !codebookFile->Initialize(codebookPath.c_str(), std::ios::binary | std::ios::out) ||
        quantizer->SaveQuantizer(codebookFile) != ErrorCode::Success)
    {
        std::fprintf(stderr, "cannot write %s\n", codebookPath.c_str());
        return 1;
    }
    codebookFile.reset();
    const double trainSeconds = SecondsSince(stepStart);
    std::printf("trained %d subspaces on %d samples in %.1f s\n", settings.subspaces, sampleCount, trainSeconds);

    // Step 3: encode every base vector, reading the base file in batches.
    stepStart = std::chrono::steady_clock::now();
    constexpr std::size_t kBatchVectors = 1u << 20;
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(vectorCount) * settings.subspaces);
    std::vector<std::uint8_t> batch(kBatchVectors * vectorBytes);
    for (std::size_t first = 0; first < static_cast<std::size_t>(vectorCount); first += kBatchVectors)
    {
        const std::size_t count = (std::min)(kBatchVectors, static_cast<std::size_t>(vectorCount) - first);
        if (!ReadAt(base, batch.data(), count * vectorBytes, rowsOffset + first * vectorBytes))
        {
            std::fprintf(stderr, "cannot read base vectors from %zu\n", first);
            return 1;
        }
        // The base file is read once; drop it from the page cache behind the reader.
        ::posix_fadvise(base, static_cast<off_t>(rowsOffset + first * vectorBytes),
                        static_cast<off_t>(count * vectorBytes), POSIX_FADV_DONTNEED);
        if (facts.normalize)
            NormalizeRows<T>(batch.data(), count, dimension);
        PqSide::EncodeVectors(*quantizer, batch.data(), vectorBytes, count, codes.data() + first * settings.subspaces,
                              settings.threads);
    }
    ::close(base);
    const SPTAG::RVECTOR::PqSide::SideFileHeader codesHeader = PqSide::MakeHeader(
        PqSide::kCodesMagic, static_cast<std::uint32_t>(settings.subspaces), static_cast<std::uint32_t>(dimension),
        static_cast<std::uint32_t>(SPTAG::GetEnumValueType<T>()), static_cast<std::uint64_t>(vectorCount),
        rowCounts.size(), totalRows, digest);
    const std::string codesPath = arguments.output + FolderSep + PqSide::kCodesFileName;
    if (PqSide::WriteCodesFile(codesPath, codesHeader, codes, error) != ErrorCode::Success)
    {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    codes.clear();
    codes.shrink_to_fit();
    const double encodeSeconds = SecondsSince(stepStart);
    std::printf("encoded %d vectors in %.1f s\n", vectorCount, encodeSeconds);

    // Step 4: member lists from the FILEIO files (row size = vector bytes + VID + version byte).
    stepStart = std::chrono::steady_clock::now();
    PqSide::MemberLists lists;
    PqSide::ExportStats stats;
    if (PqSide::ExportMemberLists(facts.files, vectorBytes + PqSide::kPostingRowMetaBytes, settings.threads, lists,
                                  stats, error) != ErrorCode::Success)
    {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    SPTAG::RVECTOR::PqSide::SideFileHeader listsHeader = codesHeader;
    std::memcpy(listsHeader.magic, PqSide::kListsMagic, sizeof(listsHeader.magic));
    const std::string listsPath = arguments.output + FolderSep + PqSide::kListsFileName;
    if (PqSide::WriteListsFile(listsPath, listsHeader, lists, error) != ErrorCode::Success)
    {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    const double exportSeconds = SecondsSince(stepStart);
    std::printf("exported %llu postings (%llu empty), %llu rows, %.2f GiB read in %.1f s\n",
                static_cast<unsigned long long>(stats.postings), static_cast<unsigned long long>(stats.emptyPostings),
                static_cast<unsigned long long>(stats.rows), stats.bytesRead / double(1ULL << 30), exportSeconds);

    // Step 5: human-readable manifest (not read by the loader).
    std::ofstream manifest(arguments.output + FolderSep + PqSide::kManifestFileName);
    const std::time_t now = std::time(nullptr);
    manifest << "built_utc=" << std::asctime(std::gmtime(&now)) << "index=" << arguments.index << "\n"
             << "base=" << facts.vectorPath << "\nconfig=" << arguments.config << "\nsubspaces=" << settings.subspaces
             << "\ntrain_samples=" << sampleCount << "\nthreads=" << settings.threads
             << "\ntrain_threads=" << settings.trainThreads << "\nvectors=" << vectorCount
             << "\ndimension=" << dimension << "\npostings=" << rowCounts.size() << "\nrows=" << totalRows
             << "\nindex_digest=" << std::hex << digest << std::dec << "\ntrain_seconds=" << trainSeconds
             << "\nencode_seconds=" << encodeSeconds << "\nexport_seconds=" << exportSeconds
             << "\nexport_bytes_read=" << stats.bytesRead << "\ntotal_seconds=" << SecondsSince(started) << "\n";
    std::printf("done in %.1f s\n", SecondsSince(started));
    return manifest.good() ? 0 : 1;
}
} // namespace

int main(int argc, char *argv[])
{
    Arguments arguments;
    Settings settings;
    IndexFacts facts;
    if (!ParseArguments(argc, argv, arguments))
    {
        std::fprintf(stderr, "usage: pqsidebuilder --index <index dir> --config <ini> --output <dir>\n");
        return 2;
    }
    if (!ReadSettings(arguments.config, settings) || !ReadIndexFacts(arguments.index, facts))
        return 1;
    // The side-file directory is created if needed; existing side files in it are replaced.
    std::error_code created;
    std::filesystem::create_directories(arguments.output, created);
    if (created)
    {
        std::fprintf(stderr, "cannot create %s: %s\n", arguments.output.c_str(), created.message().c_str());
        return 1;
    }
    std::printf("pqsidebuilder: subspaces %d, train samples %d, threads %d, train threads %d\n", settings.subspaces,
                settings.trainSamples, settings.threads, settings.trainThreads);

    // The value type of the index vectors selects the template instance.
    switch (facts.valueType)
    {
    case SPTAG::VectorValueType::UInt8:
        return Build<std::uint8_t>(arguments, settings, facts);
    case SPTAG::VectorValueType::Int8:
        return Build<std::int8_t>(arguments, settings, facts);
    case SPTAG::VectorValueType::Int16:
        return Build<std::int16_t>(arguments, settings, facts);
    case SPTAG::VectorValueType::Float:
        return Build<float>(arguments, settings, facts);
    default:
        std::fprintf(stderr, "unsupported value type\n");
        return 1;
    }
}
