// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// PQ side-file building blocks.
#include "inc/Core/RVector/PqSide/PqSideFiles.h"
#include "inc/Core/RVector/Fnv1a.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace SPTAG
{
namespace RVECTOR
{
namespace PqSide
{
namespace
{
// FILEIO block size: posting bytes live in 4 KiB blocks.
constexpr std::size_t kBlockBytes = 4096;

// One buffered read or write step for the large side files.
constexpr std::size_t kIoChunkBytes = 64ULL << 20;

// Postings per export reader step; contiguous ranges keep the reads close on disk.
constexpr std::size_t kExportChunkPostings = 1024;

// Vectors one encoding thread takes at a time.
constexpr std::size_t kEncodeChunkVectors = 4096;

struct FileCloser
{
    void operator()(std::FILE *file) const
    {
        if (file != nullptr)
            std::fclose(file);
    }
};

using FileHandle = std::unique_ptr<std::FILE, FileCloser>;

// Releases a buffer from posix_memalign.
struct AlignedFree
{
    void operator()(char *buffer) const
    {
        std::free(buffer);
    }
};

// "<what> <path>: <errno text>" for the most recent failed system call.
std::string SystemError(const std::string &what, const std::string &path)
{
    return what + " " + path + ": " + std::strerror(errno);
}

// Reads exactly `bytes` bytes in chunks; false on a short read or an error.
bool ReadExact(std::FILE *file, void *data, std::size_t bytes)
{
    auto *out = static_cast<char *>(data);
    while (bytes > 0)
    {
        const std::size_t step = (std::min)(bytes, kIoChunkBytes);
        if (std::fread(out, 1, step, file) != step)
            return false;
        out += step;
        bytes -= step;
    }

    return true;
}

// Writes exactly `bytes` bytes in chunks; false on an error.
bool WriteExact(std::FILE *file, const void *data, std::size_t bytes)
{
    const auto *in = static_cast<const char *>(data);
    while (bytes > 0)
    {
        const std::size_t step = (std::min)(bytes, kIoChunkBytes);
        if (std::fwrite(in, 1, step, file) != step)
            return false;
        in += step;
        bytes -= step;
    }

    return true;
}

// pread of exactly `bytes` bytes at `offset`, retrying after signals; false on an error or EOF.
bool PreadExact(int descriptor, char *data, std::size_t bytes, std::uint64_t offset)
{
    while (bytes > 0)
    {
        const ssize_t got = ::pread(descriptor, data, bytes, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return false;
        data += got;
        bytes -= static_cast<std::size_t>(got);
        offset += static_cast<std::uint64_t>(got);
    }

    return true;
}

// Size of a file in bytes; false when it cannot be inspected.
bool FileBytes(const std::string &path, std::uint64_t &bytes)
{
    struct stat info;
    if (::stat(path.c_str(), &info) != 0)
        return false;
    bytes = static_cast<std::uint64_t>(info.st_size);
    return true;
}

// Payload size implied by a header: the code table, or the offsets plus the member VIDs.
bool PayloadBytes(const char (&magic)[8], const SideFileHeader &header, std::uint64_t &bytes)
{
    if (std::memcmp(magic, kCodesMagic, sizeof(kCodesMagic)) == 0)
    {
        bytes = header.vectorCount * header.subspaces;
        return true;
    }

    if (std::memcmp(magic, kListsMagic, sizeof(kListsMagic)) == 0)
    {
        bytes = (header.postingCount + 1) * sizeof(std::uint64_t) + header.totalRows * sizeof(std::int32_t);
        return true;
    }

    return false;
}

// Writes `header` and the payload pieces through a temporary file renamed at the end, so a
// reader never sees a half-written side file.
ErrorCode WriteSideFile(const std::string &path, const SideFileHeader &header,
                        const std::vector<std::pair<const void *, std::size_t>> &pieces, std::string &error)
{
    const std::string temporary = path + ".tmp";
    FileHandle file(std::fopen(temporary.c_str(), "wb"));
    if (!file)
    {
        error = SystemError("cannot create", temporary);
        return ErrorCode::FailedCreateFile;
    }

    bool written = WriteExact(file.get(), &header, sizeof(header));
    for (const auto &piece : pieces)
        written = written && WriteExact(file.get(), piece.first, piece.second);

    // fclose flushes the stdio buffer; its result is part of the write check.
    std::FILE *raw = file.release();
    written = (std::fclose(raw) == 0) && written;
    if (!written)
    {
        error = SystemError("cannot write", temporary);
        std::remove(temporary.c_str());
        return ErrorCode::DiskIOFail;
    }

    if (std::rename(temporary.c_str(), path.c_str()) != 0)
    {
        error = SystemError("cannot rename to", path);
        std::remove(temporary.c_str());
        return ErrorCode::DiskIOFail;
    }

    return ErrorCode::Success;
}
} // namespace

FileIoIndexFiles IndexFilesIn(const std::string &indexDirectory, const std::string &mappingName,
                              const std::string &sizesName, const std::string &checksumName)
{
    FileIoIndexFiles files;
    files.mapping = indexDirectory + FolderSep + mappingName;

    // The FILEIO controller keeps the block data in "<mapping>_postings".
    files.postings = files.mapping + "_postings";
    files.sizes = indexDirectory + FolderSep + sizesName;
    files.checksums = indexDirectory + FolderSep + checksumName;
    return files;
}

ErrorCode DigestIndexFiles(const FileIoIndexFiles &files, std::uint64_t &digest, std::string &error)
{
    std::uint64_t state = kFnvOffsetBasis;
    std::vector<char> chunk(kIoChunkBytes);

    // Hash ssdinfo first, then checksum, as one byte stream.
    for (const std::string *path : {&files.sizes, &files.checksums})
    {
        FileHandle file(std::fopen(path->c_str(), "rb"));
        if (!file)
        {
            error = SystemError("cannot open", *path);
            return ErrorCode::FailedOpenFile;
        }

        while (true)
        {
            const std::size_t got = std::fread(chunk.data(), 1, chunk.size(), file.get());
            state = Fnv1a64(chunk.data(), got, state);
            if (got < chunk.size())
            {
                if (std::ferror(file.get()))
                {
                    error = SystemError("cannot read", *path);
                    return ErrorCode::DiskIOFail;
                }

                break;
            }
        }
    }

    digest = state;
    return ErrorCode::Success;
}

ErrorCode ReadPostingRowCounts(const std::string &sizesPath, std::vector<std::int32_t> &counts, std::string &error)
{
    FileHandle file(std::fopen(sizesPath.c_str(), "rb"));
    if (!file)
    {
        error = SystemError("cannot open", sizesPath);
        return ErrorCode::FailedOpenFile;
    }

    // Dataset<int> layout: int32 rows, int32 columns, then rows * columns values.
    std::int32_t rows = 0;
    std::int32_t columns = 0;
    if (!ReadExact(file.get(), &rows, sizeof(rows)) || !ReadExact(file.get(), &columns, sizeof(columns)))
    {
        error = "truncated header in " + sizesPath;
        return ErrorCode::DiskIOFail;
    }

    std::uint64_t fileBytes = 0;
    const std::uint64_t expected = 2 * sizeof(std::int32_t) + std::uint64_t(rows < 0 ? 0 : rows) * sizeof(std::int32_t);
    if (rows < 0 || columns != 1 || !FileBytes(sizesPath, fileBytes) || fileBytes != expected)
    {
        error = "unexpected ssdinfo layout in " + sizesPath + " (rows " + std::to_string(rows) + ", columns " +
                std::to_string(columns) + ")";
        return ErrorCode::Fail;
    }

    counts.resize(static_cast<std::size_t>(rows));
    if (!ReadExact(file.get(), counts.data(), counts.size() * sizeof(std::int32_t)))
    {
        error = "truncated row counts in " + sizesPath;
        return ErrorCode::DiskIOFail;
    }

    return ErrorCode::Success;
}

ErrorCode ExportMemberLists(const FileIoIndexFiles &files, std::size_t rowBytes, int threads, MemberLists &lists,
                            ExportStats &stats, std::string &error)
{
    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    stats = ExportStats();
    
    if (rowBytes <= kPostingRowMetaBytes)
    {
        error = "posting row size " + std::to_string(rowBytes) + " leaves no vector bytes";
        return ErrorCode::Fail;
    }

    threads = (std::max)(1, threads);

    // Phase 1: row counts (ssdinfo) and the block mapping table (ssdmapping).
    std::vector<std::int32_t> counts;
    if (ReadPostingRowCounts(files.sizes, counts, error) != ErrorCode::Success)
        return ErrorCode::Fail;

    FileHandle mapping(std::fopen(files.mapping.c_str(), "rb"));
    if (!mapping)
    {
        error = SystemError("cannot open", files.mapping);
        return ErrorCode::FailedOpenFile;
    }

    std::int32_t mappingRows = 0;
    std::int32_t columns = 0;

    if (!ReadExact(mapping.get(), &mappingRows, sizeof(mappingRows)) ||
        !ReadExact(mapping.get(), &columns, sizeof(columns)))
    {
        error = "truncated header in " + files.mapping;
        return ErrorCode::DiskIOFail;
    }

    // Every mapping row is [byte size, block id 0, block id 1, ...]; at least one block column.
    if (columns < 2 || mappingRows < 0 || static_cast<std::size_t>(mappingRows) != counts.size())
    {
        error = "ssdmapping (" + std::to_string(mappingRows) + " postings, " + std::to_string(columns) +
                " columns) does not match ssdinfo (" + std::to_string(counts.size()) + " postings)";
        return ErrorCode::Fail;
    }
    
    const std::size_t postings = counts.size();
    const std::size_t width = static_cast<std::size_t>(columns);
    std::vector<std::int64_t> table(postings * width);

    if (!ReadExact(mapping.get(), table.data(), table.size() * sizeof(std::int64_t)))
    {
        error = "truncated mapping rows in " + files.mapping;
        return ErrorCode::DiskIOFail;
    }

    mapping.reset();

    // Phase 2: offsets = prefix sums of the row counts; each reader fills its postings' VID ranges.
    lists.offsets.assign(postings + 1, 0);
    for (std::size_t posting = 0; posting < postings; ++posting)
    {
        if (counts[posting] < 0)
        {
            error = "negative row count for posting " + std::to_string(posting);
            return ErrorCode::Fail;
        }

        lists.offsets[posting + 1] = lists.offsets[posting] + static_cast<std::uint64_t>(counts[posting]);

    }

    lists.vids.assign(lists.offsets.back(), 0);

    // Phase 3: the posting file, with O_DIRECT where the file system supports it (tmpfs does not).
    int descriptor = ::open(files.postings.c_str(), O_RDONLY | O_DIRECT);
    if (descriptor < 0 && errno == EINVAL)
        descriptor = ::open(files.postings.c_str(), O_RDONLY);

    if (descriptor < 0)
    {
        error = SystemError("cannot open", files.postings);
        return ErrorCode::FailedOpenFile;
    }

    // Phase 4: readers copy each row's VID, one chunk of postings at a time; the first failure
    // stops all readers.
    const std::size_t maxBlocks = width - 1;

    std::atomic<std::size_t> nextPosting(0);
    std::atomic<bool> failed(false);
    std::mutex errorMutex;
    std::string firstError;
    std::atomic<std::uint64_t> emptyPostings(0), exportedRows(0), bytesRead(0);

    auto fail = [&](const std::string &message) {
        std::lock_guard<std::mutex> lock(errorMutex);
        if (!failed.exchange(true))
            firstError = message;
    };

    auto reader = [&]() {
        // One aligned buffer for the longest posting the mapping can describe.
        char *raw = nullptr;
        if (::posix_memalign(reinterpret_cast<void **>(&raw), kBlockBytes, maxBlocks * kBlockBytes) != 0)
        {
            fail("cannot allocate an aligned read buffer");
            return;
        }

        std::unique_ptr<char, AlignedFree> buffer(raw);

        while (!failed.load(std::memory_order_relaxed))
        {
            const std::size_t begin = nextPosting.fetch_add(kExportChunkPostings);
            if (begin >= postings)
                break;

            const std::size_t end = (std::min)(postings, begin + kExportChunkPostings);
            for (std::size_t posting = begin; posting < end && !failed.load(std::memory_order_relaxed); ++posting)
            {
                const std::int64_t *row = table.data() + posting * width;
                const std::uint64_t rows = static_cast<std::uint64_t>(counts[posting]);
                const std::int64_t bytes = row[0];

                // A missing (-1) or empty posting must have no rows in ssdinfo either.
                if (bytes <= 0 || rows == 0)
                {
                    if (rows != 0 || bytes > 0)
                    {
                        fail("posting " + std::to_string(posting) + ": mapping bytes " + std::to_string(bytes) +
                             " but ssdinfo rows " + std::to_string(rows));
                        return;
                    }

                    emptyPostings.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }

                if (static_cast<std::uint64_t>(bytes) != rows * rowBytes)
                {
                    fail("posting " + std::to_string(posting) + ": mapping bytes " + std::to_string(bytes) +
                         " != rows " + std::to_string(rows) + " * row size " + std::to_string(rowBytes));
                    return;
                }

                const std::size_t blocks = (static_cast<std::size_t>(bytes) + kBlockBytes - 1) / kBlockBytes;

                if (blocks > maxBlocks)
                {
                    fail("posting " + std::to_string(posting) + " needs " + std::to_string(blocks) +
                         " blocks, more than the mapping width");
                    return;
                }

                // One pread per run of consecutive block ids; block i lands at buffer page i.
                std::size_t block = 0;
                while (block < blocks)
                {
                    const std::int64_t first = row[1 + block];
                    if (first < 0)
                    {
                        fail("posting " + std::to_string(posting) + " has a negative block id");
                        return;
                    }

                    std::size_t run = 1;
                    while (block + run < blocks && row[1 + block + run] == first + static_cast<std::int64_t>(run))
                        ++run;

                    const std::size_t want = run * kBlockBytes;
                    if (!PreadExact(descriptor, buffer.get() + block * kBlockBytes, want,
                                    static_cast<std::uint64_t>(first) * kBlockBytes))
                    {
                        fail(SystemError("cannot read posting " + std::to_string(posting) + " from", files.postings));
                        return;
                    }

                    bytesRead.fetch_add(want, std::memory_order_relaxed);
                    block += run;
                }

                // Row r starts at byte r * rowBytes and begins with its int32 VID.
                std::int32_t *out = lists.vids.data() + lists.offsets[posting];
                for (std::uint64_t r = 0; r < rows; ++r)
                    std::memcpy(out + r, buffer.get() + r * rowBytes, sizeof(std::int32_t));

                exportedRows.fetch_add(rows, std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> readers;
    readers.reserve(static_cast<std::size_t>(threads));

    for (int t = 0; t < threads; ++t)
        readers.emplace_back(reader);

    for (auto &thread : readers)
        thread.join();

    ::close(descriptor);

    if (failed.load())
    {
        error = firstError;
        return ErrorCode::Fail;
    }

    stats.postings = postings;
    stats.emptyPostings = emptyPostings.load();
    stats.rows = exportedRows.load();
    stats.bytesRead = bytesRead.load();
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    return ErrorCode::Success;
}

std::vector<SizeType> EvenSampleIds(SizeType count, SizeType samples)
{
    std::vector<SizeType> ids;
    if (count <= 0 || samples <= 0)
        return ids;

    const std::uint64_t taken = static_cast<std::uint64_t>((std::min)(count, samples));
    ids.reserve(static_cast<std::size_t>(taken));

    // i * count / taken is strictly increasing in i because count >= taken.
    for (std::uint64_t i = 0; i < taken; ++i)
        ids.push_back(static_cast<SizeType>(i * static_cast<std::uint64_t>(count) / taken));

    return ids;
}

void EncodeVectors(const COMMON::IQuantizer &quantizer, const std::uint8_t *vectors, std::size_t vectorBytes,
                   std::size_t count, std::uint8_t *codes, int threads)
{
    const std::size_t codeBytes = static_cast<std::size_t>(quantizer.GetNumSubvectors());
    std::atomic<std::size_t> nextVector(0);

    auto encoder = [&]() {
        while (true)
        {
            const std::size_t begin = nextVector.fetch_add(kEncodeChunkVectors);
            if (begin >= count)
                return;

            const std::size_t end = (std::min)(count, begin + kEncodeChunkVectors);

            // ADC = false: nearest centroid per subspace (the stored code).
            for (std::size_t i = begin; i < end; ++i)
                quantizer.QuantizeVector(vectors + i * vectorBytes, codes + i * codeBytes, false);
        }
    };

    std::vector<std::thread> encoders;
    const int workers = (std::max)(1, threads);
    encoders.reserve(static_cast<std::size_t>(workers));

    for (int t = 0; t < workers; ++t)
        encoders.emplace_back(encoder);

    for (auto &thread : encoders)
        thread.join();
}

SideFileHeader MakeHeader(const char (&magic)[8], std::uint32_t subspaces, std::uint32_t dimension,
                          std::uint32_t valueType, std::uint64_t vectorCount, std::uint64_t postingCount,
                          std::uint64_t totalRows, std::uint64_t indexDigest)
{
    SideFileHeader header;

    std::memset(&header, 0, sizeof(header));
    std::memcpy(header.magic, magic, sizeof(header.magic));

    header.version = kFormatVersion;
    header.subspaces = subspaces;
    header.dimension = dimension;
    header.valueType = valueType;
    header.vectorCount = vectorCount;
    header.postingCount = postingCount;
    header.totalRows = totalRows;
    header.indexDigest = indexDigest;

    return header;
}

ErrorCode WriteCodesFile(const std::string &path, const SideFileHeader &header, const std::vector<std::uint8_t> &codes,
                         std::string &error)
{
    if (std::memcmp(header.magic, kCodesMagic, sizeof(kCodesMagic)) != 0 ||
        codes.size() != header.vectorCount * header.subspaces)
    {
        error = "code payload does not match the header of " + path;
        return ErrorCode::Fail;
    }

    return WriteSideFile(path, header, {{codes.data(), codes.size()}}, error);
}

ErrorCode WriteListsFile(const std::string &path, const SideFileHeader &header, const MemberLists &lists,
                         std::string &error)
{
    if (std::memcmp(header.magic, kListsMagic, sizeof(kListsMagic)) != 0 ||
        lists.offsets.size() != header.postingCount + 1 || lists.offsets.front() != 0 ||
        lists.offsets.back() != header.totalRows || lists.vids.size() != header.totalRows)
    {
        error = "member lists do not match the header of " + path;
        return ErrorCode::Fail;
    }

    return WriteSideFile(path, header,
                         {{lists.offsets.data(), lists.offsets.size() * sizeof(std::uint64_t)},
                          {lists.vids.data(), lists.vids.size() * sizeof(std::int32_t)}},
                         error);
}

ErrorCode ReadSideFileHeader(const std::string &path, const char (&magic)[8], SideFileHeader &header,
                             std::uint64_t &fileBytes, std::string &error)
{
    FileHandle file(std::fopen(path.c_str(), "rb"));
    if (!file)
    {
        error = SystemError("cannot open", path);
        return ErrorCode::FailedOpenFile;
    }

    if (!ReadExact(file.get(), &header, sizeof(header)))
    {
        error = "truncated header in " + path;
        return ErrorCode::DiskIOFail;
    }

    if (std::memcmp(header.magic, magic, sizeof(header.magic)) != 0 || header.version != kFormatVersion)
    {
        error = "unknown magic or version in " + path;
        return ErrorCode::Fail;
    }

    // m must split the dimension into equal subvectors (the codebook layout assumes it).
    if (header.subspaces == 0 || header.dimension == 0 || header.dimension % header.subspaces != 0)
    {
        error = "invalid subspaces " + std::to_string(header.subspaces) + " for dimension " +
                std::to_string(header.dimension) + " in " + path;
        return ErrorCode::Fail;
    }

    std::uint64_t payload = 0;
    if (!PayloadBytes(magic, header, payload) || !FileBytes(path, fileBytes) || fileBytes != sizeof(header) + payload)
    {
        error = "file size of " + path + " does not match its header";
        return ErrorCode::Fail;
    }

    return ErrorCode::Success;
}

ErrorCode ReadCodesFile(const std::string &path, SideFileHeader &header, std::vector<std::uint8_t> &codes,
                        std::string &error)
{
    std::uint64_t fileBytes = 0;
    if (ReadSideFileHeader(path, kCodesMagic, header, fileBytes, error) != ErrorCode::Success)
        return ErrorCode::Fail;

    FileHandle file(std::fopen(path.c_str(), "rb"));
    if (!file || std::fseek(file.get(), static_cast<long>(sizeof(header)), SEEK_SET) != 0)
    {
        error = SystemError("cannot open", path);
        return ErrorCode::FailedOpenFile;
    }

    codes.resize(static_cast<std::size_t>(header.vectorCount * header.subspaces));
    if (!ReadExact(file.get(), codes.data(), codes.size()))
    {
        error = "truncated codes in " + path;
        return ErrorCode::DiskIOFail;
    }

    return ErrorCode::Success;
}

ErrorCode ReadListsFile(const std::string &path, SideFileHeader &header, MemberLists &lists, std::string &error)
{
    std::uint64_t fileBytes = 0;
    if (ReadSideFileHeader(path, kListsMagic, header, fileBytes, error) != ErrorCode::Success)
        return ErrorCode::Fail;

    FileHandle file(std::fopen(path.c_str(), "rb"));
    if (!file || std::fseek(file.get(), static_cast<long>(sizeof(header)), SEEK_SET) != 0)
    {
        error = SystemError("cannot open", path);
        return ErrorCode::FailedOpenFile;
    }

    lists.offsets.resize(static_cast<std::size_t>(header.postingCount + 1));
    lists.vids.resize(static_cast<std::size_t>(header.totalRows));
    if (!ReadExact(file.get(), lists.offsets.data(), lists.offsets.size() * sizeof(std::uint64_t)) ||
        !ReadExact(file.get(), lists.vids.data(), lists.vids.size() * sizeof(std::int32_t)))
    {
        error = "truncated member lists in " + path;
        return ErrorCode::DiskIOFail;
    }

    // Offsets must start at 0, never decrease and end at the number of stored VIDs.
    bool ordered = lists.offsets.front() == 0 && lists.offsets.back() == header.totalRows;
    for (std::size_t i = 1; ordered && i < lists.offsets.size(); ++i)
        ordered = lists.offsets[i] >= lists.offsets[i - 1];

    if (!ordered)
    {
        error = "member list offsets are not ordered in " + path;
        return ErrorCode::Fail;
    }
    
    return ErrorCode::Success;
}

} // namespace PqSide
} // namespace RVECTOR
} // namespace SPTAG
