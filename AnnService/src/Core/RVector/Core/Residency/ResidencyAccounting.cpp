// Residency byte accounting: the incremental Measure* family.
#include "src/Core/RVector/Core/Residency/ResidencyImpl.h"

namespace SPTAG
{
namespace RVECTOR
{

std::uint64_t Residency::Impl::MeasureResidentHostBytes(std::uint64_t *externalPins) const
{
    // Counts the certificate list and each live certificate with its descriptor once (sizeof
    // only; allocator overhead shows in process RSS).
    std::uint64_t bytes = certificates.capacity() * sizeof(certificates.front());
    if (externalPins)
        *externalPins = 0;

    for (const auto &weak : certificates)
    {
        if (const std::shared_ptr<residency_detail::ResidentPostingCertificate> certificate = weak.lock())
        {
            ChangeTotal(bytes, sizeof(ResidentPostingCertificate) + sizeof(ResidentPostingDescriptor), true);
            if (externalPins)
                ChangeTotal(*externalPins, certificate->externalPins.load(std::memory_order_acquire), true);
        }
    }

    return bytes;
}

// total += value (or -= value) with overflow/underflow checks.
void Residency::Impl::ChangeTotal(std::uint64_t &total, std::uint64_t value, bool add)
{
    if (add)
    {
        // Not caught selectively by Residency, so it surfaces as a BackendFailure.
        total = CheckedAddOrThrow<std::overflow_error>(total, value, "Resident descriptor total overflow");
    }
    else
    {
        if (value > total)
            throw std::logic_error("Resident descriptor total underflow");
        total -= value;
    }
}

// Production accounting behind Measure() (contract at Measure()). Uses per-pass OwnedPosting
// marks instead of hash sets; the fast path checks detached pins per posting (inDirectory) and
// only the slow path walks the directory.
ResidencyStats Residency::Impl::MeasureCurrent(const Mutation *mutation,
                                                                   bool projectReplacement) const
{
    const std::vector<std::shared_ptr<EpochLifetime>> live = LiveEpochs();
    const std::uint64_t pass = ++accountingPass;

    // Only the slow path (old live epochs) needs the full directory walk below.
    const bool onlyCurrentEpoch = live.empty() || (live.size() == 1 && live.front() == currentLifetime);

    // A posting survives when it is the directory owner of its ID (inDirectory, kept by Commit
    // and Reset) and the mutation does not remove it.
    const auto survives = [&](const OwnedPosting &posting) {
        if (!posting.inDirectory)
            return false;
        return !(mutation && mutation->removedOwners.count(&posting));
    };

    // Phase 1 (slow path only): mark the owners the directory keeps after `mutation`.
    if (!onlyCurrentEpoch)
    {
        for (const auto &entry : postingDirectory)
        {
            const OwnedPosting *owner = entry.second.get();
            if (mutation && mutation->removedOwners.count(owner))
                continue;
            owner->activeMark = pass;
        }
    }

    // Phase 2: collect "detached" tokens and certificates, whose posting is not a surviving
    // directory owner; their bytes stay live while pinned. Certificates count only when accounted
    // (CertificateIsAccounted). Added owners are marked only after this scan.
    DetachedPins detached;
    for (const auto &weak : readyTokens)
    {
        std::shared_ptr<const ReadyPostingToken> token = weak.lock();
        if (token && !survives(*token->state_->certificate->posting))
            detached.tokens.push_back(std::move(token));
    }

    for (const auto &weak : certificates)
    {
        std::shared_ptr<residency_detail::ResidentPostingCertificate> certificate = weak.lock();
        if (certificate && CertificateIsAccounted(*certificate) && !survives(*certificate->posting))
            detached.certificates.push_back(std::move(certificate));
    }

    // Phase 3: mark the mutation's added owners active (for a detached posting: "added").
    if (mutation)
    {
        for (const auto &owner : mutation->addedOwners)
        {
            owner->activeMark = pass;
        }
    }

    // Only old live epochs force the slow path; detached pins are common under Demand Push.
    if (onlyCurrentEpoch)
    {
        // Current epoch only: the unique segment union is known. LRU victims still count in peak
        // usage until commit; new owners add bytes, shared CIDs do not add them twice.
        Observe(config.observation, &ObservationCollector::residencyAccountingFastPaths);

        ResidencyStats result;
        result.activeRows = rows.size();
        result.liveEpochs = live.size();
        result.liveSegmentBytes = activeSegmentBytes;
        if (mutation && !AddBytes(mutation->addedBytes, result.liveSegmentBytes))
            throw std::overflow_error("Resident peak segment accounting overflow");

        // `retiring`: the current epoch will be replaced while a reader holds it, so its metadata
        // and the removed owners are charged as retired.
        const bool retiring = !live.empty() && projectReplacement && currentEpoch && currentEpoch.use_count() > 1;
        if (!live.empty())
        {
            result.liveMetadataBytes = currentLifetime->metadataBytes;
            result.livePostingOwnerListBytes = currentLifetime->postingOwnerListBytes;
            result.postingOwnerListEntries = currentLifetime->postingOwners.size();
            if (retiring)
            {
                result.retiredBytes = currentLifetime->metadataBytes;
                if (mutation && !AddBytes(mutation->removedBytes, result.retiredBytes))
                    throw std::overflow_error("Resident retired accounting overflow");
            }
        }

        // Charge each posting pinned by a detached token or certificate once (same result as
        // MeasureFullMarked). A detached posting is:
        //   - added by the mutation: already in addedBytes, never retired;
        //   - removed by the mutation: already live; retired via removedBytes when `retiring`,
        //     otherwise retired because the pin outlives the replacement;
        //   - outside the directory: live and retired.
        if (!detached.tokens.empty() || !detached.certificates.empty())
        {
            Observe(config.observation, &ObservationCollector::residencyAccountingFastPathsWithPins);

            const auto chargePinned = [&](const OwnedPosting &posting) {
                // liveMark deduplicates the pins of this pass (unused elsewhere on the fast path).
                if (posting.liveMark == pass)
                    return;
                posting.liveMark = pass;

                const bool active = posting.activeMark == pass;
                const bool removed = mutation && mutation->removedOwners.count(&posting) != 0;
                if (!active && !removed && !AddBytes(posting.segmentBytes, result.liveSegmentBytes))
                    throw std::overflow_error("Resident segment accounting overflow");
                if (!active && !(retiring && removed) &&
                    !AddBytes(posting.segmentBytes, result.retiredBytes))
                    throw std::overflow_error("Retired segment accounting overflow");
            };

            for (const auto &token : detached.tokens)
                chargePinned(*token->state_->certificate->posting);

            // Phase 2 kept only accounted certificates.
            for (const auto &certificate : detached.certificates)
                chargePinned(*certificate->posting);
        }

        return result;
    }

    // Old readers in flight: exact physical union across live epochs (cached owner lists).
    Observe(config.observation, &ObservationCollector::residencyAccountingFullPaths);
    return MeasureFullMarked(mutation, pass, live, detached, projectReplacement);
}

// Device bytes of the epoch metadata that `live` epochs keep. The staying epoch goes first, so
// every owner a later epoch adds is kept only by retiring epochs.
Residency::Impl::MetadataTotals Residency::Impl::MeasureMetadata(
    const std::vector<std::shared_ptr<EpochLifetime>> &live, bool retiresCurrent) const
{
    MetadataTotals totals;
    std::unordered_set<const void *> counted;
    std::vector<GpuMetadataOwner> owners;

    // Adds one epoch's owners not yet counted; an epoch that no longer locks counts for nothing.
    const auto addEpoch = [&](const EpochLifetime &lifetime, bool retiring) {
        const std::shared_ptr<const GpuEpoch> epoch = lifetime.epoch.lock();
        if (!epoch)
            return;

        owners.clear();
        epoch->AppendMetadataOwners(owners);
        for (const GpuMetadataOwner &owner : owners)
        {
            if (!counted.insert(owner.identity).second)
                continue;
            if (!AddBytes(owner.bytes, totals.live) ||
                (retiring && !AddBytes(owner.bytes, totals.retired)))
                throw std::overflow_error("Resident metadata accounting overflow");
        }
    };

    for (const auto &epoch : live)
    {
        if (epoch == currentLifetime && !retiresCurrent)
            addEpoch(*epoch, false);
    }

    for (const auto &epoch : live)
    {
        if (epoch != currentLifetime || retiresCurrent)
            addEpoch(*epoch, true);
    }

    return totals;
}

// Full multi-epoch accounting with marks: live epochs, then detached pins, then active owners.
ResidencyStats Residency::Impl::MeasureFullMarked(
    const Mutation *mutation, std::uint64_t pass,
    const std::vector<std::shared_ptr<EpochLifetime>> &live, const DetachedPins &detached,
    bool projectReplacement) const
{
    ResidencyStats result;
    result.activeRows = rows.size();

    // Each physical owner is charged once as live and once at most as retired in this pass.
    const auto isActive = [pass](const OwnedPosting &posting) { return posting.activeMark == pass; };
    const auto addLive = [&](const OwnedPosting &posting) {
        if (posting.liveMark == pass)
            return;
        posting.liveMark = pass;
        if (!AddBytes(posting.segmentBytes, result.liveSegmentBytes))
            throw std::overflow_error("Resident segment accounting overflow");
    };

    const auto addRetired = [&](const OwnedPosting &posting) {
        if (posting.retiredMark == pass)
            return;
        posting.retiredMark = pass;
        if (!AddBytes(posting.segmentBytes, result.retiredBytes))
            throw std::overflow_error("Retired segment accounting overflow");
    };

    // The current epoch retires if replaced while a GPU ticket or snapshot holds it; its bytes
    // count in peak usage meanwhile. Read before MeasureMetadata locks (references) the epochs.
    const bool retiresCurrent = projectReplacement && currentEpoch && currentEpoch.use_count() > 1;
    const MetadataTotals metadata = MeasureMetadata(live, retiresCurrent);
    if (!AddBytes(metadata.live, result.liveMetadataBytes) ||
        !AddBytes(metadata.retired, result.retiredBytes))
        throw std::overflow_error("Resident metadata accounting overflow");

    for (const auto &epoch : live)
    {
        ++result.liveEpochs;
        const bool retiring = epoch != currentLifetime || retiresCurrent;
        Observe(config.observation, &ObservationCollector::accountingEpochListsVisited);
        for (const auto &posting : epoch->postingOwners)
        {
            addLive(*posting);
            if (retiring && !isActive(*posting))
                addRetired(*posting);
        }

        result.postingOwnerListEntries += epoch->postingOwners.size();

        // Host bookkeeping is separate from device metadata and segment budgets.
        if (!AddBytes(epoch->postingOwnerListBytes, result.livePostingOwnerListBytes))
            throw std::overflow_error("Resident host owner-list bytes overflow");
    }

    // Postings pinned by detached READY tokens and accounted certificates.
    for (const auto &token : detached.tokens)
    {
        const auto &posting = *token->state_->certificate->posting;
        addLive(posting);
        if (!isActive(posting))
            addRetired(posting);
    }

    for (const auto &certificate : detached.certificates)
    {
        if (!CertificateIsAccounted(*certificate))
            continue;
        const auto &posting = *certificate->posting;
        addLive(posting);
        if (!isActive(posting))
            addRetired(posting);
    }

    // Peak preflight: every surviving directory owner and every added owner, before upload.
    for (const auto &entry : postingDirectory)
    {
        if (!mutation || !mutation->removedOwners.count(entry.second.get()))
            addLive(*entry.second);
    }

    if (mutation)
    {
        for (const auto &owner : mutation->addedOwners)
            addLive(*owner);
    }

    return result;
}

} // namespace RVECTOR
} // namespace SPTAG
