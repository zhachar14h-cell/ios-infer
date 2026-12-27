#include "q4ios/mtp_speculative.h"
#include "q4ios/tokenizer.h"
#include "posix_io.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>

namespace q4ios {
using detail::check;
namespace {
double mass(const Distribution& p, uint32_t token) {
    auto it=std::lower_bound(p.begin(),p.end(),token,[](auto a, auto b){ return a.id<b; });
    return it!=p.end() && it->id==token ? it->mass : 0;
}
void normalize(Distribution& p, double sum) {
    check(sum>0 && std::isfinite(sum),"empty sampling support");
    for (auto& item:p) item.mass/=sum;
}
void validateSampling(size_t vocab, const Sampling& s) {
    check(vocab && vocab<=248320 && s.topP>0 && s.topP<=1 &&
          std::isfinite(s.minP) && s.minP>=0 && s.minP<=1 &&
          std::isfinite(s.repetitionPenalty) && s.repetitionPenalty>0 &&
          std::isfinite(s.presencePenalty) && (s.greedy || (s.temperature>0 && std::isfinite(s.temperature))),
          "invalid sampling parameters");
}
double penalizeLogit(double v, const Sampling& s) {
    if (s.repetitionPenalty!=1.0)
        v=v>0 ? v/s.repetitionPenalty : v*s.repetitionPenalty;
    return v-s.presencePenalty;
}
void finishDistribution(Distribution& p, const Sampling& s) {
    auto count=s.topK ? std::min<size_t>(s.topK,p.size()) : p.size();
    check(count,"empty sampling support");
    std::partial_sort(p.begin(),p.begin()+count,p.end(),[](auto a,auto b) {
        return a.mass==b.mass ? a.id<b.id : a.mass>b.mass;
    });
    p.resize(count);
    const double hi=p.front().mass;
    double sum=0;
    for (auto& x:p) {
        x.mass=std::exp((x.mass-hi)/s.temperature);
        sum+=x.mass;
    }
    if (s.minP>0) {
        // Masses are relative to the best token. Top-p uses only surviving mass.
        size_t keep=1;
        while (keep<p.size() && p[keep].mass>=s.minP) ++keep;
        p.resize(keep);
        sum=0;
        for (const auto& x:p) sum+=x.mass;
    }
    double kept=0;
    size_t n=0;
    while (n<p.size() && p[n].mass>0 && (s.topP==1 || kept<s.topP*sum))
        kept+=p[n++].mass;
    p.resize(n);
    normalize(p,kept);
    std::sort(p.begin(),p.end(),[](auto a,auto b){ return a.id<b.id; });
}

// Reuse the candidate and history buffers across prompt, draft and target
// draws. Only penalized IDs require the original logit row.
struct Sampler {
    const Sampling& s;
    size_t vocab;
    std::vector<uint32_t> seen{};
    Distribution p{};

    Distribution& fromTopUnseen(std::span<const TopKPair> unseen, std::span<const float> logits={},
                                std::span<const uint32_t> generated={}) {
        return mergeTopUnseen(unseen,logits,generated,vocab,[](uint32_t id) { return id; });
    }
    Distribution& fromTopUnseenShortlist(std::span<const TopKPair> unseen, std::span<const uint32_t> shortlist,
                                         std::span<const float> shortlistLogits={},
                                         std::span<const uint32_t> mappedSeenSlots={}) {
        return mergeTopUnseen(unseen,shortlistLogits,mappedSeenSlots,shortlist.size(),
                              [shortlist](uint32_t slot) { return shortlist[slot]; });
    }
    // The GPU masks and ranks row indices. Convert to vocabulary IDs before
    // tie-breaking, top-P sampling and matching the proposal against the target.
    Distribution& mergeTopUnseen(std::span<const TopKPair> unseen, std::span<const float> logits,
                                 std::span<const uint32_t> history, size_t rows, const auto& vocabId) {
        validateSampling(vocab,s);
        check(s.usesGpuTopK() && unseen.size()==s.topK,"invalid top-k reduction");
        seen.clear();
        if (s.hasPenalty() && !history.empty()) {
            seen.assign(history.begin(),history.end());
            std::sort(seen.begin(),seen.end());
            seen.erase(std::unique(seen.begin(),seen.end()),seen.end());
        }
        // Any omitted unseen ID already loses to k other unseen IDs,
        // regardless of the sign or magnitude of the penalty.
        p.clear();
        if (p.capacity()<s.topK+seen.size())
            p.reserve(std::max(s.topK+seen.size(),2*p.capacity()));
        for (auto [slot,logit]:unseen) {
            check(slot!=UINT32_MAX,"nonfinite target or draft logits");
            if (slot<rows) {
                check(std::isfinite(logit),"nonfinite target or draft logits");
                p.push_back({vocabId(slot),double(logit)});
            }
        }
        for (auto slot:seen) {
            check(slot<logits.size() && slot<rows,"history ID out of range");
            double v=penalizeLogit(logits[slot],s);
            check(std::isfinite(v),"nonfinite target or draft logits");
            p.push_back({vocabId(slot),v});
        }
        finishDistribution(p,s);
        return p;
    }
};
double uniform(std::mt19937_64& rng) { return double(rng()>>11)*0x1p-53; }

bool repeatingSuffix(std::span<const uint32_t> tokens) {
    // Keep the 96-token floor for short loops. Three repeated paragraphs
    // can be a legitimate structured derivation, so require four copies.
    for (size_t p=1;p<=256;++p) {
        size_t n=std::max<size_t>(96,4*p);
        if (tokens.size()<n) break;
        auto suffix=tokens.last(n);
        if (std::equal(suffix.begin()+p,suffix.end(),suffix.begin())) return true;
    }
    return false;
}

void draftSuffix(std::span<const uint32_t> prompt, std::span<const uint32_t> generated,
                 size_t count, std::vector<uint32_t>& inputs, const auto& stop, uint32_t mtpDepth) {
    // Search across the prompt/reply boundary without copying either span.
    const size_t n=prompt.size()+generated.size();
    if (n<3) return;
    auto at=[&](size_t i) { return i<prompt.size() ? prompt[i] : generated[i-prompt.size()]; };
    size_t matchEnd=0, best=0;
    for (size_t end=n-1;end>=2 && end>best && best<16;--end) {
        if (at(end-1)!=at(n-1) || at(end-2)!=at(n-2)) continue;
        size_t len=2;
        while (len<16 && len<end && at(end-1-len)==at(n-1-len)) ++len;
        if (len>best) { best=len; matchEnd=end; }
    }
    if (best<2 || (best==2 && mtpDepth)) return;
    count=std::min<size_t>(count,best>=6 ? 15 : best>=4 ? 7 : best==3 ? 3 : 1);
    for (size_t i=matchEnd;i<matchEnd+count;++i) {
        inputs.push_back(i<n ? at(i) : inputs[1+(i-n)]);
        if (stop(inputs.back())) break;
    }
}
} // namespace

#ifdef Q4IOS_TESTING
bool test::repeatingSuffix(std::span<const uint32_t> tokens) {
    return q4ios::repeatingSuffix(tokens);
}

Distribution distributionFromTopUnseen(std::span<const TopKPair> unseen, std::span<const float> logits,
                                       const Sampling& s, std::span<const uint32_t> generated) {
    Sampler sampler{s,logits.size()};
    sampler.fromTopUnseen(unseen,logits,generated);
    return std::move(sampler.p);
}

std::vector<uint32_t> test::suffixDraft(std::span<const uint32_t> prompt, std::span<const uint32_t> generated,
                                        uint32_t count, uint32_t depth, uint32_t stop) {
    std::vector<uint32_t> inputs{generated.back()};
    draftSuffix(prompt,generated,count,inputs,[&](auto id){return id==stop;},depth);
    return {inputs.begin()+1,inputs.end()};
}
#endif

Distribution distribution(std::span<const float> logits, const Sampling& s,
                          std::span<const uint32_t> generated) {
    validateSampling(logits.size(),s);
    std::vector<uint8_t> seen;
    if (s.hasPenalty() && !generated.empty()) {
        seen.resize(logits.size());
        for (auto id:generated) {
            check(id<seen.size(),"history ID out of range");
            seen[id]=1;
        }
    }
    auto value=[&](uint32_t id) {
        return !seen.empty() && seen[id] ? penalizeLogit(logits[id],s) : double(logits[id]);
    };
    if (s.greedy) {
        double best=-INFINITY;
        uint32_t id=0;
        for (uint32_t i=0;i<logits.size();++i) {
            auto v=value(i);
            check(std::isfinite(v),"nonfinite target or draft logits");
            if (v>best) { best=v; id=i; }
        }
        return {{id,1}};
    }
    Distribution p;
    p.reserve(logits.size());
    for (uint32_t i=0;i<logits.size();++i) {
        auto v=value(i);
        check(std::isfinite(v),"nonfinite target or draft logits");
        p.push_back({i,v});
    }
    finishDistribution(p,s);
    return p;
}

uint32_t draw(const Distribution& p, double u) {
    check(!p.empty() && u>=0 && u<1,"invalid categorical draw");
    for (auto x:p) {
        if (u<x.mass) return x.id;
        u-=x.mass;
    }
    return p.back().id; // FP64 normalization roundoff
}

static Decision rejectWithScratch(const Distribution& p, const Distribution& q, uint32_t y,
                                  double u, double v, Distribution& residual) {
    double qy=mass(q,y);
    check(qy>0 && u>=0 && u<1,"proposal outside draft support or invalid uniform");
    if (u<mass(p,y)/qy) return {true,y};
    residual.clear();
    double total=0;
    auto j=q.begin();
    for (auto x:p) {
        while (j!=q.end() && j->id<x.id) ++j;
        if (j!=q.end() && j->id==x.id) x.mass-=j->mass;
        if (x.mass>0) {
            residual.push_back(x);
            total+=x.mass;
        }
    }
    // FP64 normalization can round every p[i] just below q[i].
    if (total<=0) return {true,y};
    normalize(residual,total);
    return {false,draw(residual,v)};
}

Decision rejectSample(const Distribution& p, const Distribution& q, uint32_t y, double u, double v) {
    Distribution residual;
    return rejectWithScratch(p,q,y,u,v,residual);
}

MtpSpeculative::MtpSpeculative(Kernels& gpu, Arena& arena, Decoder& decoder, Cache& target,
                               Cache& draft, Dimensions d)
    : gpu_(gpu),arena_(arena),decoder_(decoder),target_(target),draft_(draft),d_(d) {}

DecodeResult MtpSpeculative::generate(View last, View initial, uint32_t limit,
                                      uint32_t depth, const Sampling& s, const Commit& commit,
                                      bool syncFinalState, std::span<const uint32_t> prompt, const Grow& grow) {
    size_t pitch=d_.wide()*4;
    const bool gpuTopK=s.usesGpuTopK();
    const bool reduced=s.greedy && initial.bytes==sizeof(uint32_t);
    const bool full=initial.bytes==d_.vocab*sizeof(float);
    const bool pairs=gpuTopK && initial.bytes==s.topK*sizeof(TopKPair);
    check(depth<=16 && last.bytes==pitch && (reduced || full || pairs) && target_.length(),
          "invalid prompt state or MTP depth");
    check(s.ngramDraftDepth<16,"N-gram draft exceeds target verification width");
    auto ensure=[&](uint32_t count) {
        if (count<=target_.capacity()-target_.length()) return true;
        check(bool(grow),"decode exceeds cache capacity");
        gpu_.submit(); // also fence any pending draft rebase
        return grow(target_.length()+count);
    };
    auto stop=[&](uint32_t id) {
        return id==d_.eos || (d_.vocab==Tokenizer::vocabSize && id==Tokenizer::imEnd) ||
               std::find(s.extraStops.begin(),s.extraStops.end(),id)!=s.extraStops.end();
    };
    DecodeResult out;
    if (!limit) return out;
    uint32_t base=16384;
#ifdef Q4IOS_TESTING
    base=test::shortlistBase;
#endif
    constexpr uint32_t cjkCount=6144;
    constexpr auto& controls=Tokenizer::chatControls;
    static_assert(16384+cjkCount+controls.size()<=maxShortlistIds);
    const bool multilingual=d_.vocab>Tokenizer::thinkEnd && base==16384;
    std::vector<uint32_t> shortlistIds;
    View deviceShortlist;
    const bool penalized=s.hasPenalty();
    if (depth && d_.vocab>base && ((s.greedy && !penalized) || (gpuTopK && !s.matchSeed))) {
        shortlistIds.reserve(maxShortlistIds);
        shortlistIds.resize(base);
        std::iota(shortlistIds.begin(),shortlistIds.end(),0u);
        if (multilingual) {
            shortlistIds.resize(base+cjkCount);
            std::iota(shortlistIds.begin()+base,shortlistIds.end(),Tokenizer::cjkStart);
            shortlistIds.insert(shortlistIds.end(),controls.begin(),controls.end());
        }
    }
    const auto staticCount=shortlistIds.size();
    std::vector<int32_t> shortlistSlot;
    std::vector<uint32_t> mappedSeen;
    if (!s.greedy && staticCount && penalized) {
        shortlistSlot.assign(d_.vocab,-1);
        for (uint32_t slot=0;slot<staticCount;++slot) shortlistSlot[shortlistIds[slot]]=int32_t(slot);
        mappedSeen.reserve(std::min(limit,1024u));
    }
    auto remember=[&](uint32_t id) {
        if (!staticCount || id<base || shortlistIds.size()>=maxShortlistIds) return;
        check(id<d_.vocab,"token outside vocabulary");
        if (!shortlistSlot.empty()) {
            if (shortlistSlot[id]>=0) return;
        } else {
            if (multilingual && ((id>=Tokenizer::cjkStart && id<Tokenizer::cjkStart+cjkCount) ||
                                 std::find(controls.begin(),controls.end(),id)!=controls.end())) return;
            if (std::find(shortlistIds.begin()+staticCount,shortlistIds.end(),id)!=shortlistIds.end()) return;
        }
        shortlistIds.push_back(id);
        if (!shortlistSlot.empty()) shortlistSlot[id]=int32_t(shortlistIds.size()-1);
    };
    if (staticCount) for (auto id:prompt) remember(id);
    bool inThinking=false;
    for (auto id:prompt)
        if (id==Tokenizer::thinkStart || id==Tokenizer::thinkEnd) inThinking=id==Tokenizer::thinkStart;
    std::vector<uint32_t> thinkingTokens;
    constexpr uint32_t closeTokens[]={198,Tokenizer::thinkEnd,198};
    std::span<const uint32_t> closing;
    auto append=[&](uint32_t id) {
        out.tokens.push_back(id);
        remember(id);
        if (id==Tokenizer::thinkStart) {
            inThinking=true;
            thinkingTokens.clear();
        } else if (id==Tokenizer::thinkEnd) inThinking=false;
        else if (inThinking) thinkingTokens.push_back(id);
        if (!inThinking || !closing.empty()) return;
        auto reserve=s.thinkingAnswerReserve;
        if ((reserve && limit>uint64_t(reserve)+16 && out.tokens.size()+3>=limit-reserve) ||
            (s.breakThinkingLoops && repeatingSuffix(thinkingTokens)))
            closing=std::span(closeTokens).subspan(id==198 ? 1 : 0);
    };
    auto publish=[&] {
        if (!commit) return true;
        auto previous=depth;
        if (!commit(out,depth)) return false;
        check(depth<=previous,"cannot increase MTP depth mid-sequence");
        return true;
    };
    // Keep proposal, acceptance and correction/bonus randomness independent.
    // Index target draws by output position so a discarded suffix never
    // advances the random stream used in the shared-CDF mode.
    std::mt19937_64 targetRng(s.seed), draftRng(s.seed^0x514d4f45), acceptRng(s.seed^0x41434350);
    std::vector<double> draws(limit);
    for (auto& u:draws) u=uniform(targetRng);
    validateSampling(d_.vocab,s);
    Sampler sampler{s,d_.vocab};
    uint32_t pending;
    if (reduced) pending=*initial.data<uint32_t>();
    else if (gpuTopK) {
        // Preallocate for typical replies. Longer histories grow on demand
        // so a large token limit alone cannot allocate a full logit row.
        auto history=penalized ? std::min(limit,1024u) : 0u;
        sampler.seen.reserve(history);
        sampler.p.reserve(s.topK+history);
        // Fresh prefill already encoded the reduction. Cached prompts and
        // direct callers can still supply the original full row.
        if (full) {
            initial=gpu_.topkLogits(initial,d_.vocab,s.topK);
            gpu_.submit();
        }
        sampler.fromTopUnseen({initial.data<TopKPair>(),s.topK});
        pending=draw(sampler.p,draws[0]);
    } else pending=draw(distribution({initial.data(),d_.vocab},s,{}),draws[0]);
    check(pending<d_.vocab,"nonfinite prompt logits");

    auto reduce=[&](View logits,std::span<const uint32_t> suffix={}) {
        if (s.greedy)
            return penalized ? gpu_.argmax(logits,d_.vocab,out.tokens,suffix) :
                               gpu_.argmax(logits,d_.vocab);
        if (gpuTopK)
            return penalized ? gpu_.topkLogits(logits,d_.vocab,s.topK,out.tokens,suffix) :
                               gpu_.topkLogits(logits,d_.vocab,s.topK);
        return View{};
    };
    auto probabilities=[&](View logits,View winners,size_t row) -> Distribution& {
        auto values=logits.data()+row*d_.vocab;
        if (!s.greedy) {
            if (gpuTopK)
                sampler.fromTopUnseen({winners.data<TopKPair>()+row*s.topK,s.topK},
                                      {values,d_.vocab},out.tokens);
            else sampler.p=distribution({values,d_.vocab},s,out.tokens);
            return sampler.p;
        }
        auto id=winners.data<uint32_t>()[row];
        check(id<=d_.vocab,"nonfinite target or draft logits");
        // Compare just the generated IDs against the best unseen token.
        // Retain FP64 arithmetic and exact tie order for arbitrary penalties.
        if (penalized) {
            double best=id==d_.vocab ? -INFINITY : values[id];
            for (auto seen:out.tokens) {
                double v=penalizeLogit(values[seen],s);
                check(std::isfinite(v),"nonfinite penalized logit");
                if (v>best || (v==best && seen<id)) { best=v; id=seen; }
            }
        }
        check(id<d_.vocab,"empty greedy support");
        sampler.p={{id,1}};
        return sampler.p;
    };
    const auto suffixDepth=s.greedy ? s.ngramDraftDepth : 0;
    // Pressure can disable proposals without invalidating an existing draft.
    const bool maintainDraft=depth!=0;
    constexpr uint32_t maxProposals=15; // row zero belongs to the pending seed
    std::array<Distribution,maxProposals> draftProbabilities;
    Distribution residual;
    if (gpuTopK && !s.matchSeed && depth) {
        residual.reserve(s.topK);
        for (uint32_t i=0;i<std::min({depth,maxProposals,limit-1});++i)
            draftProbabilities[i].reserve(s.topK);
    }
    std::vector<uint32_t> inputs;
    inputs.reserve(maxProposals+1);
    double emaAccept=.75;
    uint32_t suffixBackoff=0;
    out.tokens.reserve(limit);
    while (out.tokens.size()<limit) {
        @autoreleasepool {
            size_t start=out.tokens.size();
            if (!ensure(1)) break;
            const bool forced=!closing.empty();
            if (forced) pending=closing.front();
            append(pending);
            if (forced) closing=closing.subspan(1);
            else {
                bool done=out.tokens.size()==limit || stop(pending);
                if ((!start || done) && !publish()) break;
                if (done) break;
            }
            inputs.assign(1,pending);
            const bool canDraft=!forced && closing.empty();
            if (canDraft && suffixDepth) {
                const auto count=suffixBackoff ? std::min(3u,suffixDepth) : suffixDepth;
                draftSuffix(prompt,out.tokens,std::min<size_t>(count,limit-out.tokens.size()),inputs,stop,depth);
            }
            const bool suffix=inputs.size()>1;
            bool adapt=s.greedy && depth>=2;
#ifdef Q4IOS_TESTING
            if (test::forceDraft) adapt=false;
#endif
            uint32_t activeDepth=depth;
            if (adapt && emaAccept<.72) activeDepth=emaAccept<.48 ? 1 : 2;
            const auto proposals=std::min<size_t>({activeDepth,maxProposals,limit-out.tokens.size()});
            const bool mtp=canDraft && proposals && !suffix;
            const auto seedLength=target_.length();
            if (mtp) {
                if (!ensure(1+proposals)) break;
                arena_.rewind();
                check(draft_.length()+1==seedLength,"draft position drift");
                const uint32_t shortlistCount=uint32_t(shortlistIds.size());
                if (deviceShortlist.bytes!=4*shortlistCount)
                    deviceShortlist=gpu_.upload(shortlistIds.data(),4*shortlistCount);
                bool chain=proposals>1 && s.greedy && !penalized;
#ifdef Q4IOS_TESTING
                if (test::forceDraft) chain=false;
#endif
                std::array<View,maxProposals> devIds;
                View chainValid;
                if (chain) {
                    // The CPU gathers the seed. Device lookups set subsequent flags.
                    const uint32_t valid[maxProposals]={1};
                    chainValid=gpu_.upload(valid,proposals*sizeof(uint32_t));
                }
                auto features=last;
                for (unsigned j=0;j<proposals;++j) {
                    auto draft=chain && j
                        ? decoder_.mtpFromDeviceId(draft_,devIds[j-1],features,chainValid,j,deviceShortlist)
                        : decoder_.mtp(draft_,{&inputs.back(),1},features,{},{},deviceShortlist);
                    View winners;
                    if (!shortlistCount) winners=reduce(draft.logits);
                    else if (s.greedy) winners=gpu_.argmaxShortlist(draft.logits,deviceShortlist,shortlistCount);
                    else {
                        mappedSeen.clear();
                        if (penalized && !out.tokens.empty()) {
                            for (auto gid:out.tokens)
                                if (int32_t slot=shortlistSlot[gid];slot>=0) mappedSeen.push_back(uint32_t(slot));
                        }
                        winners=mappedSeen.empty() ? gpu_.topkLogits(draft.logits,shortlistCount,s.topK) :
                                                    gpu_.topkLogits(draft.logits,shortlistCount,s.topK,mappedSeen);
                    }
                    features=draft.streams;
                    // The seed used the verified previous feature. Only later
                    // draft rows depend on speculative features.
                    if (!j && proposals>1) draft_.bookmarkDraft(gpu_);
                    if (chain) {
                        devIds[j]=winners;
                        continue;
                    }
                    gpu_.submit();
                    auto& q=shortlistCount && !s.greedy
                        ? sampler.fromTopUnseenShortlist({winners.data<TopKPair>(),s.topK},shortlistIds,
                                                         {draft.logits.data(),shortlistCount},mappedSeen)
                        : probabilities(draft.logits,winners,0);
                    double u=s.matchSeed ? draws[out.tokens.size()] : uniform(draftRng);
                    auto id=draw(q,u);
#ifdef Q4IOS_TESTING
                    if (test::forceDraft) {
                        id=test::forceDraft(out.tokens.size(),id);
                        check(id<d_.vocab,"forced draft ID");
                        q={{id,1}};
                    }
#endif
                    inputs.push_back(id);
                    out.tokens.push_back(id); // tentative history for the next q
                    if (!s.greedy && !s.matchSeed) {
                        // Save only the normalized support for rejection.
                        // Reuse the larger seen-merge buffer on the next row.
                        if (gpuTopK) draftProbabilities[j]=q;
                        else draftProbabilities[j]=std::move(q);
                    }
                    if (stop(id)) break;
                }
                if (chain) {
                    gpu_.submit();
                    for (unsigned j=0;j<proposals;++j) {
                        if (!chainValid.data<uint32_t>()[j]) {
                            // Keep the preceding ID for verification. Its missing
                            // embedding invalidates this step and all successors.
                            decoder_.warmEmbedding(inputs.back());
                            break;
                        }
                        auto id=*devIds[j].data<uint32_t>();
                        check(id<d_.vocab,"nonfinite draft logits");
                        inputs.push_back(id);
                        if (stop(id)) break;
                    }
                } else out.tokens.resize(start+1);
            }

            if (suffix && !ensure(inputs.size())) break;
            arena_.rewind();
            const bool verify=inputs.size()>1;
            SpecBudget budget{s.matchSeed ? 0 : s.maxSpecColdRecords};
            auto y=decoder_.target(target_,inputs,{},verify,{},&budget);
            const auto verified=std::span(inputs).first(y.verifiedCount);
            auto winners=reduce(y.logits,verified.subspan(1));
            gpu_.submit();
            ++out.steps;
            out.verified+=verified.size();
            out.proposed+=verified.size()-1;
            if (suffix) out.ngramProposed+=verified.size()-1;
            out.specColdRecords+=budget.used;
            out.specColdSaved+=budget.saved;
            out.truncatedRounds+=verified.size()<inputs.size();
            out.truncatedRows+=inputs.size()-verified.size();
            if (suffix && verified.size()<inputs.size()) suffixBackoff=maxProposals+1;
            else if (suffixBackoff) --suffixBackoff;
            uint32_t kept=1;
            // At row j the generated history ends at inputs[j]. Neither a
            // rejected proposal nor an unverified suffix enters the penalty.
            for (size_t j=0;j<verified.size() && closing.empty() && out.tokens.size()<limit;++j) {
                const auto& p=probabilities(y.logits,winners,j);
                auto u=draws[out.tokens.size()];
                if (j+1==inputs.size()) {
                    pending=draw(p,u);
                    break;
                }
                auto id=inputs[j+1];
                Decision decision;
                if (s.greedy || s.matchSeed) {
                    auto choice=draw(p,u);
                    decision={choice==id,choice};
                } else decision=rejectWithScratch(p,draftProbabilities[j],id,uniform(acceptRng),u,residual);
                // A cold cut depends on the proposed ID. Redrawing from p only
                // on cuts would bias sampling. Use the same p/q decision, but
                // leave this token pending because its target row was not run.
                if (j+1==verified.size()) {
                    pending=decision.token;
                    break;
                }
                if (!decision.accept) {
                    pending=decision.token;
                    ++out.rejected;
                    break;
                }
                ++out.accepted;
                ++kept;
                append(id);
                if (stop(id)) break;
            }
            // The CPU fallback can retain a full vocabulary per proposal.
            // Release those buffers before cache growth or a depth reduction.
            if (!s.greedy && !gpuTopK) {
                sampler.p=Distribution{};
                draftProbabilities={};
                residual=Distribution{};
            }
            if (suffix) out.ngramAccepted+=kept-1;
            if (adapt && mtp && verified.size()>1)
                emaAccept+=.2*(double(kept-1)/(verified.size()-1)-emaAccept);

#ifdef Q4IOS_TESTING
            if (test::committedLogits)
                test::committedLogits(y.logits.data(),size_t(kept)*d_.vocab);
#endif
            auto selected=verify ? target_.crop(gpu_,kept) : y.streams;
            if (verify && (kept<inputs.size() || target_.activeWidth()==1)) gpu_.submit();
            // submit() has drained the target and released its hot tickets.
            // Rebase may enqueue new work, so never move this below rebase.
            if ((start || kept>1) && !publish()) break;
            const bool done=out.tokens.size()==limit || stop(out.tokens.back());
            const bool anotherRound=!done && (!closing.empty() || (out.tokens.size()+1<limit && !stop(pending)));
            if (maintainDraft) {
                // A stop or cache miss can shorten inputs after the GPU has
                // already run every step. Rewind to the exact seed KV.
                if (mtp && draft_.length()>seedLength) draft_.restoreDraft(gpu_);
                auto rest=std::span(inputs).first(kept).subspan(mtp ? 1 : 0);
                if (!rest.empty()) {
                    arena_.rewind(y.streams.offset+y.streams.bytes);
                    View prior;
                    if (mtp) prior=y.streams.sub(0,rest.size()*pitch);
                    else {
                        // Suffix and forced inputs have no seed KV.
                        prior=arena_.allocate(kept*pitch);
                        gpu_.copy(last,prior.sub(0,pitch));
                        if (kept>1) gpu_.copy(y.streams.sub(0,(kept-1)*pitch),prior.sub(pitch,(kept-1)*pitch));
                    }
                    decoder_.rebase(draft_,rest,prior);
                    out.rebased+=rest.size();
                }
                if (anotherRound || syncFinalState) gpu_.copy(selected,last);
                check(draft_.length()+1==target_.length(),"draft rebase failed");
                // Otherwise the next draft submission also fences the rebase.
                if (!anotherRound || !depth) gpu_.submit();
            }
            if (done) break;
        }
    }
    return out;
}
} // namespace q4ios
