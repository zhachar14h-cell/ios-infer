#include "q4ios/mtp_speculative.h"
#include "q4ios/tokenizer.h"
#include "posix_io.h"
#ifdef Q4IOS_TESTING
#include "io_faults.h"
#endif
#include <algorithm>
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
double uniform(std::mt19937_64& rng) { return double(rng()>>11)*0x1p-53; }

bool repeatingSuffix(std::span<const uint32_t> tokens) {
    for (size_t p=1;p<=128;++p) {
        size_t n=std::max<size_t>(96,3*p);
        if (tokens.size()<n) break;
        auto suffix=tokens.last(n);
        if (std::equal(suffix.begin()+p,suffix.end(),suffix.begin())) return true;
    }
    return false;
}

void draftSuffix(std::span<const uint32_t> prompt, std::span<const uint32_t> generated,
                 size_t count, std::vector<uint32_t>& inputs, const auto& stop) {
    // Search across the prompt/reply boundary without copying either span.
    const size_t n=prompt.size()+generated.size();
    if (n<3) return;
    auto at=[&](size_t i) { return i<prompt.size() ? prompt[i] : generated[i-prompt.size()]; };
    const auto a=at(n-3), b=at(n-2), c=at(n-1);
    size_t match=n;
    for (size_t next=n-1;next>=2;--next) {
        if (at(next-1)!=c || at(next-2)!=b) continue;
        if (next>=3 && at(next-3)==a) {
            match=next;
            break;
        }
        if (match==n) match=next; // latest pair, only if no triple matches
    }
    for (size_t i=match;i<n && i-match<count;++i) {
        inputs.push_back(at(i));
        if (stop(inputs.back())) break;
    }
}
} // namespace

Distribution distribution(std::span<const float> logits, const Sampling& s,
                          std::span<const uint32_t> generated) {
    check(!logits.empty() && logits.size()<=248320 && s.topP>0 && s.topP<=1 &&
          std::isfinite(s.presencePenalty) && (s.greedy || (s.temperature>0 && std::isfinite(s.temperature))),
          "invalid sampling parameters");
    std::vector<uint8_t> seen;
    if (s.presencePenalty && !generated.empty()) {
        seen.resize(logits.size());
        for (auto id:generated) {
            check(id<seen.size(),"history ID out of range");
            seen[id]=1;
        }
    }
    auto value=[&](uint32_t id) {
        return double(logits[id])-(!seen.empty() && seen[id] ? s.presencePenalty : 0.);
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
    auto count=s.topK ? std::min<size_t>(s.topK,p.size()) : p.size();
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
    double kept=0;
    size_t n=0;
    while (n<p.size() && p[n].mass>0 && (s.topP==1 || kept<s.topP*sum))
        kept+=p[n++].mass;
    p.resize(n);
    normalize(p,kept);
    std::sort(p.begin(),p.end(),[](auto a,auto b){ return a.id<b.id; });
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

Decision rejectSample(const Distribution& p, const Distribution& q, uint32_t y, double u, double v) {
    double qy=mass(q,y);
    check(qy>0 && u>=0 && u<1,"proposal outside draft support or invalid uniform");
    if (u<mass(p,y)/qy) return {true,y};
    Distribution residual;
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

MtpSpeculative::MtpSpeculative(Kernels& gpu, Arena& arena, Decoder& decoder, Cache& target,
                               Cache& draft, Dimensions d)
    : gpu_(gpu),arena_(arena),decoder_(decoder),target_(target),draft_(draft),d_(d) {}

DecodeResult MtpSpeculative::generate(View last, View initial, uint32_t limit,
                                      uint32_t depth, const Sampling& s, const Commit& commit,
                                      bool syncFinalState, std::span<const uint32_t> prompt, const Grow& grow) {
    size_t pitch=d_.wide()*4;
    bool reduced=s.greedy && initial.bytes==sizeof(uint32_t);
    check(depth<=16 && last.bytes==pitch && (reduced || initial.bytes==d_.vocab*4) && target_.length(),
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
    bool inThinking=false;
    for (auto id:prompt)
        if (id==Tokenizer::thinkStart || id==Tokenizer::thinkEnd) inThinking=id==Tokenizer::thinkStart;
    std::vector<uint32_t> thinkingTokens;
    constexpr uint32_t closeTokens[]={198,Tokenizer::thinkEnd,198};
    std::span<const uint32_t> closing;
    auto append=[&](uint32_t id) {
        out.tokens.push_back(id);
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
    check(s.topP>0 && s.topP<=1 && std::isfinite(s.presencePenalty),"invalid sampling parameters");
    uint32_t pending=reduced ? *initial.data<uint32_t>() :
        draw(distribution({initial.data(),d_.vocab},s,{}),draws[0]);
    check(pending<d_.vocab,"nonfinite prompt logits");

    auto reduce=[&](View logits,std::span<const uint32_t> suffix={}) {
        if (!s.greedy) return View{};
        return s.presencePenalty ? gpu_.argmax(logits,d_.vocab,out.tokens,suffix) :
                                   gpu_.argmax(logits,d_.vocab);
    };
    auto probabilities=[&](View logits,View winners,size_t row) -> Distribution {
        auto values=logits.data()+row*d_.vocab;
        if (!s.greedy) return distribution({values,d_.vocab},s,out.tokens);
        auto id=winners.data<uint32_t>()[row];
        check(id<=d_.vocab,"nonfinite target or draft logits");
        // Compare just the generated IDs against the best unseen token.
        // Retain FP64 subtraction and exact tie order for arbitrary penalties.
        if (s.presencePenalty) {
            double best=id==d_.vocab ? -INFINITY : values[id];
            for (auto seen:out.tokens) {
                double v=double(values[seen])-s.presencePenalty;
                if (v>best || (v==best && seen<id)) { best=v; id=seen; }
            }
        }
        check(id<d_.vocab,"empty greedy support");
        return {{id,1}};
    };
    const auto suffixDepth=s.greedy ? s.ngramDraftDepth : 0;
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
            std::vector<uint32_t> inputs{pending};
            std::vector<Distribution> mtpProposals;
            const bool canDraft=!forced && closing.empty();
            if (canDraft && suffixDepth)
                draftSuffix(prompt,out.tokens,std::min<size_t>(suffixDepth,limit-out.tokens.size()),inputs,stop);
            const bool suffix=inputs.size()>1;
            // One of the 16 verification rows belongs to the pending seed.
            const auto proposals=std::min<size_t>({depth,15,limit-out.tokens.size()});
            if (canDraft && proposals && !suffix) {
                if (!ensure(1+proposals)) break;
                arena_.rewind();
                check(draft_.length()+1==target_.length(),"draft position drift");
                draft_.bookmarkDraft(gpu_);
                auto features=last;
                // This temporary suffix supplies only q's tentative history.
                for (unsigned j=0;j<proposals;++j) {
                    auto draft=decoder_.mtp(draft_,{&inputs.back(),1},features);
                    auto winners=reduce(draft.logits);
                    gpu_.submit();
                    auto q=probabilities(draft.logits,winners,0);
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
                    out.tokens.push_back(id);
                    mtpProposals.push_back(std::move(q));
                    features=draft.streams;
                    if (stop(id)) break;
                }
                out.tokens.resize(start+1);
            }

            if (suffix && !ensure(inputs.size())) break;
            arena_.rewind();
            const bool verify=inputs.size()>1;
            auto y=decoder_.target(target_,inputs,{},verify);
            auto winners=reduce(y.logits,std::span(inputs).subspan(1));
            gpu_.submit();
            ++out.steps;
            out.verified+=inputs.size();
            out.proposed+=inputs.size()-1;
            if (suffix) out.ngramProposed+=inputs.size()-1;
            uint32_t kept=1;
            // At row j the generated history ends at inputs[j]. Neither a
            // rejected proposal nor an unverified suffix enters the penalty.
            for (size_t j=0;j<inputs.size() && closing.empty() && out.tokens.size()<limit;++j) {
                auto p=probabilities(y.logits,winners,j);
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
                } else decision=rejectSample(p,mtpProposals[j],id,uniform(acceptRng),u);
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
            if (suffix) out.ngramAccepted+=kept-1;

#ifdef Q4IOS_TESTING
            if (test::committedLogits)
                test::committedLogits(y.logits.data(),size_t(kept)*d_.vocab);
#endif
            auto selected=verify ? target_.crop(gpu_,kept) : y.streams;
            if (verify && (kept<inputs.size() || target_.activeWidth()==1)) gpu_.submit();
            const auto previous=depth;
            // submit() has drained the target and released its hot tickets.
            // Rebase may enqueue new work, so never move this below rebase.
            if ((start || kept>1) && !publish()) break;
            const bool done=out.tokens.size()==limit || stop(out.tokens.back());
            const bool anotherRound=!done && (!closing.empty() || (out.tokens.size()+1<limit && !stop(pending)));
            // A final pending correction/bonus is emitted without another
            // target call. Finish the *verified* prefix before that happens.
            // Use the width that made the bookmark even if pressure just
            // disabled proposals for the next round.
            if ((depth && anotherRound) || ((syncFinalState || forced) && previous)) {
                if (!mtpProposals.empty()) draft_.restoreDraft(gpu_);
                // Pair old X and verified X[0..kept-2] with the following
                // input IDs. Never feed a chained proposal's state forward.
                // The target streams occupy the front of the rewound arena.
                // Logits and replay inputs have retired before draft rebasing.
                arena_.rewind(y.streams.bytes);
                auto prior=arena_.allocate(kept*pitch);
                gpu_.copy(last,prior.sub(0,pitch));
                if (kept>1) gpu_.copy(y.streams.sub(0,(kept-1)*pitch),prior.sub(pitch,(kept-1)*pitch));
                decoder_.rebase(draft_,std::span(inputs).first(kept),prior);
                out.rebased+=kept;
                gpu_.copy(selected,last);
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
