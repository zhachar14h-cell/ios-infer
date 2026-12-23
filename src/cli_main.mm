#import <Foundation/Foundation.h>
#include "q4ios/model.h"
#include "q4ios/tokenizer.h"
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace q4ios;
namespace fs=std::filesystem;
namespace {
constexpr auto usage=R"(q4ios-cli --model DIR [--prompt TEXT | --benchmark | --calibrate-hot FILE]
  --max-tokens N  --mtp 0..16  --greedy  --seed N  --match-seed
  --ngram-draft 0..15 (greedy only, default 3)
  --context N (1..131072, default 8192)
  --effort off|low|high|xhigh (default high)
  --thinking-reserve N (default 96, or 0 with effort off)
  --break-thinking-loops | --no-break-thinking-loops (default on unless effort off)
  --preset qwen4-card|greedy (default greedy, explicit sampling flags take precedence)
  --system TEXT  --image PATH (repeat for multiple images before the user text)
  --temp T  --top-p P  --top-k K  --presence-penalty P
  --iphone18pro-profile  --ram-cap-mb MB  --io-split 1..8  --prefetch 0|1
  --cold  --segmented 0|1  --json-telemetry PATH  --raw  --tokenizer FILE
  --hot-ranking FILE  --hot-out FILE (default hot_experts.tsv)
Prompts use the single-user Qwen4 chat template unless --raw is supplied.
Without a prompt, --benchmark uses 128 deterministic IDs. --cold disables
pinning and enables F_NOCACHE on expert and PLE reads. Calibration takes one prompt per line.
)";
template<class T=uint32_t> T integer(std::string_view text) {
    T x=0;
    auto r=std::from_chars(text.data(),text.data()+text.size(),x);
    if (r.ec!=std::errc{} || r.ptr!=text.data()+text.size()) throw std::invalid_argument("expected unsigned integer");
    return x;
}
double real(const std::string& text) {
    size_t n=0;
    double x=std::stod(text,&n);
    if (n!=text.size() || !std::isfinite(x)) throw std::invalid_argument("expected finite number");
    return x;
}
bool toggle(const std::string& text) {
    if (text!="0" && text!="1") throw std::invalid_argument("expected 0 or 1");
    return text=="1";
}
void save(const fs::path& path, const std::string& data) {
    std::ofstream out(path);
    out<<data;
    out.close();
    if (!out) throw std::runtime_error("cannot write "+path.string());
}
int run(int argc,char** argv) {
    fs::path root, tokenizer, telemetry, calibration, hotOut="hot_experts.tsv";
    std::vector<fs::path> images;
    std::optional<std::string> prompt;
    std::string effort="high", systemPrompt;
    ModelOptions options;
    Sampling sampling;
    sampling.ngramDraftDepth=3;
    std::optional<uint32_t> reserve;
    std::optional<bool> breakLoops;
    std::optional<double> temperature,topP,penalty;
    bool card=false;
    uint32_t limit=32, depth=0;
    bool bench=false, raw=false;
    for (int i=1;i<argc;++i) {
        std::string flag=argv[i];
        auto arg=[&]() -> std::string {
            if (++i>=argc) throw std::invalid_argument("missing value for "+flag);
            return argv[i];
        };
        if (flag=="--help" || flag=="-h") { std::cout<<usage; return 0; }
        if (flag=="--model") root=arg();
        else if (flag=="--tokenizer") tokenizer=arg();
        else if (flag=="--prompt") prompt=arg();
        else if (flag=="--system") systemPrompt=arg();
        else if (flag=="--image") images.emplace_back(arg());
        else if (flag=="--effort") effort=arg();
        else if (flag=="--thinking-reserve") reserve=integer(arg());
        else if (flag=="--break-thinking-loops") breakLoops=true;
        else if (flag=="--no-break-thinking-loops") breakLoops=false;
        else if (flag=="--preset") {
            auto preset=arg();
            if (preset!="qwen4-card" && preset!="greedy") throw std::invalid_argument("invalid sampling preset");
            card=preset=="qwen4-card";
        }
        else if (flag=="--raw") raw=true;
        else if (flag=="--max-tokens") limit=integer(arg());
        else if (flag=="--context") options.capacity=integer(arg());
        else if (flag=="--mtp") depth=integer(arg());
        else if (flag=="--ngram-draft") sampling.ngramDraftDepth=integer(arg());
        else if (flag=="--iphone18pro-profile") options.iphone18Pro=true;
        else if (flag=="--ram-cap-mb") options.ramCapBytes=1'000'000ull*integer(arg());
        else if (flag=="--io-split") options.ioSplit=integer(arg());
        else if (flag=="--prefetch") options.prefetch=toggle(arg());
        else if (flag=="--segmented") options.segmented=toggle(arg());
        else if (flag=="--benchmark") bench=true;
        else if (flag=="--cold") { options.noCache=true; options.hotLimit=0; }
        else if (flag=="--calibrate-hot") calibration=arg();
        else if (flag=="--hot-out") hotOut=arg();
        else if (flag=="--hot-ranking") options.ranking=readHotRanking(arg());
        else if (flag=="--json-telemetry") telemetry=arg();
        else if (flag=="--greedy") temperature=0;
        else if (flag=="--temp") temperature=real(arg());
        else if (flag=="--top-p") topP=real(arg());
        else if (flag=="--top-k") sampling.topK=integer(arg());
        else if (flag=="--presence-penalty") penalty=real(arg());
        else if (flag=="--seed") sampling.seed=integer<uint64_t>(arg());
        else if (flag=="--match-seed") sampling.matchSeed=true;
        else throw std::invalid_argument("unknown option "+flag);
    }
    Tokenizer::validateEffort(effort);
    bool thinking=effort!="off";
    sampling.thinkingAnswerReserve=reserve.value_or(thinking ? 96 : 0);
    sampling.breakThinkingLoops=breakLoops.value_or(thinking);
    sampling.temperature=temperature.value_or(card ? (thinking ? 1.0 : .7) : 0);
    sampling.greedy=sampling.temperature==0;
    sampling.topP=topP.value_or(card && !thinking ? .80 : .95);
    sampling.presencePenalty=penalty.value_or(card && !thinking ? 1.5 : 0);
    if (!images.empty() && (raw || bench || !calibration.empty()))
        throw std::invalid_argument("--image cannot be combined with --raw, --benchmark or --calibrate-hot");
    if (root.empty() || (!prompt && !bench && calibration.empty())) throw std::invalid_argument(usage);
    if (depth>16 || sampling.ngramDraftDepth>15 || sampling.temperature<0 || sampling.topP<=0 || sampling.topP>1)
        throw std::invalid_argument("invalid MTP depth or sampling controls");
    if (!calibration.empty() && (prompt || bench || !telemetry.empty()))
        throw std::invalid_argument("calibration requires a separate run");
    if (tokenizer.empty()) {
        tokenizer=root/"tokenizer.json";
    }
    std::optional<Tokenizer> tok;
    if (prompt || !calibration.empty()) tok.emplace(tokenizer);
    auto encode=[&](const auto& s){ return raw ? tok->encode(s) : tok->chat(s,systemPrompt,effort); };
    options.maxDepth=depth;
    if (!calibration.empty()) {
        std::ifstream input(calibration);
        if (!input) throw std::runtime_error("cannot open "+calibration.string());
        std::vector<std::vector<uint32_t>> prompts;
        std::string line;
        while (std::getline(input,line)) {
            if (line.ends_with('\r')) line.pop_back();
            if (!line.empty()) prompts.push_back(encode(line));
        }
        Qwen4Model model(root,options);
        auto ranks=model.calibrate(prompts);
        std::ostringstream output;
        output<<"layer\texpert\tcount\n";
        for (auto r:ranks) output<<r.layer<<'\t'<<r.expert<<'\t'<<r.count<<'\n';
        save(hotOut,output.str());
        std::cout<<ranks.size()<<" ranks from "<<prompts.size()<<" prompts saved to "<<hotOut<<'\n';
        return 0;
    }
    Qwen4Model model(root,options);
    std::vector<uint32_t> ids;
    std::vector<VisualAttachment> attachments;
    if (!images.empty()) {
        std::vector<ImageGrid> grids;
        for (const auto& path:images) {
            auto image=model.encodeImageFile(path);
            grids.push_back({image.t,image.h,image.w});
            // Identify the actual encoded content without reopening the input file.
            uint64_t hash=14695981039346656037ull;
            for (auto b:std::as_bytes(std::span(image.embeddings)))
                hash=(hash^std::to_integer<uint8_t>(b))*1099511628211ull;
            attachments.push_back({0,image.t,image.h,image.w,hash,std::move(image.embeddings)});
        }
        ids=tok->chatTurns({},*prompt,effort,true,systemPrompt,grids);
        auto offsets=Tokenizer::findVisualRuns(ids,grids);
        for (size_t i=0;i<attachments.size();++i) attachments[i].tokenOffset=offsets.at(i);
    } else if (prompt) ids=encode(*prompt);
    else for (unsigned i=0;i<128;++i) ids.push_back((11+1347*i)%Tokenizer::eos);
    auto result=model.generate(ids,attachments,limit,depth,sampling);
    auto json=result.telemetry.json();
    if (prompt) std::cout<<tok->decode(result.tokens,true)<<'\n';
    if (bench) std::cout<<json<<'\n';
    if (!telemetry.empty()) save(telemetry,json+"\n");
    return 0;
}
} // namespace
int main(int argc,char** argv) {
    @autoreleasepool {
        try { return run(argc,argv); }
        catch (const std::exception& e) { std::cerr<<"q4ios-cli: "<<e.what()<<'\n'; return 1; }
    }
}
