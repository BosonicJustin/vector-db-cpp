// vdb-gentext — generate N text samples of varying length for large-scale
// testing of the vector database (including multi-vector / ColBERT retrieval).
//
// Each sample is a short, thematically-clustered passage whose length varies
// from a couple of words up to a small paragraph. Samples are clustered by
// topic so similarity search has real structure to find. Output is one sample
// per line (a sample may contain several sentences).
//
// Usage:
//   vdb-gentext [--count N] [--out FILE] [--seed S]

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Topic vocabulary: each theme is a set of nouns that co-occur, so generated
// passages cluster by topic (useful for testing retrieval).
const std::vector<std::vector<std::string>> kThemeNouns = {
    {"computer", "software", "network", "algorithm", "database", "server",
     "processor", "memory", "circuit", "protocol", "firmware", "kernel"},
    {"forest", "mountain", "river", "ocean", "climate", "species", "habitat",
     "wildlife", "canopy", "glacier", "wetland", "coral"},
    {"bread", "cheese", "recipe", "ingredient", "cuisine", "spice", "broth",
     "dough", "harvest", "orchard", "pantry", "simmer"},
    {"research", "experiment", "physics", "biology", "chemistry", "hypothesis",
     "laboratory", "quantum", "molecule", "isotope", "assay", "theory"},
    {"market", "economy", "investment", "revenue", "strategy", "finance",
     "profit", "startup", "equity", "trade", "dividend", "audit"},
    {"medicine", "exercise", "nutrition", "wellness", "patient", "therapy",
     "immune", "recovery", "dosage", "cardio", "metabolism", "clinic"},
    {"music", "painting", "sculpture", "gallery", "artist", "melody", "poetry",
     "theater", "canvas", "rhythm", "exhibition", "sonnet"},
    {"journey", "destination", "airport", "hotel", "passport", "voyage",
     "tourism", "beach", "expedition", "itinerary", "harbor", "trail"},
    {"soccer", "tennis", "basketball", "athlete", "competition", "marathon",
     "stadium", "coach", "victory", "sprint", "league", "endurance"},
    {"school", "university", "student", "teacher", "curriculum", "degree",
     "library", "lecture", "campus", "scholarship", "seminar", "thesis"},
};

// Shared vocabulary used to build sentences across all topics.
const std::vector<std::string> kAdjectives = {
    "quick", "steady", "modern", "ancient", "rapid", "careful", "global",
    "local", "digital", "organic", "complex", "simple", "distant", "vivid",
    "silent", "massive", "fragile", "renewable", "urban", "rural"};
const std::vector<std::string> kVerbs = {
    "supports", "measures", "builds", "analyzes", "tracks", "improves",
    "connects", "observes", "records", "balances", "explores", "designs",
    "monitors", "collects", "refines", "activates"};
const std::vector<std::string> kFuncs = {
    "of", "in", "and", "with", "under", "between", "during", "after", "within",
    "across", "among", "throughout"};

// Sentence templates. Tokens: {N}=noun, {A}=adjective, {V}=verb, {F}=func.
const std::vector<std::string> kTemplates = {
    "The {A} {N} {V} the {N}.",
    "{N} and {N} {V} {A} results.",
    "A {A} {N} {V} {F} the {N}.",
    "Study of the {A} {N} {F} {N}.",
    "{F} {N} {A} {N} {V} quickly.",
    "Modern {N} {V} {A} {N} {F} scale.",
    "{A} {N} {V} {F} every {N}.",
};

std::string fill(const std::string& tmpl, std::mt19937& rng,
                 const std::vector<std::string>& nouns,
                 const std::vector<std::string>& adj,
                 const std::vector<std::string>& verb,
                 const std::vector<std::string>& func) {
  std::uniform_int_distribution<std::size_t> dn(0, nouns.size() - 1);
  std::uniform_int_distribution<std::size_t> da(0, adj.size() - 1);
  std::uniform_int_distribution<std::size_t> dv(0, verb.size() - 1);
  std::uniform_int_distribution<std::size_t> df(0, func.size() - 1);
  std::string out;
  out.reserve(tmpl.size() + 16);
  for (std::size_t i = 0; i < tmpl.size();) {
    if (tmpl[i] == '{') {
      const std::size_t close = tmpl.find('}', i);
      char tag = (close != std::string::npos) ? tmpl[i + 1] : '?';
      switch (tag) {
        case 'N': out += nouns[dn(rng)]; break;
        case 'A': out += adj[da(rng)]; break;
        case 'V': out += verb[dv(rng)]; break;
        case 'F': out += func[df(rng)]; break;
        default: break;
      }
      i = (close != std::string::npos) ? close + 1 : i + 1;
    } else {
      out += tmpl[i++];
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t count = 100000;
  std::string out_path = "data/text_100k.txt";
  unsigned int seed = 7;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (arg == "--count") {
      count = static_cast<std::size_t>(std::strtoull(next(), nullptr, 10));
    } else if (arg == "--out") {
      out_path = next();
    } else if (arg == "--seed") {
      seed = static_cast<unsigned int>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: vdb-gentext [--count N] [--out FILE] [--seed S]\n";
      return 0;
    }
  }

  std::mt19937 rng(seed);
  std::uniform_int_distribution<std::size_t> theme_dist(0, kThemeNouns.size() - 1);
  std::uniform_int_distribution<std::size_t> tmpl_dist(0, kTemplates.size() - 1);

  // Length distribution: mostly short, some medium, a few long. We pick a
  // target sentence count (1-based), which yields naturally varying lengths.
  std::discrete_distribution<int> sentences_dist({
      /*1*/ 38, /*2*/ 24, /*3*/ 15, /*4*/ 10, /*5*/ 6, /*6*/ 4, /*7*/ 2, /*8*/ 1,
  });

  std::ofstream out(out_path);
  if (!out) {
    std::cerr << "error: cannot open output file: " << out_path << "\n";
    return 1;
  }

  for (std::size_t n = 0; n < count; ++n) {
    const auto& nouns = kThemeNouns[theme_dist(rng)];
    const int n_sent = sentences_dist(rng) + 1;  // 1-based: 1..8 sentences
    std::ostringstream passage;
    for (int s = 0; s < n_sent; ++s) {
      if (s > 0) passage << ' ';
      passage << fill(kTemplates[tmpl_dist(rng)], rng, nouns, kAdjectives,
                      kVerbs, kFuncs);
    }
    out << passage.str() << '\n';
  }
  out.close();

  std::cerr << "Wrote " << count << " varying-length samples to " << out_path
            << "\n";
  return 0;
}