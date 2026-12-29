// vdb-genphrases — generate N thematic text phrases for testing the vector DB.
//
// Phrases are built from a built-in themed vocabulary (so phrases cluster by
// topic, which makes them useful for exercising similarity search) combined
// with a few light templates. Output is one phrase per line.
//
// Usage:
//   vdb-genphrases [--count N] [--out FILE] [--seed S]

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

// A compact themed vocabulary. Words within a theme tend to co-occur, giving
// each generated phrase a topical cluster.
const std::vector<std::vector<std::string>> kThemes = {
    {"computer",   "software",   "hardware",    "network",     "algorithm",
     "database",   "server",     "processor",   "programming", "digital",
     "cloud",      "smartphone", "robot",       "automation",  "data"},
    {"forest",     "mountain",   "river",       "ocean",       "climate",
     "weather",    "animal",     "plant",       "ecosystem",   "species",
     "environment","landscape",  "wildlife",    "conservation","habitat"},
    {"bread",      "cheese",     "recipe",      "ingredient",  "cuisine",
     "flavor",     "cooking",    "kitchen",     "meal",        "restaurant",
     "vegetable",  "spice",      "dessert",     "organic",     "nutrition"},
    {"research",   "experiment", "physics",     "biology",     "chemistry",
     "hypothesis", "laboratory", "discovery",   "theory",      "analysis",
     "quantum",    "molecule",   "evolution",   "gravity",     "energy"},
    {"market",     "economy",    "investment",  "company",     "revenue",
     "strategy",   "management", "finance",     "profit",      "startup",
     "entrepreneur","trade",     "commerce",    "budget",      "stock"},
    {"medicine",   "exercise",   "nutrition",   "wellness",    "patient",
     "treatment",  "fitness",    "doctor",      "hospital",    "immune",
     "therapy",    "lifestyle",  "health",      "recovery",    "care"},
    {"music",      "painting",   "sculpture",   "gallery",     "creative",
     "artist",     "literature", "cinema",      "photography", "melody",
     "exhibition", "culture",    "design",      "theater",     "poetry"},
    {"journey",    "destination","airport",     "hotel",       "passport",
     "adventure",  "tourism",    "beach",       "voyage",      "travel",
     "landscape",  "culture",    "map",         "route",       "expedition"},
    {"soccer",     "tennis",     "basketball",  "athlete",     "competition",
     "training",   "championship","stadium",    "coach",       "marathon",
     "fitness",    "team",       "victory",     "league",      "skill"},
    {"school",     "university", "student",     "teacher",     "learning",
     "knowledge",  "curriculum", "degree",      "library",     "lecture",
     "education",  "study",      "exam",        "campus",      "scholarship"},
};

// Light templates; {1}/{2}/{3} are replaced with sampled theme words.
const std::vector<std::string> kTemplates = {
    "{1} {2}",
    "{1} {2} {3}",
    "the {1} of {2}",
    "{1} and {2}",
    "modern {1} {2}",
    "study of {1}",
    "{1}-driven {2} approach",
    "advanced {1} and {2}",
    "the role of {1} in {2}",
};

std::string substitute(const std::string& tmpl,
                       const std::vector<std::string>& words) {
  std::string out;
  out.reserve(tmpl.size() + 16);
  for (std::size_t i = 0; i < tmpl.size();) {
    if (tmpl[i] == '{') {
      const std::size_t close = tmpl.find('}', i);
      if (close != std::string::npos) {
        const std::string slot = tmpl.substr(i + 1, close - i - 1);
        const int idx = std::atoi(slot.c_str()) - 1;
        if (idx >= 0 && static_cast<std::size_t>(idx) < words.size()) {
          out += words[static_cast<std::size_t>(idx)];
        }
        i = close + 1;
        continue;
      }
    }
    out += tmpl[i++];
  }
  return out;
}

// Trim and collapse runs of whitespace into single spaces.
std::string normalize(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  bool prev_space = true;  // true initially to skip leading whitespace
  for (char c : s) {
    if (c == ' ' || c == '\t' || c == '\r') {
      if (!prev_space) {
        out += ' ';
        prev_space = true;
      }
    } else {
      out += c;
      prev_space = false;
    }
  }
  if (!out.empty() && out.back() == ' ') out.pop_back();  // trim trailing
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t count = 1000;
  std::string out_path = "data/phrases_1k.txt";
  unsigned int seed = 42;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (arg == "--count") {
      count = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--out") {
      out_path = next();
    } else if (arg == "--seed") {
      seed = static_cast<unsigned int>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: vdb-genphrases [--count N] [--out FILE] [--seed S]\n";
      return 0;
    }
  }

  if (count == 0) {
    std::cerr << "error: --count must be > 0\n";
    return 1;
  }

  std::mt19937 rng(seed);
  std::unordered_set<std::string> seen;
  seen.reserve(count * 2);
  std::vector<std::string> phrases;
  phrases.reserve(count);

  std::uniform_int_distribution<std::size_t> theme_dist(0, kThemes.size() - 1);
  std::uniform_int_distribution<std::size_t> tmpl_dist(0, kTemplates.size() - 1);

  // Guard against an unreasonable attempt count on tiny vocabularies.
  const std::size_t max_attempts = count * 200;
  std::size_t attempts = 0;
  while (phrases.size() < count && attempts < max_attempts) {
    ++attempts;
    const auto& theme = kThemes[theme_dist(rng)];
    const std::string& tmpl = kTemplates[tmpl_dist(rng)];

    std::uniform_int_distribution<std::size_t> word_dist(0, theme.size() - 1);
    // Always sample 3 words so every template slot ({1}..{3}) is filled.
    std::vector<std::string> words = {
        theme[word_dist(rng)], theme[word_dist(rng)], theme[word_dist(rng)]};

    std::string phrase = normalize(substitute(tmpl, words));
    if (seen.insert(phrase).second) {
      phrases.push_back(phrase);
    }
  }

  if (phrases.size() < count) {
    std::cerr << "warning: only generated " << phrases.size() << " unique phrases "
              << "(requested " << count << ")\n";
  }

  std::ofstream out(out_path);
  if (!out) {
    std::cerr << "error: cannot open output file: " << out_path << "\n";
    return 1;
  }
  for (const auto& p : phrases) out << p << "\n";
  out.close();

  std::cerr << "Wrote " << phrases.size() << " phrases to " << out_path << "\n";
  return 0;
}