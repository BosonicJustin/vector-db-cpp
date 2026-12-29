// vdb-cli — an interactive vector-database REPL.
//
// Type words with /embed, watch the table update live, then /search for the
// closest matches. Words are embedded with a custom TF-IDF character-n-gram
// model (see vdb::TfIdfEmbedder) and stored in the exact FlatIndex.
//
// Usage:
//   vdb-cli [--dim N] [--topk K] [--ngram-min N] [--ngram-max N] [--no-color]

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "vdb/collection.h"
#include "vdb/tfidf_embedder.h"

namespace {

// ---------------------------------------------------------------------------
// Small terminal helpers
// ---------------------------------------------------------------------------

bool g_color = true;

std::string green(const std::string& s) {
  return g_color ? "\033[32m" + s + "\033[0m" : s;
}
std::string cyan(const std::string& s) {
  return g_color ? "\033[36m" + s + "\033[0m" : s;
}
std::string bold(const std::string& s) {
  return g_color ? "\033[1m" + s + "\033[0m" : s;
}
std::string dim(const std::string& s) {
  return g_color ? "\033[2m" + s + "\033[0m" : s;
}
std::string red(const std::string& s) {
  return g_color ? "\033[31m" + s + "\033[0m" : s;
}

// Display width in terminal cells. Counts UTF-8 code points (good enough for
// the ASCII content and box-drawing borders used here).
std::size_t display_width(const std::string& s) {
  std::size_t w = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80) ++w;  // skip continuation bytes
  }
  return w;
}

std::string pad_right(const std::string& s, std::size_t width) {
  if (display_width(s) >= width) return s;
  return s + std::string(width - display_width(s), ' ');
}

std::string repeat(char c, std::size_t n) {
  return std::string(n, c);
}

// ---------------------------------------------------------------------------
// Table rendering (Unicode box drawing)
// ---------------------------------------------------------------------------

struct Table {
  std::vector<std::string> headers;
  std::vector<std::vector<std::string>> rows;
  std::size_t highlight_row = std::string::npos;  // row index to color green
};

std::string render_table(const Table& table) {
  const std::size_t ncols = table.headers.size();
  std::vector<std::size_t> width(ncols, 0);
  for (std::size_t j = 0; j < ncols; ++j) {
    width[j] = display_width(table.headers[j]);
  }
  for (const auto& row : table.rows) {
    for (std::size_t j = 0; j < ncols && j < row.size(); ++j) {
      width[j] = std::max(width[j], display_width(row[j]));
    }
  }

  auto box = [&](const std::string& left, const std::string& mid,
                 const std::string& right) {
    std::string line = left;
    for (std::size_t j = 0; j < ncols; ++j) {
      if (j > 0) line += mid;
      line += repeat('-', width[j] + 2);
    }
    return line + right;
  };

  auto data_row = [&](const std::vector<std::string>& row, bool highlight) {
    std::string line = "|";
    for (std::size_t j = 0; j < ncols; ++j) {
      const std::string cell = (j < row.size()) ? row[j] : std::string();
      std::string padded = " " + pad_right(cell, width[j]) + " ";
      if (highlight && g_color) {
        padded = "\033[32m" + padded + "\033[0m";
      }
      line += padded + "|";
    }
    return line;
  };

  std::string out;
  out += box("+", "+", "+") + "\n";
  {
    std::string line = "|";
    for (std::size_t j = 0; j < ncols; ++j) {
      std::string cell = " " + pad_right(table.headers[j], width[j]) + " ";
      line += (g_color ? "\033[1m" + cell + "\033[0m" : cell) + "|";
    }
    out += line + "\n";
  }

  out += box("+", "+", "+") + "\n";

  for (std::size_t i = 0; i < table.rows.size(); ++i) {
    out += data_row(table.rows[i], i == table.highlight_row) + "\n";
  }

  out += box("+", "+", "+");
  return out;
}

// ---------------------------------------------------------------------------
// Similarity bar for search results
// ---------------------------------------------------------------------------

std::string similarity_bar(double similarity, std::size_t width = 20) {
  if (similarity < 0.0) similarity = 0.0;
  if (similarity > 1.0) similarity = 1.0;
  const std::size_t filled =
      static_cast<std::size_t>(std::llround(similarity * static_cast<double>(width)));
  return std::string(filled, '#') + std::string(width - filled, '.');
}

// ---------------------------------------------------------------------------
// The CLI application
// ---------------------------------------------------------------------------

class Cli {
 public:
  Cli(vdb::TfIdfOptions embedder_opts, std::size_t top_k)
      : embedder_opts_(embedder_opts), top_k_(top_k) {
    embedder_ = std::make_unique<vdb::TfIdfEmbedder>(embedder_opts_);
    rebuild_index();
  }

  void run() {
    print_banner();
    std::string line;
    while (true) {
      std::cout << cyan("vdb> ") << std::flush;
      if (!std::getline(std::cin, line)) {
        std::cout << "\n";
        break;  // EOF (Ctrl-D)
      }
      if (!process_line(line)) {
        break;  // quit requested
      }
    }
    std::cout << " Bye.\n";
  }

 private:
  // Returns false when the user asked to quit.
  bool process_line(const std::string& raw_line) {
    const std::string line = trim(raw_line);
    if (line.empty()) return true;

    // Bare word (no leading '/') is shorthand for /embed.
    const std::string input = (line[0] == '/') ? line : ("/embed " + line);

    // Split into command + argument.
    std::string command = input;
    std::string argument;
    const std::size_t ws = input.find_first_of(" \t");
    if (ws != std::string::npos) {
      command = input.substr(0, ws);
      argument = trim(input.substr(ws + 1));
    } else {
      command = input;
    }
    // Lowercase the command for case-insensitive matching.
    std::transform(command.begin(), command.end(), command.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    if (command == "/embed" || command == "/add" || command == "/e") {
      return do_embed(argument);
    }
    if (command == "/search" || command == "/find" || command == "/s") {
      do_search(argument);
      return true;
    }
    if (command == "/list" || command == "/ls" || command == "/l") {
      print_table(std::string());
      return true;
    }
    if (command == "/count") {
      std::cout << embedder_->size() << " word(s) in the database.\n";
      return true;
    }
    if (command == "/clear") {
      clear_database();
      std::cout << "Database cleared.\n";
      return true;
    }
    if (command == "/help" || command == "/h" || command == "/?") {
      print_help();
      return true;
    }
    if (command == "/quit" || command == "/exit" || command == "/q") {
      return false;
    }
    std::cout << red("Unknown command: ") << command
              << ". Type /help for help.\n";
    return true;
  }

  bool do_embed(const std::string& argument) {
    if (argument.empty()) {
      std::cout << "Usage: /embed <word>   (e.g. /embed \"hello\")\n";
      return true;
    }
    const std::string word = strip_quotes(argument);
    const std::string key = vdb::TfIdfEmbedder::clean(word);

    if (key.empty()) {
      std::cout << red("Nothing to embed: '") << word
                << "' contains no letters or digits.\n";
      return true;
    }
    auto existing = key_to_id_.find(key);
    if (existing != key_to_id_.end()) {
      std::cout << cyan("'") << word << cyan("' is already in the database (id ")
                << existing->second << ").\n";
      return true;
    }

    const vdb::vector_id_t id = static_cast<vdb::vector_id_t>(display_.size());
    display_.push_back(word);
    key_to_id_[key] = id;
    embedder_->add_document(key);

    rebuild_index();
    print_table(std::to_string(id));  // highlight the new row
    return true;
  }

  void do_search(const std::string& argument) {
    if (argument.empty()) {
      std::cout << "Usage: /search <query>   (e.g. /search \"hello\")\n";
      return;
    }
    if (embedder_->empty()) {
      std::cout << "The database is empty. Embed some words first with /embed.\n";
      return;
    }
    const std::string query = strip_quotes(argument);
    if (vdb::TfIdfEmbedder::clean(query).empty()) {
      std::cout << red("Nothing to search for: '") << query
                << "' contains no letters or digits.\n";
      return;
    }

    const std::vector<float> qvec = embedder_->embed_query(query);
    auto hits = index_->search(qvec.data(), top_k_);

    std::cout << "\n" << bold("Top matches for \"") << query << "\":\n";
    if (hits.empty()) {
      std::cout << dim("  (no results)\n");
      return;
    }

    Table table;
    table.headers = {"#", "ID", "WORD", "SIMILARITY"};
    table.highlight_row = 0;  // best match
    for (std::size_t i = 0; i < hits.size(); ++i) {
      const auto& hit = hits[i];
      // kCosine reports distance = 1 - similarity.
      const double similarity = 1.0 - static_cast<double>(hit.distance);
      char score_buf[32];
      std::snprintf(score_buf, sizeof(score_buf), "%.3f", similarity);
      std::string word =
          (hit.id < display_.size()) ? display_[hit.id] : std::string("?");
      table.rows.push_back({
          std::to_string(i + 1),
          std::to_string(hit.id),
          word,
          std::string(score_buf) + " " + similarity_bar(similarity),
      });
    }
    std::cout << render_table(table) << "\n";
  }

  void print_table(const std::string& highlight_id) {
    if (embedder_->empty()) {
      std::cout << dim("The database is empty. Embed words with /embed \"word\".\n");
      return;
    }
    Table table;
    table.headers = {"ID", "WORD", "TOP N-GRAMS"};
    std::size_t highlight = std::string::npos;
    for (std::size_t i = 0; i < display_.size(); ++i) {
      auto terms = embedder_->top_terms(i, 3);
      std::string term_str;
      for (std::size_t t = 0; t < terms.size(); ++t) {
        if (t > 0) term_str += ", ";
        term_str += terms[t];
      }
      table.rows.push_back({std::to_string(i), display_[i], term_str});
      if (!highlight_id.empty() && std::to_string(i) == highlight_id) {
        highlight = i;
      }
    }
    std::cout << "\n" << bold("Database") << " (" << embedder_->size()
              << " words, dim=" << embedder_->dimension() << "):\n";
    std::cout << render_table(table) << "\n";
  }

  void clear_database() {
    display_.clear();
    key_to_id_.clear();
    embedder_ = std::make_unique<vdb::TfIdfEmbedder>(embedder_opts_);
    rebuild_index();
  }

  // Recomputes every TF-IDF vector (IDF depends on the whole corpus) and
  // rebuilds the exact index from scratch.
  void rebuild_index() {
    vdb::CollectionConfig cfg;
    cfg.dim = embedder_->dimension();
    cfg.metric = vdb::Metric::kCosine;
    cfg.index_type = vdb::IndexType::kFlat;
    auto collection = vdb::Collection::create(cfg);
    if (!collection.has_value()) {
      std::cerr << red("Failed to create index: ") << collection.error_message()
                << "\n";
      std::exit(1);
    }
    index_ = std::move(collection).value();

    const auto vectors = embedder_->embed_all();
    for (std::size_t i = 0; i < vectors.size(); ++i) {
      auto res = index_->insert(static_cast<vdb::vector_id_t>(i), vectors[i].data());
      if (!res.has_value()) {
        std::cerr << red("Insert failed: ") << res.error_message() << "\n";
      }
    }
  }

  void print_banner() {
    std::cout << bold("\n vdb-cli") << dim(" — interactive vector database (TF-IDF)\n");
    std::cout << dim(" Type /help for commands. A bare word is treated as /embed.\n\n");
    print_help();
  }

  void print_help() {
    std::cout << "  " << cyan("/embed <word>") << "    add a word to the database\n"
              << "  " << cyan("/search <query>") << "  find the closest words\n"
              << "  " << cyan("/list") << "            show all words\n"
              << "  " << cyan("/count") << "           number of stored words\n"
              << "  " << cyan("/clear") << "           remove all words\n"
              << "  " << cyan("/help") << "            show this help\n"
              << "  " << cyan("/quit") << "            exit (also Ctrl-D)\n";
  }

  static std::string trim(const std::string& s) {
    const std::size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return "";
    const std::size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
  }

  static std::string strip_quotes(const std::string& s) {
    if (s.size() >= 2) {
      const char first = s.front();
      const char last = s.back();
      if ((first == '"' && last == '"') || (first == '\'' && last == '\'')) {
        return s.substr(1, s.size() - 2);
      }
    }
    return s;
  }

  vdb::TfIdfOptions embedder_opts_;
  std::unique_ptr<vdb::TfIdfEmbedder> embedder_;
  std::unique_ptr<vdb::Collection> index_;
  std::vector<std::string> display_;  // words as typed, indexed by id
  std::unordered_map<std::string, vdb::vector_id_t> key_to_id_;
  std::size_t top_k_;
};

}  // namespace

int main(int argc, char** argv) {
  vdb::TfIdfOptions opts;  // dim=1024, n-grams 2..3
  std::size_t top_k = 5;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_int = [&]() -> long {
      if (i + 1 < argc) return std::strtol(argv[++i], nullptr, 10);
      std::cerr << "Missing value for " << arg << "\n";
      return -1;
    };
    if (arg == "--dim") {
      const long v = next_int();
      if (v > 0) opts.dim = static_cast<std::size_t>(v);
    } else if (arg == "--topk") {
      const long v = next_int();
      if (v > 0) top_k = static_cast<std::size_t>(v);
    } else if (arg == "--ngram-min") {
      const long v = next_int();
      if (v > 0) opts.min_ngram = static_cast<std::size_t>(v);
    } else if (arg == "--ngram-max") {
      const long v = next_int();
      if (v > 0) opts.max_ngram = static_cast<std::size_t>(v);
    } else if (arg == "--no-color") {
      g_color = false;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: vdb-cli [--dim N] [--topk K] [--ngram-min N] "
                   "[--ngram-max N] [--no-color]\n";
      return 0;
    } else {
      std::cerr << "Ignoring unknown argument: " << arg << "\n";
    }
  }

  if (!g_color || !isatty(fileno(stdout))) {
    g_color = false;  // disable colors when piped or not a terminal
  }

  Cli cli(opts, top_k);
  cli.run();
  return 0;
}