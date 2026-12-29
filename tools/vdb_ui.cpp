// vdb-ui — a small full-screen terminal UI for exploring the vector database.
//
// Loads a phrase corpus, embeds it (GloVe by default, or TF-IDF) into an HNSW
// (or flat) index, and presents a live full-screen search/browse interface
// built on the pure renderer in vdb/ui_render.h.
//
// Usage:
//   vdb-ui [--corpus FILE] [--embedder glove|tfidf] [--model PATH]
//          [--hnsw | --no-hnsw] [--topk K] [--no-color]
//          [--smoke] [--query Q] [--rows R] [--cols C]
//
// Keys:  type = live search · Tab = browse all · Up/Down = select/scroll ·
//        Backspace = edit · Esc or Ctrl-C = quit.

#include <vdb/collection.h>
#include <vdb/tfidf_embedder.h>
#include <vdb/ui_render.h>
#include <vdb/word_embeddings.h>

#include <sys/ioctl.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------
struct Options {
  std::string corpus = "data/phrases_1k.txt";
  std::string embedder = "glove";  // glove | tfidf
  std::string model = "models/glove.6B.50d.txt";
  bool use_hnsw = true;
  std::size_t topk = 10;
  bool color = true;
  bool smoke = false;
  std::string query;  // for --smoke
  int rows = 0;       // 0 = auto
  int cols = 0;       // 0 = auto
};

// ---------------------------------------------------------------------------
// Terminal handling (raw mode, alternate screen, signal-safe restore)
// ---------------------------------------------------------------------------
termios g_saved_termios{};
bool g_raw_active = false;

void restore_terminal() {
  if (g_raw_active) {
    tcsetattr(STDIN_FILENO, TCSANOW, &g_saved_termios);
    g_raw_active = false;
  }
  static const char seq[] = "\033[?25h\033[?1049l";  // show cursor, leave alt screen
  ssize_t ignored = ::write(STDOUT_FILENO, seq, sizeof(seq) - 1);
  (void)ignored;
}

void on_sigint(int) {
  restore_terminal();
  _exit(130);
}

class Terminal {
 public:
  bool ok = false;
  Terminal() {
    if (::tcgetattr(STDIN_FILENO, &g_saved_termios) == 0) {
      termios raw = g_saved_termios;
      raw.c_lflag &= ~(ICANON | ECHO);  // keep ISIG so Ctrl-C raises SIGINT
      raw.c_cc[VMIN] = 0;
      raw.c_cc[VTIME] = 1;  // 100 ms read timeout (idle polling / ESC disambiguation)
      if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
        ok = true;
        g_raw_active = true;
        std::cout << "\033[?1049h"   // enter alternate screen
                  << "\033[?25l";    // hide cursor
        std::cout.flush();
      }
    }
  }
  ~Terminal() {
    if (ok) {
      g_raw_active = false;
      ::tcsetattr(STDIN_FILENO, TCSANOW, &g_saved_termios);
      std::cout << "\033[?25h"       // show cursor
                << "\033[?1049l";    // leave alternate screen
      std::cout.flush();
    }
  }
  Terminal(const Terminal&) = delete;
  Terminal& operator=(const Terminal&) = delete;
};

struct ScreenSize {
  int rows = 24;
  int cols = 80;
};
ScreenSize get_screen_size() {
  struct winsize ws {};
  if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0 && ws.ws_col > 0) {
    return {ws.ws_row, ws.ws_col};
  }
  return {};
}

enum class Key { None, Ch, Backspace, Enter, Up, Down, Tab, Esc };
struct KeyInput {
  Key type = Key::None;
  char ch = 0;
};
KeyInput read_key() {
  unsigned char b = 0;
  if (::read(STDIN_FILENO, &b, 1) <= 0) return {Key::None, 0};
  if (b == 27) {  // ESC or an escape sequence
    unsigned char b1 = 0, b2 = 0;
    if (::read(STDIN_FILENO, &b1, 1) <= 0 || b1 != '[') return {Key::Esc, 0};
    if (::read(STDIN_FILENO, &b2, 1) <= 0) return {Key::Esc, 0};
    switch (b2) {
      case 'A': return {Key::Up, 0};
      case 'B': return {Key::Down, 0};
      default: return {Key::Esc, 0};
    }
  }
  if (b == 3) return {Key::Esc, 0};          // Ctrl-C fallback
  if (b == 127 || b == 8) return {Key::Backspace, 0};
  if (b == 13 || b == 10) return {Key::Enter, 0};
  if (b == 9) return {Key::Tab, 0};
  if (b >= 32 && b < 127) return {Key::Ch, static_cast<char>(b)};
  return {Key::None, 0};
}

// ---------------------------------------------------------------------------
// Database + embedder
// ---------------------------------------------------------------------------
struct Db {
  std::unique_ptr<vdb::WordEmbeddings> glove;
  std::unique_ptr<vdb::TfIdfEmbedder> tfidf;
  std::unique_ptr<vdb::Collection> collection;
  std::vector<std::string> phrases;
  std::function<std::vector<float>(const std::string&)> embed_query;
  std::size_t dim = 0;
  std::string stats;
};

std::string trim(const std::string& s) {
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const std::size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::vector<std::string> read_phrases(const std::string& path) {
  std::vector<std::string> phrases;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open corpus: " + path);
  std::string line;
  while (std::getline(in, line)) {
    const std::string t = trim(line);
    if (!t.empty()) phrases.push_back(t);
  }
  return phrases;
}

bool build_db(const Options& opt, Db& db, std::string& err) {
  try {
    db.phrases = read_phrases(opt.corpus);
  } catch (const std::exception& e) {
    err = e.what();
    return false;
  }
  if (db.phrases.empty()) {
    err = "corpus is empty: " + opt.corpus;
    return false;
  }

  std::vector<std::vector<float>> vectors;
  vectors.reserve(db.phrases.size());
  try {
    if (opt.embedder == "glove") {
      db.glove = std::make_unique<vdb::WordEmbeddings>(
          vdb::WordEmbeddings::load_from_file(opt.model));
      db.dim = db.glove->dimension();
      vdb::WordEmbeddings* gp = db.glove.get();
      for (const auto& p : db.phrases) vectors.push_back(gp->embed_sentence(p));
      db.embed_query = [gp](const std::string& q) { return gp->embed_sentence(q); };
    } else {
      vdb::TfIdfOptions topts;  // dim 1024 default
      db.tfidf = std::make_unique<vdb::TfIdfEmbedder>(topts);
      vdb::TfIdfEmbedder* tp = db.tfidf.get();
      for (const auto& p : db.phrases) tp->add_document(p);
      vectors = tp->embed_all();
      db.dim = tp->dimension();
      db.embed_query = [tp](const std::string& q) { return tp->embed_query(q); };
    }
  } catch (const std::exception& e) {
    err = e.what();
    return false;
  }

  vdb::CollectionConfig cfg;
  cfg.dim = db.dim;
  cfg.metric = vdb::Metric::kCosine;
  cfg.index_type = opt.use_hnsw ? vdb::IndexType::kHnsw : vdb::IndexType::kFlat;
  auto cr = vdb::Collection::create(cfg);
  if (!cr.has_value()) {
    err = cr.error_message();
    return false;
  }
  db.collection = std::move(cr).value();
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    auto r = db.collection->insert(static_cast<vdb::vector_id_t>(i), vectors[i].data());
    if (!r.has_value()) {
      err = "insert failed: " + r.error_message();
      return false;
    }
  }

  db.stats = std::to_string(db.phrases.size()) + " phrases  ·  " + opt.embedder + " " +
             std::to_string(db.dim) + "d  ·  " + (opt.use_hnsw ? "hnsw" : "flat");
  return true;
}

void run_search(const Db& db, vdb::ui::UiState& state, std::size_t topk) {
  state.results.clear();
  state.selected = 0;
  if (!db.embed_query || state.query.empty()) return;
  const auto qv = db.embed_query(state.query);
  const auto hits = db.collection->search(qv.data(), topk);
  for (const auto& h : hits) {
    vdb::ui::SearchEntry e;
    e.text = (h.id < db.phrases.size()) ? db.phrases[h.id] : std::string("?");
    e.similarity = 1.0f - h.distance;  // kCosine: distance = 1 - similarity
    state.results.push_back(e);
  }
}

// ---------------------------------------------------------------------------
// Smoke mode: render one real frame to stdout (no raw mode / alt screen).
// ---------------------------------------------------------------------------
void run_smoke(Db& db, const Options& opt) {
  vdb::ui::UiState state;
  state.title = "vdb-ui";
  state.stats = db.stats;
  state.items = db.phrases;
  state.query = opt.query.empty() ? "ocean ecosystem wildlife" : opt.query;
  state.hint = "smoke render (interactive mode needs a real terminal)";
  state.color = opt.color;
  const auto sz = get_screen_size();
  state.rows = opt.rows > 0 ? opt.rows : sz.rows;
  state.cols = opt.cols > 0 ? opt.cols : sz.cols;
  run_search(db, state, opt.topk);

  std::string frame = vdb::ui::render_frame(state);
  // Rendered frames use \r\n for terminal cursor control; emit \n when piped.
  std::string clean;
  clean.reserve(frame.size());
  for (char c : frame) {
    if (c != '\r') clean += c;
  }
  std::cout << clean;
}

// ---------------------------------------------------------------------------
// Interactive loop
// ---------------------------------------------------------------------------
void run_interactive(Db& db, const Options& opt) {
  Terminal term;
  if (!term.ok) {
    std::cerr << "vdb-ui: failed to enable raw terminal mode.\n";
    return;
  }

  ScreenSize size = get_screen_size();
  vdb::ui::UiState state;
  state.title = "vdb-ui";
  state.stats = db.stats;
  state.items = db.phrases;
  state.color = opt.color;
  state.rows = size.rows;
  state.cols = size.cols;
  state.hint = "type=search   Tab=browse   Up/Down=select   Esc=quit";

  const auto draw = [&]() {
    state.rows = size.rows;
    state.cols = size.cols;
    std::cout << "\033[H" << vdb::ui::render_frame(state) << std::flush;
  };
  draw();

  while (true) {
    const KeyInput key = read_key();
    bool changed = false;

    switch (key.type) {
      case Key::Ch: {
        state.browse = false;  // typing always returns to search
        state.query += key.ch;
        run_search(db, state, opt.topk);
        changed = true;
        break;
      }
      case Key::Backspace: {
        if (!state.browse && !state.query.empty()) {
          state.query.pop_back();
          run_search(db, state, opt.topk);
          changed = true;
        }
        break;
      }
      case Key::Enter:
        break;  // search is live; nothing to confirm
      case Key::Up:
      case Key::Down: {
        const bool down = (key.type == Key::Down);
        int content_h = std::max(1, state.rows - 4);
        if (state.browse) {
          if (down) {
            if (state.selected + 1 < state.items.size()) ++state.selected;
          } else if (state.selected > 0) {
            --state.selected;
          }
          if (state.selected < state.scroll) {
            state.scroll = state.selected;
          } else if (state.selected >= state.scroll + static_cast<std::size_t>(content_h)) {
            state.scroll = state.selected - static_cast<std::size_t>(content_h) + 1;
          }
        } else if (!state.results.empty()) {
          if (down) {
            if (state.selected + 1 < state.results.size()) ++state.selected;
          } else if (state.selected > 0) {
            --state.selected;
          }
        }
        changed = true;
        break;
      }
      case Key::Tab: {
        state.browse = !state.browse;
        if (state.browse) {
          state.selected = 0;
          state.scroll = 0;
        }
        changed = true;
        break;
      }
      case Key::Esc:
        return;  // quit
      case Key::None: {
        // Idle: pick up terminal resizes.
        const ScreenSize now = get_screen_size();
        if (now.rows != size.rows || now.cols != size.cols) {
          size = now;
          changed = true;
        }
        break;
      }
    }
    if (changed) draw();
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (arg == "--corpus") {
      opt.corpus = next();
    } else if (arg == "--embedder") {
      opt.embedder = next();
    } else if (arg == "--model") {
      opt.model = next();
    } else if (arg == "--hnsw") {
      opt.use_hnsw = true;
    } else if (arg == "--no-hnsw") {
      opt.use_hnsw = false;
    } else if (arg == "--topk") {
      opt.topk = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (arg == "--no-color") {
      opt.color = false;
    } else if (arg == "--smoke") {
      opt.smoke = true;
    } else if (arg == "--query") {
      opt.query = next();
    } else if (arg == "--rows") {
      opt.rows = std::atoi(next());
    } else if (arg == "--cols") {
      opt.cols = std::atoi(next());
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "See the header comment in tools/vdb_ui.cpp for usage.\n";
      return 0;
    } else {
      std::cerr << "Ignoring unknown argument: " << arg << "\n";
    }
  }

  std::signal(SIGINT, on_sigint);

  Db db;
  std::string err;
  if (!build_db(opt, db, err)) {
    std::cerr << "vdb-ui: " << err << "\n";
    return 1;
  }

  if (opt.smoke) {
    run_smoke(db, opt);
    return 0;
  }

  if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) {
    std::cerr << "vdb-ui: interactive mode requires a terminal.\n"
              << "        Use --smoke to render a single frame to stdout.\n";
    return 1;
  }

  run_interactive(db, opt);
  return 0;
}
