// vdb-gui — an elegant, modern graphical UI for the vector database.
//
// Built with Dear ImGui (immediate-mode GUI) + GLFW + OpenGL3.
//
// Two modes:
//   1. Single-vector (default): loads a phrase corpus, embeds it (GloVe by
//      default), indexes it (HNSW by default), and presents a search bar with
//      live ranked results, a browsable database, and add/delete.
//   2. ColBERT multi-vector (--colbert): loads a pre-built multi-vector index
//      (from vdb-build-index) and searches it with late-interaction MaxSim.
//      Selecting a result shows the token-level alignment — for every query
//      token, which document token matched best — the multi-vector
//      representation made visible.
//
// Launch:
//   ./build/gui/vdb-gui --corpus data/phrases_1k.txt [--model PATH]
//                       [--embedder glove|tfidf] [--no-hnsw] [--topk K]
//   ./build/gui/vdb-gui --colbert --index data/colbert.idx
//                       --corpus data/text_100k.txt [--topk K]

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>

#include <vdb/colbert.h>
#include <vdb/collection.h>
#include <vdb/distance.h>
#include <vdb/multi_vector_index.h>
#include <vdb/tfidf_embedder.h>
#include <vdb/word_embeddings.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------

struct Theme {
  ImVec4 accent;       // primary accent (buttons, highlights, logo)
  ImU32 bar_lo;        // gradient bar start
  ImU32 bar_hi;        // gradient bar end
};

// Single-vector mode: deep teal. ColBERT mode: electric indigo — the
// multi-vector UI gets its own identity.
Theme theme_for(bool colbert) {
  if (colbert)
    return {ImVec4(0.56f, 0.57f, 1.00f, 1.00f), IM_COL32(99, 96, 232, 255),
            IM_COL32(150, 175, 255, 255)};
  return {ImVec4(0.31f, 0.78f, 0.78f, 1.00f), IM_COL32(38, 132, 142, 255),
          IM_COL32(94, 222, 214, 255)};
}

// Shared palette: deep slate, soft borders.
const ImVec4 kBg(0.051f, 0.059f, 0.075f, 1.00f);
const ImVec4 kPanel(0.078f, 0.090f, 0.112f, 1.00f);
const ImVec4 kFrame(0.114f, 0.129f, 0.160f, 1.00f);
const ImVec4 kFrameHov(0.145f, 0.164f, 0.200f, 1.00f);
const ImVec4 kFrameAct(0.172f, 0.196f, 0.239f, 1.00f);
const ImVec4 kText(0.925f, 0.937f, 0.957f, 1.00f);
const ImVec4 kTextDim(0.545f, 0.575f, 0.625f, 1.00f);

ImU32 col_u32(const ImVec4& c) {
  return IM_COL32(int(c.x * 255), int(c.y * 255), int(c.z * 255), int(c.w * 255));
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

std::string trim(const std::string& s) {
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const std::size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::string fmt_count(std::size_t n) {
  std::string s = std::to_string(n);
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3)
    s.insert(s.begin() + i, ',');
  return s;
}

std::string ellipsis(const std::string& s, std::size_t max_chars) {
  if (s.size() <= max_chars) return s;
  return s.substr(0, max_chars - 1) + "\xe2\x80\xa6";  // …
}

// Rounded track + gradient fill bar (modern score visualization).
void gradient_bar(ImDrawList* dl, ImVec2 a, ImVec2 b, float frac, ImU32 c0,
                  ImU32 c1) {
  const float r = (b.y - a.y) * 0.5f;
  dl->AddRectFilled(a, b, IM_COL32(255, 255, 255, 14), r);
  frac = std::clamp(frac, 0.0f, 1.0f);
  if (frac <= 0.0f) return;
  const float x = a.x + (b.x - a.x) * frac;
  dl->AddRectFilledMultiColor(ImVec2(a.x + 1.0f, a.y + 1.0f), ImVec2(x, b.y - 1.0f),
                              c0, c1, c1, c0);
}

// A rounded "pill" stat chip drawn at the current cursor position.
void pill(const char* text, float y_off = 3.0f) {
  const ImVec2 ts = ImGui::CalcTextSize(text);
  const float h = ts.y + 9.0f;
  const float w = ts.x + 22.0f;
  const ImVec2 p = ImGui::GetCursorScreenPos();
  ImDrawList* dl = ImGui::GetWindowDrawList();
  dl->AddRectFilled(ImVec2(p.x, p.y + y_off), ImVec2(p.x + w, p.y + y_off + h),
                    IM_COL32(255, 255, 255, 15), h * 0.5f);
  dl->AddRect(ImVec2(p.x + 0.5f, p.y + y_off + 0.5f),
              ImVec2(p.x + w - 0.5f, p.y + y_off + h - 0.5f),
              IM_COL32(255, 255, 255, 24), h * 0.5f, 0, 1.0f);
  ImGui::SetCursorScreenPos(ImVec2(p.x + 11.0f, p.y + y_off + 4.5f));
  ImGui::TextDisabled("%s", text);
  ImGui::SetCursorScreenPos(ImVec2(p.x + w + 8.0f, p.y));
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct Options {
  std::string corpus = "data/phrases_1k.txt";
  std::string model = "models/glove.6B.50d.txt";
  std::string embedder = "glove";  // glove | tfidf
  bool use_hnsw = true;
  std::size_t topk = 8;
  // ColBERT multi-vector mode.
  bool colbert = false;
  std::string index_path = "data/colbert.idx";
  std::string vocab = "models/colbertv2/vocab.txt";
};

Options parse_args(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--corpus") {
      opt.corpus = next();
    } else if (a == "--model") {
      opt.model = next();
    } else if (a == "--embedder") {
      opt.embedder = next();
    } else if (a == "--hnsw") {
      opt.use_hnsw = true;
    } else if (a == "--no-hnsw") {
      opt.use_hnsw = false;
    } else if (a == "--topk") {
      opt.topk = static_cast<std::size_t>(std::strtoul(next(), nullptr, 10));
    } else if (a == "--colbert") {
      opt.colbert = true;
    } else if (a == "--index") {
      opt.index_path = next();
    } else if (a == "--vocab") {
      opt.vocab = next();
    } else if (a == "--help" || a == "-h") {
      std::printf("Usage: vdb-gui [--corpus FILE] [--model PATH] [--embedder glove|tfidf]\n"
                  "                [--hnsw | --no-hnsw] [--topk K]\n"
                  "       vdb-gui --colbert --index PATH --corpus FILE [--model P] [--vocab P]\n"
                  "                [--topk K]\n");
      std::exit(0);
    }
  }
  // In ColBERT mode the default model is the ColBERT safetensors file
  // (unless the user pointed --model somewhere else).
  if (opt.colbert && opt.model == "models/glove.6B.50d.txt")
    opt.model = "models/colbertv2/model.safetensors";
  return opt;
}

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

struct App {
  std::unique_ptr<vdb::WordEmbeddings> glove;
  std::unique_ptr<vdb::TfIdfEmbedder> tfidf;
  std::unique_ptr<vdb::Collection> collection;
  std::vector<std::string> items;  // id -> phrase
  std::vector<char> alive;         // id -> still present?
  std::size_t dim = 0;
  std::size_t topk = 8;
  std::string embedder_name = "glove";
  bool use_hnsw = true;

  // ColBERT multi-vector mode (mutually exclusive with the above).
  bool colbert_mode = false;
  std::unique_ptr<vdb::ColBert> colbert;
  std::unique_ptr<vdb::MultiVectorIndex> mvindex;

  // Embed a single piece of text (used for both queries and newly added items).
  std::vector<float> embed_one(const std::string& text) const {
    if (glove) return glove->embed_sentence(text);
    return tfidf->embed_query(text);
  }

  std::size_t alive_count() const {
    std::size_t n = 0;
    for (char a : alive) {
      if (a) ++n;
    }
    return n;
  }
};

// Reads a .txt corpus (one document per line, empty lines skipped).
bool read_corpus_lines(const std::string& path, std::vector<std::string>& out,
                       std::string& err) {
  std::ifstream in(path);
  if (!in) {
    err = "cannot open corpus file: " + path;
    return false;
  }
  std::string line;
  while (std::getline(in, line)) {
    const std::string t = trim(line);
    if (!t.empty()) out.push_back(t);
  }
  if (out.empty()) {
    err = "corpus is empty: " + path;
    return false;
  }
  return true;
}

bool load_corpus(App& app, const Options& opt, std::string& err) {
  std::vector<std::string> phrases;
  if (!read_corpus_lines(opt.corpus, phrases, err)) return false;

  std::vector<std::vector<float>> vectors;
  vectors.reserve(phrases.size());
  if (opt.embedder == "glove") {
    try {
      app.glove = std::make_unique<vdb::WordEmbeddings>(
          vdb::WordEmbeddings::load_from_file(opt.model));
    } catch (const std::exception& e) {
      err = e.what();
      return false;
    }
    app.dim = app.glove->dimension();
    app.embedder_name = "glove";
    vdb::WordEmbeddings* g = app.glove.get();
    for (const auto& p : phrases) vectors.push_back(g->embed_sentence(p));
  } else {
    vdb::TfIdfOptions to;  // dim 1024
    app.tfidf = std::make_unique<vdb::TfIdfEmbedder>(to);
    vdb::TfIdfEmbedder* t = app.tfidf.get();
    for (const auto& p : phrases) t->add_document(p);
    vectors = t->embed_all();
    app.dim = t->dimension();
    app.embedder_name = "tfidf";
  }

  vdb::CollectionConfig cfg;
  cfg.dim = app.dim;
  cfg.metric = vdb::Metric::kCosine;
  cfg.index_type = opt.use_hnsw ? vdb::IndexType::kHnsw : vdb::IndexType::kFlat;
  auto cr = vdb::Collection::create(cfg);
  if (!cr.has_value()) {
    err = cr.error_message();
    return false;
  }
  app.collection = std::move(cr).value();
  app.use_hnsw = opt.use_hnsw;

  for (std::size_t i = 0; i < vectors.size(); ++i) {
    auto r = app.collection->insert(static_cast<vdb::vector_id_t>(i), vectors[i].data());
    if (!r.has_value()) {
      err = r.error_message();
      return false;
    }
    app.items.push_back(phrases[i]);
    app.alive.push_back(1);
  }
  return true;
}

// ColBERT mode: load a pre-built multi-vector index + the encoder, and the
// corpus (id -> text, for display). Nothing is re-encoded or re-indexed.
bool load_colbert(App& app, const Options& opt, std::string& err) {
  if (!read_corpus_lines(opt.corpus, app.items, err)) return false;

  try {
    auto loaded = vdb::MultiVectorIndex::load(opt.index_path);
    app.mvindex = std::make_unique<vdb::MultiVectorIndex>(loaded.dimension());
    *app.mvindex = std::move(loaded);
  } catch (const std::exception& e) {
    err = std::string("index load failed: ") + e.what();
    return false;
  }
  try {
    app.colbert = std::make_unique<vdb::ColBert>(opt.model, opt.vocab);
  } catch (const std::exception& e) {
    err = std::string("model load failed: ") + e.what();
    return false;
  }
  if (app.mvindex->num_docs() != app.items.size()) {
    std::fprintf(stderr,
                 "vdb-gui: warning: index has %zu docs but corpus has %zu lines "
                 "(ids may not map to the right text)\n",
                 app.mvindex->num_docs(), app.items.size());
  }
  app.alive.assign(app.items.size(), 1);
  app.colbert_mode = true;
  return true;
}

void add_item(App& app, const std::string& text) {
  const auto v = app.embed_one(text);
  const auto id = static_cast<vdb::vector_id_t>(app.items.size());
  if (!app.collection->insert(id, v.data()).has_value()) return;  // insert failed
  app.items.push_back(text);
  app.alive.push_back(1);
}

void remove_item(App& app, std::size_t id) {
  if (app.collection->remove(static_cast<vdb::vector_id_t>(id)).has_value() &&
      id < app.alive.size()) {
    app.alive[id] = 0;
  }
}

// ---------------------------------------------------------------------------
// Transient UI state
// ---------------------------------------------------------------------------

// One row of the MaxSim alignment view: for query token `qtoken`, the
// best-matching document token and their dot-product similarity.
struct AlignRow {
  std::string qtoken;
  std::string dtoken;
  float sim = 0.0f;
};

struct Ui {
  char query[256] = {0};
  char add_buf[256] = {0};
  std::vector<vdb::SearchHit> results;
  std::string last_query;
  int selected = -1;  // selected database item id, or -1

  // --- ColBERT mode ---
  std::vector<vdb::MvHit> mv_results;
  std::vector<float> mv_bar_anim;  // animated bar fractions (per result)
  std::string mv_query;            // query the current results belong to
  int mv_selected = -1;            // selected result row, or -1
  bool mv_searching = false;       // a search is in flight
  std::shared_future<std::vector<vdb::MvHit>> mv_future;
  std::chrono::steady_clock::time_point mv_start;
  std::string mv_status;  // e.g. "12 results · search 240 ms"
  std::vector<AlignRow> mv_align;
  std::string mv_doc_text;  // full text of the selected doc
};

// Launch an async ColBERT search (encode query + MaxSim) off the UI thread.
void start_colbert_search(App& app, Ui& ui, const std::string& q) {
  ui.mv_query = q;
  ui.mv_selected = -1;
  ui.mv_align.clear();
  ui.mv_doc_text.clear();
  ui.mv_results.clear();
  ui.mv_bar_anim.clear();
  ui.mv_searching = true;
  ui.mv_status.clear();
  ui.mv_start = std::chrono::steady_clock::now();
  const std::size_t topk = app.topk;
  ui.mv_future =
      std::async(std::launch::async, [&app, q, topk]() {
        const auto qv = app.colbert->encode(q);
        return app.mvindex->search(qv, topk);
      })
          .share();
}

// Collect finished searches (called every frame; never blocks).
void poll_colbert_search(Ui& ui) {
  if (!ui.mv_searching || !ui.mv_future.valid()) return;
  if (ui.mv_future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    return;
  ui.mv_results = ui.mv_future.get();
  ui.mv_future = std::shared_future<std::vector<vdb::MvHit>>();
  ui.mv_searching = false;
  ui.mv_bar_anim.assign(ui.mv_results.size(), 0.0f);
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                ui.mv_start)
          .count();
  char buf[96];
  std::snprintf(buf, sizeof(buf), "%s results · search %.0f ms",
                fmt_count(ui.mv_results.size()).c_str(), ms);
  ui.mv_status = buf;
}

// Compute the token-level MaxSim alignment for result row `row`:
// for each query token, the best-matching document token + similarity.
// (Re-encodes the selected doc once per selection — ~25 ms, on click.)
void compute_alignment(App& app, Ui& ui, int row) {
  ui.mv_align.clear();
  ui.mv_doc_text.clear();
  if (row < 0 || row >= static_cast<int>(ui.mv_results.size())) return;
  const vdb::MvHit& hit = ui.mv_results[static_cast<std::size_t>(row)];
  if (hit.doc < app.items.size()) ui.mv_doc_text = app.items[hit.doc];

  // Query side: tokenize + encode, keeping content-token positions.
  const vdb::Tokenized qt = app.colbert->tokenizer().encode(ui.mv_query);
  std::vector<int> qkept;
  const auto qv = app.colbert->encode_tokens(qt, &qkept);

  // Document side: stored token vectors.
  const float* dv = nullptr;
  std::size_t dc = 0;
  app.mvindex->get_document(hit.doc, &dv, &dc);

  // Document token strings: same tokenizer + same content-token rule as
  // encode_tokens (skip [CLS]/[SEP]/[PAD]). Re-running encode_tokens on the
  // doc mirrors the engine's kept-position logic exactly.
  std::vector<std::string> dtok_strings;
  if (hit.doc < app.items.size() && dc > 0) {
    const vdb::Tokenized dt = app.colbert->tokenizer().encode(app.items[hit.doc]);
    std::vector<int> dkept;
    app.colbert->encode_tokens(dt, &dkept);  // vectors discarded; positions kept
    dtok_strings.reserve(dkept.size());
    for (int p : dkept) dtok_strings.push_back(dt.tokens[static_cast<std::size_t>(p)]);
  }

  const std::size_t dim = app.mvindex->dimension();
  for (std::size_t i = 0; i < qv.size(); ++i) {
    float best = -std::numeric_limits<float>::infinity();
    std::size_t bj = 0;
    for (std::size_t j = 0; j < dc; ++j) {
      const float d = vdb::distance::dot(qv[i].data(), dv + j * dim, dim);
      if (d > best) {
        best = d;
        bj = j;
      }
    }
    ui.mv_align.push_back(AlignRow{
        (i < qkept.size() && qkept[i] >= 0 &&
                 static_cast<std::size_t>(qkept[i]) < qt.tokens.size())
            ? qt.tokens[static_cast<std::size_t>(qkept[i])]
            : std::string("?"),
        bj < dtok_strings.size() ? dtok_strings[bj] : std::string("·"),
        best});
  }
}

// ---------------------------------------------------------------------------
// Styling
// ---------------------------------------------------------------------------

void load_font(ImGuiIO& io) {
  ImFontConfig fc;
  fc.OversampleH = 2;
  fc.PixelSnapH = true;
  ImFont* font = nullptr;
#if defined(__APPLE__)
  // Avenir Next (macOS) first — a modern geometric sans; graceful fallbacks.
  const char* candidates[] = {
      "/System/Library/Fonts/Avenir Next.ttc",
      "/System/Library/Fonts/Avenir.ttc",
      "/System/Library/Fonts/HelveticaNeue.ttc",
      "/System/Library/Fonts/Supplemental/Arial.ttf",
      "/System/Library/Fonts/Helvetica.ttc",
      "/Library/Fonts/Arial.ttf",
  };
  for (const char* p : candidates) {
    font = io.Fonts->AddFontFromFileTTF(p, 18.0f, &fc);
    if (font) break;
  }
#endif
  if (!font) font = io.Fonts->AddFontDefault();
}

void setup_style(const Theme& th) {
  ImGui::StyleColorsDark();
  ImGuiStyle& s = ImGui::GetStyle();
  s.WindowRounding = 12.0f;
  s.ChildRounding = 10.0f;
  s.FrameRounding = 8.0f;
  s.PopupRounding = 8.0f;
  s.GrabRounding = 8.0f;
  s.TabRounding = 8.0f;
  s.WindowPadding = ImVec2(20, 16);
  s.FramePadding = ImVec2(13, 8);
  s.ItemSpacing = ImVec2(10, 9);
  s.ItemInnerSpacing = ImVec2(8, 6);
  s.ScrollbarSize = 12.0f;
  s.ScrollbarRounding = 8.0f;
  s.GrabMinSize = 10.0f;
  s.IndentSpacing = 22.0f;

  auto& c = s.Colors;
  const ImU32 acc = col_u32(th.accent);
  c[ImGuiCol_Button] = ImVec4(th.accent.x, th.accent.y, th.accent.z, 0.90f);
  c[ImGuiCol_ButtonHovered] =
      ImVec4(std::min(1.0f, th.accent.x * 1.15f), std::min(1.0f, th.accent.y * 1.15f),
             std::min(1.0f, th.accent.z * 1.15f), 1.00f);
  c[ImGuiCol_ButtonActive] =
      ImVec4(th.accent.x * 0.8f, th.accent.y * 0.8f, th.accent.z * 0.8f, 1.00f);
  c[ImGuiCol_Header] = ImVec4(th.accent.x, th.accent.y, th.accent.z, 0.22f);
  c[ImGuiCol_HeaderHovered] = ImVec4(th.accent.x, th.accent.y, th.accent.z, 0.32f);
  c[ImGuiCol_HeaderActive] = ImVec4(th.accent.x, th.accent.y, th.accent.z, 0.45f);
  c[ImGuiCol_CheckMark] = th.accent;
  c[ImGuiCol_SliderGrab] = th.accent;
  c[ImGuiCol_SliderGrabActive] =
      ImVec4(std::min(1.0f, th.accent.x * 1.15f), std::min(1.0f, th.accent.y * 1.15f),
             std::min(1.0f, th.accent.z * 1.15f), 1.00f);
  c[ImGuiCol_PlotHistogram] = th.accent;
  c[ImGuiCol_Border] = ImVec4(1, 1, 1, 0.06f);
  c[ImGuiCol_FrameBg] = kFrame;
  c[ImGuiCol_FrameBgHovered] = kFrameHov;
  c[ImGuiCol_FrameBgActive] = kFrameAct;
  c[ImGuiCol_WindowBg] = kBg;
  c[ImGuiCol_ChildBg] = kPanel;
  c[ImGuiCol_PopupBg] = ImVec4(0.10f, 0.11f, 0.14f, 0.98f);
  c[ImGuiCol_TitleBg] = kBg;
  c[ImGuiCol_TitleBgActive] = kBg;
  c[ImGuiCol_Separator] = ImVec4(1, 1, 1, 0.08f);
  c[ImGuiCol_Text] = kText;
  c[ImGuiCol_TextDisabled] = kTextDim;
  c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
  c[ImGuiCol_ScrollbarGrab] = ImVec4(1, 1, 1, 0.16f);
  c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(1, 1, 1, 0.26f);
  c[ImGuiCol_ScrollbarGrabActive] = ImVec4(1, 1, 1, 0.34f);
  (void)acc;
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

void build_header(App& app, Ui& ui, const Theme& th) {
  const ImVec2 tp = ImGui::GetCursorScreenPos();
  constexpr float kRowH = 38.0f;  // reserved height of the header row
  ImDrawList* dl = ImGui::GetWindowDrawList();
  // Logo: accent dot with a soft ring.
  dl->AddCircleFilled(ImVec2(tp.x + 8.0f, tp.y + 12.0f), 6.5f, col_u32(th.accent));
  dl->AddCircle(ImVec2(tp.x + 8.0f, tp.y + 12.0f), 10.0f,
                IM_COL32(int(th.accent.x * 255), int(th.accent.y * 255),
                         int(th.accent.z * 255), 70),
                32, 1.5f);
  ImGui::SetCursorScreenPos(ImVec2(tp.x + 24.0f, tp.y + 1.0f));
  ImGui::PushStyleColor(ImGuiCol_Text, th.accent);
  ImGui::Text("vdb");
  ImGui::PopStyleColor();
  ImGui::SameLine(0, 10);
  ImGui::TextDisabled("%s", app.colbert_mode ? "ColBERT multi-vector search"
                                             : "vector database");

  // Stat pills, right-aligned on the same row.
  std::vector<std::string> pills;
  char buf[160];
  if (app.colbert_mode) {
    snprintf(buf, sizeof(buf), "%s docs", fmt_count(app.mvindex->num_docs()).c_str());
    pills.push_back(buf);
    pills.push_back("MaxSim · late interaction");
    snprintf(buf, sizeof(buf), "%s token vectors",
             fmt_count(app.mvindex->num_token_vectors()).c_str());
    pills.push_back(buf);
    snprintf(buf, sizeof(buf), "dim %zu", app.mvindex->dimension());
    pills.push_back(buf);
  } else {
    snprintf(buf, sizeof(buf), "%s items", fmt_count(app.alive_count()).c_str());
    pills.push_back(buf);
    snprintf(buf, sizeof(buf), "%s · %zu-d", app.embedder_name.c_str(), app.dim);
    pills.push_back(buf);
    pills.push_back(app.use_hnsw ? "hnsw" : "flat");
  }
  float total = 0;
  for (const auto& p : pills) total += ImGui::CalcTextSize(p.c_str()).x + 30;
  total -= 8;
  ImGui::SameLine();
  const float max_x = ImGui::GetWindowContentRegionMax().x;
  float target_x = max_x - total - 6.0f;  // small breathing margin at the edge
  const float min_x = ImGui::GetCursorPosX() + 16.0f;
  if (target_x < min_x) target_x = min_x;
  // Draw the pills at a fixed y inside the reserved row, then move the cursor
  // below the row — otherwise the panels that follow start on top of the
  // header and cover the pills.
  ImGui::SetCursorScreenPos(ImVec2(target_x, tp.y + 3.0f));
  for (const auto& p : pills) pill(p.c_str(), 0.0f);
  ImGui::SetCursorScreenPos(
      ImVec2(ImGui::GetCursorStartPos().x, tp.y + kRowH));
}

// ---------------------------------------------------------------------------
// Single-vector panels
// ---------------------------------------------------------------------------

void build_search_panel(App& app, Ui& ui, const Theme& th) {
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(13, 10));
  ImGui::SetNextItemWidth(-1);
  ImGui::InputTextWithHint("##search", "Search the database…", ui.query,
                           sizeof(ui.query), ImGuiInputTextFlags_EnterReturnsTrue);
  ImGui::PopStyleVar();
  ImGui::Spacing();

  // Live search whenever the query text changes.
  const std::string q = ui.query;
  if (q != ui.last_query) {
    ui.last_query = q;
    ui.results.clear();
    if (!q.empty() && app.collection && app.collection->size() > 0) {
      const auto qv = app.embed_one(q);
      ui.results = app.collection->search(qv.data(), app.topk);
    }
  }

  if (ui.results.empty()) {
    ImGui::Spacing();
    ImGui::TextDisabled(q.empty() ? "Type to search the database." : "No results.");
    return;
  }

  const float h = ImGui::GetContentRegionAvail().y;
  if (ImGui::BeginTable("##results", 3,
                        ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                            ImGuiTableFlags_SizingStretchProp,
                        ImVec2(0, h))) {
    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 34.0f);
    ImGui::TableSetupColumn("Phrase", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Similarity", ImGuiTableColumnFlags_WidthFixed, 170.0f);
    ImGui::TableHeadersRow();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < static_cast<int>(ui.results.size()); ++i) {
      const auto& hit = ui.results[static_cast<std::size_t>(i)];
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      ImGui::TextDisabled("%d", i + 1);
      ImGui::TableSetColumnIndex(1);
      const std::string phrase =
          (hit.id < app.items.size()) ? app.items[hit.id] : std::string("?");
      ImGui::TextUnformatted(ellipsis(phrase, 110).c_str());
      ImGui::TableSetColumnIndex(2);
      const float sim = 1.0f - hit.distance;  // kCosine: distance = 1 - sim
      const ImVec2 p = ImGui::GetCursorScreenPos();
      const float bar_w = ImGui::GetContentRegionAvail().x - 58.0f;
      gradient_bar(dl, p, ImVec2(p.x + bar_w, p.y + 18.0f), sim, th.bar_lo, th.bar_hi);
      ImGui::SetCursorScreenPos(ImVec2(p.x + bar_w + 10.0f, p.y + 1.0f));
      char lab[16];
      std::snprintf(lab, sizeof(lab), "%.3f", sim);
      ImGui::TextDisabled("%s", lab);
      ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + 24.0f));
    }
    ImGui::EndTable();
  }
}

void build_db_panel(App& app, Ui& ui) {
  ImGui::Text("Database");
  ImGui::SameLine();
  {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s items", fmt_count(app.alive_count()).c_str());
    pill(buf);
  }

  // Add row
  ImGui::PushItemWidth(-88);
  const bool enter = ImGui::InputTextWithHint(
      "##add", "Add a new item…", ui.add_buf, sizeof(ui.add_buf),
      ImGuiInputTextFlags_EnterReturnsTrue);
  ImGui::PopItemWidth();
  ImGui::SameLine();
  const bool clicked = ImGui::Button("Add", ImVec2(76, 38));
  if (clicked || enter) {
    const std::string t = trim(ui.add_buf);
    if (!t.empty()) {
      add_item(app, t);
      ui.add_buf[0] = '\0';
    }
  }
  ImGui::Separator();

  const bool has_selection =
      (ui.selected >= 0 && ui.selected < static_cast<int>(app.items.size()));
  float list_h = ImGui::GetContentRegionAvail().y;
  if (has_selection) list_h -= 42;

  ImGui::BeginChild("##items", ImVec2(0, list_h), false);
  for (int i = 0; i < static_cast<int>(app.items.size()); ++i) {
    if (!app.alive[static_cast<std::size_t>(i)]) continue;
    ImGui::PushID(i);
    const std::string label =
        std::to_string(i + 1) + ". " + app.items[static_cast<std::size_t>(i)];
    const bool sel = (ui.selected == i);
    if (ImGui::Selectable(label.c_str(), sel, ImGuiSelectableFlags_SpanAllColumns)) {
      ui.selected = sel ? -1 : i;  // click toggles selection
    }
    ImGui::PopID();
  }
  ImGui::EndChild();

  if (has_selection) {
    ImGui::Separator();
    ImGui::TextDisabled("Selected #%d", ui.selected + 1);
    ImGui::SameLine();
    if (ImGui::Button("Delete")) {
      remove_item(app, static_cast<std::size_t>(ui.selected));
      ui.selected = -1;
    }
  }
}

// ---------------------------------------------------------------------------
// ColBERT panels
// ---------------------------------------------------------------------------

void build_colbert_search_panel(App& app, Ui& ui, const Theme& th) {
  char hint[96];
  snprintf(hint, sizeof(hint), "Search %s documents — press Enter…",
           fmt_count(app.mvindex->num_docs()).c_str());

  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(14, 11));
  ImGui::PushItemWidth(-92);
  const bool entered = ImGui::InputTextWithHint("##q", hint, ui.query,
                                                sizeof(ui.query),
                                                ImGuiInputTextFlags_EnterReturnsTrue);
  ImGui::PopItemWidth();
  ImGui::PopStyleVar();
  ImGui::SameLine();
  const bool clicked = ImGui::Button("Search", ImVec2(80, 42));

  const std::string q = trim(ui.query);
  if ((entered || clicked) && !q.empty()) start_colbert_search(app, ui, q);

  // Status line.
  ImGui::Spacing();
  if (ui.mv_searching) {
    ImGui::TextDisabled("Searching… (encoding query + MaxSim over %s docs)",
                        fmt_count(app.mvindex->num_docs()).c_str());
  } else if (!ui.mv_status.empty()) {
    ImGui::TextDisabled("%s", ui.mv_status.c_str());
  } else {
    ImGui::TextDisabled("Late-interaction retrieval: every query token matches "
                        "against every document token.");
  }
  ImGui::Spacing();

  if (ui.mv_results.empty()) {
    if (!ui.mv_searching)
      ImGui::TextDisabled(q.empty() ? "Type a query and press Enter." : "No results.");
    return;
  }

  // Results: click a row to inspect its token-level alignment.
  const float h = ImGui::GetContentRegionAvail().y;
  if (ImGui::BeginTable("##mvresults", 2,
                        ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                            ImGuiTableFlags_SizingStretchProp,
                        ImVec2(0, h))) {
    ImGui::TableSetupColumn("Document", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("MaxSim score", ImGuiTableColumnFlags_WidthFixed, 200.0f);
    ImGui::TableHeadersRow();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // Bar normalization: top result = full bar.
    const float top = ui.mv_results.empty() ? 1.0f : ui.mv_results[0].score;
    const float denom = std::max(std::fabs(top), 1e-6f);

    for (int i = 0; i < static_cast<int>(ui.mv_results.size()); ++i) {
      const auto& hit = ui.mv_results[static_cast<std::size_t>(i)];
      ImGui::TableNextRow();
      ImGui::PushID(i);

      ImGui::TableSetColumnIndex(0);
      const std::string text =
          (hit.doc < app.items.size()) ? app.items[hit.doc] : std::string("(no corpus)");
      const std::string label =
          std::to_string(i + 1) + " · " + ellipsis(text, 96);
      const bool sel = (ui.mv_selected == i);
      if (ImGui::Selectable(label.c_str(), sel)) {
        ui.mv_selected = sel ? -1 : i;
        if (ui.mv_selected >= 0)
          compute_alignment(app, ui, ui.mv_selected);
        else
          ui.mv_align.clear();
      }

      ImGui::TableSetColumnIndex(1);
      const float target = std::clamp(hit.score / denom, 0.0f, 1.0f);
      // Ease the bar toward its target (subtle settle animation).
      if (static_cast<std::size_t>(i) < ui.mv_bar_anim.size()) {
        ui.mv_bar_anim[static_cast<std::size_t>(i)] +=
            (target - ui.mv_bar_anim[static_cast<std::size_t>(i)]) * 0.25f;
      }
      const ImVec2 p = ImGui::GetCursorScreenPos();
      const float bar_w = ImGui::GetContentRegionAvail().x - 64.0f;
      gradient_bar(dl, p, ImVec2(p.x + bar_w, p.y + 18.0f),
                   ui.mv_bar_anim[static_cast<std::size_t>(i)], th.bar_lo, th.bar_hi);
      ImGui::SetCursorScreenPos(ImVec2(p.x + bar_w + 10.0f, p.y + 1.0f));
      char lab[24];
      std::snprintf(lab, sizeof(lab), "%.2f", hit.score);
      ImGui::TextDisabled("%s", lab);
      ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + 24.0f));

      ImGui::PopID();
    }
    ImGui::EndTable();
  }
}

void build_colbert_detail_panel(App& app, Ui& ui, const Theme& th) {
  if (ui.mv_selected < 0 || ui.mv_results.empty()) {
    // Idle state: index overview + how-to hint.
    ImGui::PushStyleColor(ImGuiCol_Text, th.accent);
    ImGui::Text("Multi-vector index");
    ImGui::PopStyleColor();
    ImGui::Spacing();
    char buf[160];
    snprintf(buf, sizeof(buf), "%s documents", fmt_count(app.mvindex->num_docs()).c_str());
    ImGui::TextDisabled("%s", buf);
    snprintf(buf, sizeof(buf), "%s token vectors × %zu dims",
             fmt_count(app.mvindex->num_token_vectors()).c_str(),
             app.mvindex->dimension());
    ImGui::TextDisabled("%s", buf);
    snprintf(buf, sizeof(buf), "colbertv2.0 · 12 layers · 12 heads");
    ImGui::TextDisabled("%s", buf);
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextDisabled(
        "Search, then click a result to inspect its\ntoken-level MaxSim matches —\n"
        "which document token answered each query token.");
    return;
  }

  const auto& hit = ui.mv_results[static_cast<std::size_t>(ui.mv_selected)];
  ImGui::PushStyleColor(ImGuiCol_Text, th.accent);
  ImGui::Text("Result #%d", ui.mv_selected + 1);
  ImGui::PopStyleColor();
  ImGui::SameLine();
  {
    char buf[96];
    snprintf(buf, sizeof(buf), "doc %s · MaxSim %.3f", fmt_count(hit.doc).c_str(),
             hit.score);
    ImGui::TextDisabled("%s", buf);
  }
  ImGui::Separator();
  ImGui::Spacing();

  ImGui::TextWrapped("%s", ui.mv_doc_text.empty() ? "(no corpus text)"
                                                  : ui.mv_doc_text.c_str());
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  ImGui::Text("Token alignment");
  ImGui::SameLine();
  ImGui::TextDisabled("(each query token → its best document token)");
  ImGui::Spacing();

  if (ui.mv_align.empty()) {
    ImGui::TextDisabled("No alignment data.");
    return;
  }

  // Normalize alignment bars within this doc so the structure is visible.
  float lo = std::numeric_limits<float>::infinity(), hi = -lo;
  for (const auto& r : ui.mv_align) {
    lo = std::min(lo, r.sim);
    hi = std::max(hi, r.sim);
  }
  const float span = std::max(hi - lo, 1e-6f);

  const float h = ImGui::GetContentRegionAvail().y;
  if (ImGui::BeginTable("##align", 3,
                        ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                            ImGuiTableFlags_SizingStretchProp,
                        ImVec2(0, h))) {
    ImGui::TableSetupColumn("Query token", ImGuiTableColumnFlags_WidthFixed, 110.0f);
    ImGui::TableSetupColumn("Doc token", ImGuiTableColumnFlags_WidthFixed, 110.0f);
    ImGui::TableSetupColumn("Match", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableHeadersRow();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (const auto& r : ui.mv_align) {
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      ImGui::PushStyleColor(ImGuiCol_Text, th.accent);
      ImGui::TextUnformatted(r.qtoken.c_str());
      ImGui::PopStyleColor();
      ImGui::TableSetColumnIndex(1);
      ImGui::TextUnformatted(r.dtoken.c_str());
      ImGui::TableSetColumnIndex(2);
      const float frac = 0.08f + 0.92f * (r.sim - lo) / span;
      const ImVec2 p = ImGui::GetCursorScreenPos();
      const float bar_w = ImGui::GetContentRegionAvail().x - 60.0f;
      gradient_bar(dl, p, ImVec2(p.x + bar_w, p.y + 18.0f), frac, th.bar_lo, th.bar_hi);
      ImGui::SetCursorScreenPos(ImVec2(p.x + bar_w + 10.0f, p.y + 1.0f));
      char lab[16];
      std::snprintf(lab, sizeof(lab), "%.2f", r.sim);
      ImGui::TextDisabled("%s", lab);
      ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + 24.0f));
    }
    ImGui::EndTable();
  }
}

// ---------------------------------------------------------------------------
// Root layout
// ---------------------------------------------------------------------------

void build_ui(App& app, Ui& ui) {
  const Theme th = theme_for(app.colbert_mode);
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->WorkPos);
  ImGui::SetNextWindowSize(vp->WorkSize);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(20, 14));
  ImGui::Begin("##root", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                   ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoBringToFrontOnFocus);

  build_header(app, ui, th);
  ImGui::Separator();
  ImGui::Spacing();

  // --- two panels ---
  const ImVec2 avail = ImGui::GetContentRegionAvail();
  const float left_w = (avail.x - 16) * (app.colbert_mode ? 0.55f : 0.56f);
  const float right_w = avail.x - left_w - 16;

  ImGui::BeginChild("##left_panel", ImVec2(left_w, avail.y), true);
  if (app.colbert_mode)
    build_colbert_search_panel(app, ui, th);
  else
    build_search_panel(app, ui, th);
  ImGui::EndChild();

  ImGui::SameLine();

  ImGui::BeginChild("##right_panel", ImVec2(right_w, avail.y), true);
  if (app.colbert_mode)
    build_colbert_detail_panel(app, ui, th);
  else
    build_db_panel(app, ui);
  ImGui::EndChild();

  ImGui::End();
  ImGui::PopStyleVar();
}

void glfw_error_cb(int error, const char* desc) {
  std::fprintf(stderr, "GLFW error %d: %s\n", error, desc);
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse_args(argc, argv);

  // --- load the database (before the window opens) ---
  App app;
  app.topk = opt.topk;
  std::string err;
  if (opt.colbert) {
    std::fprintf(stderr, "vdb-gui: loading ColBERT index '%s'…\n",
                 opt.index_path.c_str());
    if (!load_colbert(app, opt, err)) {
      std::fprintf(stderr, "vdb-gui: error: %s\n", err.c_str());
      return 1;
    }
    std::fprintf(stderr,
                 "vdb-gui: %zu docs, %zu token vectors (dim %zu). Opening window…\n",
                 app.mvindex->num_docs(), app.mvindex->num_token_vectors(),
                 app.mvindex->dimension());
  } else {
    std::fprintf(stderr, "vdb-gui: loading '%s' corpus with %s embedder…\n",
                 opt.corpus.c_str(), opt.embedder.c_str());
    if (!load_corpus(app, opt, err)) {
      std::fprintf(stderr, "vdb-gui: error: %s\n", err.c_str());
      return 1;
    }
    std::fprintf(stderr, "vdb-gui: %zu items indexed (dim=%zu, %s). Opening window…\n",
                 app.items.size(), app.dim, app.use_hnsw ? "hnsw" : "flat");
  }

  // --- GLFW + OpenGL ---
  glfwSetErrorCallback(glfw_error_cb);
  if (!glfwInit()) {
    std::fprintf(stderr, "vdb-gui: glfwInit failed\n");
    return 1;
  }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);  // required on macOS
  GLFWwindow* window = glfwCreateWindow(
      1240, 780, app.colbert_mode ? "vdb — ColBERT multi-vector search"
                                  : "vdb — vector database",
      nullptr, nullptr);
  if (!window) {
    std::fprintf(stderr, "vdb-gui: window creation failed\n");
    glfwTerminate();
    return 1;
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);  // vsync

  // --- ImGui ---
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  io.IniFilename = nullptr;  // don't write an imgui.ini
  load_font(io);
  setup_style(theme_for(app.colbert_mode));
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 150");

  Ui ui;
  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();
    poll_colbert_search(ui);
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    build_ui(app, ui);

    ImGui::Render();
    int fb_w = 0, fb_h = 0;
    glfwGetFramebufferSize(window, &fb_w, &fb_h);
    glViewport(0, 0, fb_w, fb_h);
    glClearColor(kBg.x, kBg.y, kBg.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    glfwSwapBuffers(window);
  }

  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  glfwTerminate();
  return 0;
}