// vdb-gui — an elegant, game-style graphical UI for the vector database.
//
// Built with Dear ImGui (immediate-mode GUI) + GLFW + OpenGL3. It loads a
// phrase corpus, embeds it (GloVe by default), indexes it (HNSW by default),
// and presents:
//   • a search bar with live, ranked results (similarity bars)
//   • a browsable list of everything in the database
//   • an "add" field to insert new items (and delete the selected one)
//
// The corpus .txt path is specified before launch:
//   ./build/gui/vdb-gui --corpus data/phrases_1k.txt [--model PATH]
//                       [--embedder glove|tfidf] [--no-hnsw] [--topk K]

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>

#include <vdb/collection.h>
#include <vdb/tfidf_embedder.h>
#include <vdb/word_embeddings.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

// A refined teal accent used across the UI.
const ImVec4 kAccent(0.29f, 0.74f, 0.76f, 1.00f);

struct Options {
  std::string corpus = "data/phrases_1k.txt";
  std::string model = "models/glove.6B.50d.txt";
  std::string embedder = "glove";  // glove | tfidf
  bool use_hnsw = true;
  std::size_t topk = 8;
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
    } else if (a == "--help" || a == "-h") {
      std::printf("Usage: vdb-gui --corpus FILE [--model PATH] [--embedder glove|tfidf]\n"
                  "                [--hnsw | --no-hnsw] [--topk K]\n");
      std::exit(0);
    }
  }
  return opt;
}

std::string trim(const std::string& s) {
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const std::size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

// ---------------------------------------------------------------------------
// Application state: embedder + index + items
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

bool load_corpus(App& app, const Options& opt, std::string& err) {
  std::vector<std::string> phrases;
  {
    std::ifstream in(opt.corpus);
    if (!in) {
      err = "cannot open corpus file: " + opt.corpus;
      return false;
    }
    std::string line;
    while (std::getline(in, line)) {
      const std::string t = trim(line);
      if (!t.empty()) phrases.push_back(t);
    }
  }
  if (phrases.empty()) {
    err = "corpus is empty: " + opt.corpus;
    return false;
  }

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
struct Ui {
  char query[256] = {0};
  char add_buf[256] = {0};
  std::vector<vdb::SearchHit> results;
  std::string last_query;
  int selected = -1;  // selected database item id, or -1
};

// ---------------------------------------------------------------------------
// Styling
// ---------------------------------------------------------------------------
void load_font(ImGuiIO& io) {
  ImFontConfig fc;
  fc.OversampleH = 2;
  fc.PixelSnapH = true;
  ImFont* font = nullptr;
#if defined(__APPLE__)
  const char* candidates[] = {
      "/System/Library/Fonts/Supplemental/Arial.ttf",
      "/System/Library/Fonts/Helvetica.ttc",
      "/Library/Fonts/Arial.ttf",
      "/System/Library/Fonts/Geneva.ttf",
  };
  for (const char* p : candidates) {
    font = io.Fonts->AddFontFromFileTTF(p, 18.0f, &fc);
    if (font) break;
  }
#endif
  if (!font) font = io.Fonts->AddFontDefault();
}

void setup_style() {
  ImGui::StyleColorsDark();
  ImGuiStyle& s = ImGui::GetStyle();
  s.WindowRounding = 10.0f;
  s.ChildRounding = 8.0f;
  s.FrameRounding = 6.0f;
  s.PopupRounding = 6.0f;
  s.GrabRounding = 6.0f;
  s.TabRounding = 6.0f;
  s.WindowPadding = ImVec2(18, 16);
  s.FramePadding = ImVec2(12, 7);
  s.ItemSpacing = ImVec2(10, 8);
  s.ItemInnerSpacing = ImVec2(8, 6);
  s.ScrollbarSize = 12.0f;
  s.ScrollbarRounding = 8.0f;
  s.GrabMinSize = 10.0f;

  auto& c = s.Colors;  // ImVec4[ImGuiCol_COUNT]
  c[ImGuiCol_Button] = kAccent;
  c[ImGuiCol_ButtonHovered] = ImVec4(0.37f, 0.82f, 0.84f, 1.0f);
  c[ImGuiCol_ButtonActive] = ImVec4(0.22f, 0.60f, 0.63f, 1.0f);
  c[ImGuiCol_Header] = ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.35f);
  c[ImGuiCol_HeaderHovered] = ImVec4(kAccent.x, kAccent.y, kAccent.z, 0.50f);
  c[ImGuiCol_HeaderActive] = kAccent;
  c[ImGuiCol_CheckMark] = kAccent;
  c[ImGuiCol_SliderGrab] = kAccent;
  c[ImGuiCol_SliderGrabActive] = ImVec4(0.37f, 0.82f, 0.84f, 1.0f);
  c[ImGuiCol_PlotHistogram] = kAccent;
  c[ImGuiCol_Border] = ImVec4(1, 1, 1, 0.07f);
  c[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.18f, 0.22f, 1.0f);
  c[ImGuiCol_FrameBgHovered] = ImVec4(0.20f, 0.22f, 0.27f, 1.0f);
  c[ImGuiCol_FrameBgActive] = ImVec4(0.23f, 0.26f, 0.31f, 1.0f);
  c[ImGuiCol_WindowBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.0f);
  c[ImGuiCol_ChildBg] = ImVec4(0.11f, 0.12f, 0.15f, 1.0f);
  c[ImGuiCol_TitleBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.0f);
  c[ImGuiCol_TitleBgActive] = ImVec4(0.09f, 0.10f, 0.12f, 1.0f);
  c[ImGuiCol_Separator] = ImVec4(1, 1, 1, 0.10f);
  c[ImGuiCol_Text] = ImVec4(0.90f, 0.92f, 0.94f, 1.0f);
  c[ImGuiCol_TextDisabled] = ImVec4(0.55f, 0.58f, 0.62f, 1.0f);
}

// ---------------------------------------------------------------------------
// Panels
// ---------------------------------------------------------------------------
void build_search_panel(App& app, Ui& ui) {
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(12, 9));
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
    ImGui::TextDisabled(q.empty() ? "Type to search the database." : "No results.");
    return;
  }

  const float h = ImGui::GetContentRegionAvail().y;
  if (ImGui::BeginTable("##results", 3,
                        ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                            ImGuiTableFlags_SizingStretchProp,
                        ImVec2(0, h))) {
    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 30.0f);
    ImGui::TableSetupColumn("Phrase", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Similarity", ImGuiTableColumnFlags_WidthFixed, 140.0f);
    ImGui::TableHeadersRow();
    for (int i = 0; i < static_cast<int>(ui.results.size()); ++i) {
      const auto& hit = ui.results[static_cast<std::size_t>(i)];
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      ImGui::TextDisabled("%d", i + 1);
      ImGui::TableSetColumnIndex(1);
      const std::string phrase =
          (hit.id < app.items.size()) ? app.items[hit.id] : std::string("?");
      ImGui::TextUnformatted(phrase.c_str());
      ImGui::TableSetColumnIndex(2);
      const float sim = 1.0f - hit.distance;  // kCosine: distance = 1 - sim
      char lab[16];
      std::snprintf(lab, sizeof(lab), "%.3f", sim);
      ImGui::ProgressBar(sim, ImVec2(-1, 0), lab);
    }
    ImGui::EndTable();
  }
}

void build_db_panel(App& app, Ui& ui) {
  ImGui::Text("Database");
  ImGui::SameLine();
  ImGui::TextDisabled("(%zu items)", app.alive_count());

  // Add row
  ImGui::PushItemWidth(-76);
  const bool enter = ImGui::InputTextWithHint(
      "##add", "Add a new item…", ui.add_buf, sizeof(ui.add_buf),
      ImGuiInputTextFlags_EnterReturnsTrue);
  ImGui::PopItemWidth();
  ImGui::SameLine();
  const bool clicked = ImGui::Button("Add");
  if (clicked || enter) {
    const std::string t = trim(ui.add_buf);
    if (!t.empty()) {
      add_item(app, t);
      ui.add_buf[0] = '\0';
    }
  }
  ImGui::Separator();

  const bool has_selection = (ui.selected >= 0 && ui.selected < static_cast<int>(app.items.size()));
  float list_h = ImGui::GetContentRegionAvail().y;
  if (has_selection) list_h -= 38;

  ImGui::BeginChild("##items", ImVec2(0, list_h), false);
  for (int i = 0; i < static_cast<int>(app.items.size()); ++i) {
    if (!app.alive[static_cast<std::size_t>(i)]) continue;
    ImGui::PushID(i);
    const std::string label = std::to_string(i + 1) + ". " + app.items[static_cast<std::size_t>(i)];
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

void build_ui(App& app, Ui& ui) {
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->WorkPos);
  ImGui::SetNextWindowSize(vp->WorkSize);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18, 14));
  ImGui::Begin("##root", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                   ImGuiWindowFlags_NoNavFocus | ImGuiWindowFlags_NoBringToFrontOnFocus);

  // --- header ---
  ImGui::PushStyleColor(ImGuiCol_Text, kAccent);
  ImGui::Text("vdb");
  ImGui::PopStyleColor();
  ImGui::SameLine();
  ImGui::TextDisabled("· vector database");
  {
    char stats[128];
    std::snprintf(stats, sizeof(stats), "%zu items   ·   %s %zu-d   ·   %s",
                  app.alive_count(), app.embedder_name.c_str(), app.dim,
                  app.use_hnsw ? "hnsw" : "flat");
    ImGui::TextDisabled("%s", stats);
  }
  ImGui::Separator();
  ImGui::Spacing();

  // --- two panels ---
  const ImVec2 avail = ImGui::GetContentRegionAvail();
  const float left_w = (avail.x - 14) * 0.56f;
  const float right_w = avail.x - left_w - 14;

  ImGui::BeginChild("##search_panel", ImVec2(left_w, avail.y), true);
  build_search_panel(app, ui);
  ImGui::EndChild();

  ImGui::SameLine();

  ImGui::BeginChild("##db_panel", ImVec2(right_w, avail.y), true);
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
  std::fprintf(stderr, "vdb-gui: loading '%s' corpus with %s embedder…\n",
               opt.corpus.c_str(), opt.embedder.c_str());
  App app;
  app.topk = opt.topk;
  std::string err;
  if (!load_corpus(app, opt, err)) {
    std::fprintf(stderr, "vdb-gui: error: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "vdb-gui: %zu items indexed (dim=%zu, %s). Opening window…\n",
               app.items.size(), app.dim, app.use_hnsw ? "hnsw" : "flat");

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
  GLFWwindow* window =
      glfwCreateWindow(1120, 720, "vdb — vector database", nullptr, nullptr);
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
  setup_style();
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 150");

  Ui ui;
  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    build_ui(app, ui);

    ImGui::Render();
    int fb_w = 0, fb_h = 0;
    glfwGetFramebufferSize(window, &fb_w, &fb_h);
    glViewport(0, 0, fb_w, fb_h);
    glClearColor(0.055f, 0.063f, 0.078f, 1.0f);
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