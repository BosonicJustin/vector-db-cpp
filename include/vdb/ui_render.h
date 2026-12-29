#pragma once

// Pure, dependency-free rendering for the vdb terminal UI.
//
// This header contains NO terminal I/O and NO database dependency — it turns a
// plain `UiState` description into the full-screen frame string (with ANSI
// escapes). Keeping it pure means the layout logic can be unit-tested without
// a TTY; the executable (tools/vdb_ui.cpp) only handles raw-mode input, the
// database, and writing the produced frame to the terminal.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace vdb::ui {

// One ranked search result.
struct SearchEntry {
  std::string text;
  float similarity = 0.0f;
};

// Everything render_frame needs to draw one screen.
struct UiState {
  std::string title = "vdb-ui";
  std::string stats;                  // one-line summary shown in the header
  std::string query;                  // current search input
  std::vector<SearchEntry> results;   // search-mode results (already ranked)
  bool browse = false;                // true = browse-all mode
  std::vector<std::string> items;     // browse-mode: every phrase in the DB
  std::size_t selected = 0;           // highlighted row (results index / item index)
  std::size_t scroll = 0;             // browse-mode: first visible item index
  int rows = 24;
  int cols = 80;
  std::string hint;                   // key hints for the bottom bar
  bool color = true;
};

// ---------------------------------------------------------------------------
// Pure text helpers (each unit-testable on its own)
// ---------------------------------------------------------------------------

// Display width in terminal cells (counts UTF-8 code points, not bytes).
inline std::size_t display_width(const std::string& s) {
  std::size_t w = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80) ++w;  // skip continuation bytes
  }
  return w;
}

// Truncate to `width` cells, appending "…" style "..." when cut. Code-point
// aware so it never splits a multi-byte character.
inline std::string truncate_to_width(const std::string& s, std::size_t width) {
  if (display_width(s) <= width) return s;
  if (width <= 3) return s.substr(0, width);
  std::string out;
  std::size_t w = 0;
  std::size_t i = 0;
  while (i < s.size()) {
    std::size_t j = i;
    while (j < s.size() && (static_cast<unsigned char>(s[j]) & 0xC0) == 0x80) ++j;
    ++j;  // advance past one code point
    if (w + 1 > width - 3) break;
    out.append(s, i, j - i);
    ++w;
    i = j;
  }
  out += "...";
  return out;
}

// Right-pad with spaces to exactly `width` cells.
inline std::string pad(const std::string& s, std::size_t width) {
  const std::size_t w = display_width(s);
  if (w >= width) return s;
  return s + std::string(width - w, ' ');
}

// A [0,1]-scaled bar of `width` cells, e.g. "########....".
inline std::string bar(float similarity, std::size_t width) {
  double s = similarity;
  if (s < 0.0) s = 0.0;
  if (s > 1.0) s = 1.0;
  const std::size_t filled =
      static_cast<std::size_t>(std::llround(s * static_cast<double>(width)));
  return std::string(filled, '#') + std::string(width - filled, '.');
}

// Wrap `s` in an ANSI escape unless color is disabled.
inline std::string paint(const std::string& s, const std::string& ansi, bool color) {
  return color ? (ansi + s + "\033[0m") : s;
}

// ---------------------------------------------------------------------------
// Frame layout
// ---------------------------------------------------------------------------
//
//   row 0        : header bar (reverse video) — title + stats
//   row 1        : dim section label
//   rows 2..H-3  : content (ranked results, or the browse list)
//   row H-2      : search input line
//   row H-1      : key hint bar
//
inline std::string render_frame(const UiState& st) {
  const int W = static_cast<int>(std::max<std::size_t>(20, static_cast<std::size_t>(st.cols)));
  const int H = static_cast<int>(std::max<std::size_t>(8, static_cast<std::size_t>(st.rows)));
  const bool col = st.color;
  const std::string reverse = "\033[7m";
  const std::string dim = "\033[2m";

  auto mkline = [&](const std::string& s) {
    return pad(truncate_to_width(s, static_cast<std::size_t>(W)), static_cast<std::size_t>(W));
  };

  std::vector<std::string> out;
  out.reserve(static_cast<std::size_t>(H));

  // --- header ---
  {
    std::string h = " " + st.title;
    if (!st.stats.empty()) h += "   " + st.stats;
    out.push_back(paint(mkline(h), reverse, col));
  }

  // --- section label ---
  std::string label;
  if (st.browse) {
    label = " All phrases (" + std::to_string(st.items.size()) + ")";
  } else if (st.query.empty()) {
    label = " Search the database";
  } else {
    label = " Results for \"" + st.query + "\"";
  }
  out.push_back(paint(mkline(label), dim, col));

  // --- content ---
  const int content_h = H - 4;  // rows available for results/items
  int drawn = 0;

  if (st.browse) {
    for (int r = 0; r < content_h && st.scroll + static_cast<std::size_t>(r) < st.items.size();
         ++r) {
      const std::size_t idx = st.scroll + static_cast<std::size_t>(r);
      std::string text = std::to_string(idx + 1) + ". " + st.items[idx];
      std::string ln = "   " + text;
      if (idx == st.selected) ln = paint(" " + ln, reverse, col);
      out.push_back(mkline(ln));
      ++drawn;
    }
  } else if (st.results.empty()) {
    const std::string msg = st.query.empty()
                                ? "   Type a query to search the database."
                                : "   No results.";
    out.push_back(paint(mkline(msg), dim, col));
    ++drawn;
  } else {
    for (int r = 0; r < content_h && static_cast<std::size_t>(r) < st.results.size(); ++r) {
      const auto& e = st.results[static_cast<std::size_t>(r)];
      char sim[16];
      std::snprintf(sim, sizeof(sim), "%5.3f", static_cast<double>(e.similarity));
      std::string text = std::to_string(r + 1) + ". " + bar(e.similarity, 12) + " " + sim +
                         "  " + e.text;
      std::string ln = "   " + text;
      if (static_cast<std::size_t>(r) == st.selected) ln = paint(" " + ln, reverse, col);
      out.push_back(mkline(ln));
      ++drawn;
    }
  }
  // Blank-fill any leftover content rows so the frame is exactly H lines.
  while (drawn < content_h) {
    out.push_back(mkline(""));
    ++drawn;
  }

  // --- input line ---
  {
    std::string input;
    if (st.browse) {
      input = " [browse] " + std::to_string(st.items.size()) + " phrases";
    } else {
      input = " Search: " + st.query + "\xe2\x96\x88";  // block cursor glyph
    }
    out.push_back(paint(mkline(input), "\033[1m", col));
  }

  // --- hint bar ---
  out.push_back(paint(mkline(st.hint.empty() ? " Esc/q: quit" : " " + st.hint), dim, col));

  // Guarantee exactly H lines.
  while (static_cast<int>(out.size()) < H) out.push_back(mkline(""));
  if (static_cast<int>(out.size()) > H) out.resize(static_cast<std::size_t>(H));

  std::string frame;
  for (const auto& l : out) {
    frame += l;
    frame += "\r\n";
  }
  return frame;
}

}  // namespace vdb::ui