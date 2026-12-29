#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "vdb/ui_render.h"

namespace {

using namespace vdb::ui;

// Splits a rendered frame into lines (frames use \r\n; strip the \r).
std::vector<std::string> split_lines(const std::string& frame) {
  std::vector<std::string> lines;
  std::string cur;
  for (char c : frame) {
    if (c == '\n') {
      lines.push_back(cur);
      cur.clear();
    } else if (c != '\r') {
      cur += c;
    }
  }
  if (!cur.empty()) lines.push_back(cur);
  return lines;
}

TEST(RenderHelpers, DisplayWidth) {
  EXPECT_EQ(display_width("hello"), 5u);
  EXPECT_EQ(display_width(""), 0u);
  EXPECT_EQ(display_width("\xe2\x82\xac"), 1u);  // euro sign = 1 code point
}

TEST(RenderHelpers, Truncate) {
  EXPECT_EQ(truncate_to_width("hello", 10), "hello");
  EXPECT_EQ(truncate_to_width("hello", 5), "hello");
  const std::string t = truncate_to_width("hello world", 8);
  EXPECT_EQ(display_width(t), 8u);
  EXPECT_NE(t.find("..."), std::string::npos);
}

TEST(RenderHelpers, Pad) {
  EXPECT_EQ(pad("ab", 5), "ab   ");
  EXPECT_EQ(display_width(pad("ab", 5)), 5u);
  EXPECT_EQ(pad("abcdef", 3), "abcdef");  // never truncates
}

TEST(RenderHelpers, Bar) {
  EXPECT_EQ(bar(0.0f, 4), "....");
  EXPECT_EQ(bar(1.0f, 4), "####");
  EXPECT_EQ(bar(0.5f, 4), "##..");
  EXPECT_EQ(display_width(bar(0.7f, 10)), 10u);
}

TEST(RenderFrame, ExactDimensions) {
  UiState st;
  st.rows = 20;
  st.cols = 60;
  st.color = false;
  st.query = "test";
  st.results = {{"alpha", 0.9f}, {"beta", 0.5f}};
  const auto lines = split_lines(render_frame(st));
  ASSERT_EQ(lines.size(), 20u);
  for (const auto& l : lines) EXPECT_EQ(display_width(l), 60u);
}

TEST(RenderFrame, ContainsResultsAndScore) {
  UiState st;
  st.rows = 20;
  st.cols = 80;
  st.color = false;
  st.query = "ocean";
  st.results = {{"forest wildlife ocean", 0.948f}};
  const std::string frame = render_frame(st);
  EXPECT_NE(frame.find("forest wildlife ocean"), std::string::npos);
  EXPECT_NE(frame.find("0.948"), std::string::npos);
}

TEST(RenderFrame, EmptyQueryPrompt) {
  UiState st;
  st.rows = 20;
  st.cols = 80;
  st.color = false;
  st.query = "";
  EXPECT_NE(render_frame(st).find("Type a query"), std::string::npos);
}

TEST(RenderFrame, BrowseModeListsItems) {
  UiState st;
  st.rows = 20;
  st.cols = 80;
  st.color = false;
  st.browse = true;
  st.items = {"one", "two", "three"};
  const std::string frame = render_frame(st);
  EXPECT_NE(frame.find("one"), std::string::npos);
  EXPECT_NE(frame.find("three"), std::string::npos);
  EXPECT_NE(frame.find("All phrases (3)"), std::string::npos);
}

}  // namespace