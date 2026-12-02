#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "series.hpp"

namespace fs = std::filesystem;
using namespace uppe_view;

namespace {

int failures = 0;

#define CHECK(expr)                                                                                                    \
  do {                                                                                                                 \
    if (!(expr)) {                                                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);                                  \
      ++failures;                                                                                                      \
    }                                                                                                                  \
  } while (false)

void write(FILE* file, const char* text) {
  std::fwrite(text, 1, std::strlen(text), file);
  std::fflush(file);
}

FILE* open_file(const fs::path& path, const wchar_t* mode) {
  // Match the simulation's TextWriter exactly: _wfopen uses a shareable handle,
  // while _wfopen_s denies the viewer concurrent access on MSVC.
  return _wfopen(path.c_str(), mode);
}

fs::path temp_root() {
  wchar_t dir[MAX_PATH];
  GetTempPathW(MAX_PATH, dir);
  return fs::path(dir) / (L"uppe_view_test_" + std::to_wstring(GetCurrentProcessId()));
}

}  // namespace

int main() {
  Row row;
  CHECK(parse_data_row(" 2.418e1 1.25e-3 999", row));
  CHECK(row.z == 24.18);
  CHECK(row.value == 1.25e-3);
  CHECK(!parse_data_row("bad", row));
  double seconds = 0.0;
  CHECK(parse_step_time(" step time 12.375 s", seconds));
  CHECK(seconds == 12.375);
  CHECK(!parse_step_time(" phases nl 12.375", seconds));

  std::vector<Row> many;
  for (int i = 0; i < 1000; ++i) many.push_back(Row{static_cast<double>(i), i == 501 ? 1000.0 : std::sin(i * .1)});
  const std::vector<Row> reduced = downsample(many, 50);
  CHECK(reduced.size() <= 100);
  bool peak = false;
  for (const Row& value : reduced) peak = peak || value.value == 1000.0;
  CHECK(peak);

  const fs::path root = temp_root();
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "run" / "res");
  const fs::path tail_path = root / "tail.dat";
  FILE* writer = open_file(tail_path, L"wb");
  CHECK(writer != nullptr);
  TailReader tail(tail_path);
  std::vector<std::string> lines;
  bool reset = false;
  write(writer, " 1 2\n 2 3");
  CHECK(tail.read_lines(lines, reset));
  CHECK(!reset && lines.size() == 1 && lines[0] == " 1 2");
  lines.clear();
  write(writer, "\n");
  CHECK(tail.read_lines(lines, reset));
  CHECK(!reset && lines.size() == 1 && lines[0] == " 2 3");
  std::fclose(writer);

  writer = open_file(tail_path, L"wb");
  CHECK(writer != nullptr);
  write(writer, " 5 6\n");
  std::fclose(writer);
  lines.clear();
  CHECK(tail.read_lines(lines, reset));
  CHECK(reset && lines.size() == 1 && lines[0] == " 5 6");

  const fs::path run = root / "run";
  FILE* imax = open_file(run / "res" / "Imax.dat", L"wb");
  FILE* nemax = open_file(run / "res" / "Nemax.dat", L"wb");
  FILE* den = open_file(run / "res" / "Den.dat", L"wb");
  FILE* log = open_file(root / "run.log", L"wb");
  CHECK(imax && nemax && den && log);
  Telemetry telemetry(run, root / "run.log");
  write(imax, " 24.18 2 1\n");
  write(nemax, " 24.18 3\n");
  write(den, " 24.18 4\n");
  write(log, " step time 5.5");
  CHECK(!telemetry.poll());
  CHECK(telemetry.samples().empty());
  write(log, " s\n");
  CHECK(telemetry.poll());
  CHECK(telemetry.samples().size() == 1);
  if (!telemetry.samples().empty()) {
    const Sample& sample = telemetry.samples()[0];
    CHECK(sample.z == 24.18 && sample.imax == 2 && sample.nemax == 3 && sample.den == 4 &&
          sample.step_seconds == 5.5);
  }
  std::fclose(imax);
  std::fclose(nemax);
  std::fclose(den);
  std::fclose(log);

  fs::remove_all(root, ec);
  if (failures) {
    std::fprintf(stderr, "test_view_series: %d failure(s)\n", failures);
    return 1;
  }
  std::puts("test_view_series: OK");
  return 0;
}
